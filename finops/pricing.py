"""Pricing & purchasing economics — measure in $/1M-token, not $/GPU-hr.

Figures are June-2026 as-of snapshots from the deck's RESEARCH dossier; treat
live prices as fast-moving (re-baseline before each cohort).
"""
from __future__ import annotations


def request_cost(
    input_tok: int,
    output_tok: int,
    price_in_per_m: float,
    price_out_per_m: float,
    cached_in: int = 0,
    cache_discount: float = 0.10,   # Anthropic cached-read ~0.1x (=-90%)
    batch: bool = False,
    batch_discount: float = 0.50,   # Batch API ~ -50%
) -> float:
    """USD cost of a single request. Cached input billed at cache_discount x price."""
    cached_in = min(max(0, cached_in), input_tok)
    uncached_in = input_tok - cached_in
    cost = (
        (uncached_in / 1e6) * price_in_per_m
        + (cached_in / 1e6) * price_in_per_m * cache_discount
        + (output_tok / 1e6) * price_out_per_m
    )
    if batch:
        cost *= batch_discount
    return cost


def dollars_per_million(total_cost_usd: float, total_tokens: int) -> float:
    """Aggregate unit economics: $ per 1,000,000 tokens served."""
    if total_tokens <= 0:
        return 0.0
    return total_cost_usd / (total_tokens / 1e6)


def discount_stack(
    batch: bool = False,
    cache_hit_frac: float = 0.0,
    batch_discount: float = 0.50,
    cache_discount: float = 0.10,
) -> float:
    """Effective fraction of the naive bill after stacking discounts (input-heavy view).

    Discounts MULTIPLY: cache applies to the cached share of input, batch to the
    whole bill. batch + 100% cache-hit -> 0.5 * 0.1 = 0.05 (~95% off).
    """
    cache_mult = cache_hit_frac * cache_discount + (1.0 - cache_hit_frac)
    batch_mult = batch_discount if batch else 1.0
    return cache_mult * batch_mult


def break_even_utilization(discount_frac: float) -> float:
    """Utilization at which a commitment pays off ~= 1 - discount.

    A 45% reserved discount needs ~55% utilization (~13.2h/day) to beat on-demand.
    """
    return max(0.0, min(1.0, 1.0 - discount_frac))


def recommend_tier(hours_per_day: float, interruptible: bool, reserved_discount: float = 0.45) -> str:
    """Pick a purchasing tier from a workload's duty cycle + interruptibility.

    DOCUMENTED simple policy (instructor extension point — swap in your own):
      - interruptible & not 24/7  -> 'spot'      (checkpoint and ride the discount)
      - duty cycle >= break-even  -> 'reserved'  (steady, high utilization)
      - otherwise                 -> 'on_demand' (spiky / low duty)
    """
    duty = max(0.0, hours_per_day) / 24.0
    be = break_even_utilization(reserved_discount)
    if interruptible and hours_per_day < 24:
        return "spot"
    if duty >= be:
        return "reserved"
    return "on_demand"


# --- Your Turn extensions -------------------------------------------------

# Per-GPU-type per-hour spot reclaim probability (Ext 1). Flagship datacenter
# GPUs (H100/H200/B200) are scarcer -> providers reclaim them less; commodity
# inference cards (A10G/L4) are churned far more aggressively.
SPOT_INTERRUPT_RATE = {
    "H100": 0.03, "H200": 0.03, "B200": 0.02,
    "A100": 0.05, "MI300X": 0.05,
    "A10G": 0.10, "L4": 0.12,
}


def recommend_tier_v2(
    hours_per_day: float,
    interruptible: bool,
    job_days: float = 30,
    gpu_type: str | None = None,
    reserved_1yr_discount: float = 0.20,
    reserved_3yr_discount: float = 0.45,
    interrupt_rate: float | None = None,
    max_tolerable_interrupt: float = 0.15,
) -> dict:
    """Extension 1: interruption-aware, 1yr-vs-3yr-aware tier policy.

    Improves on `recommend_tier` by (a) refusing spot when the GPU type's reclaim
    rate is too high to checkpoint through, and (b) choosing the reserved *term*
    from the workload's expected lifetime rather than always picking 3yr.

    Returns {'tier', 'term', 'reason'}.
    """
    duty = max(0.0, hours_per_day) / 24.0
    rate = interrupt_rate if interrupt_rate is not None else SPOT_INTERRUPT_RATE.get(gpu_type or "", 0.05)

    # Spot only when interruptible AND the card is calm enough to ride out.
    if interruptible and hours_per_day < 24:
        if rate <= max_tolerable_interrupt:
            return {"tier": "spot", "term": None,
                    "reason": f"interruptible, {gpu_type or '?'} reclaim {rate:.0%}<= {max_tolerable_interrupt:.0%}"}
        # Too flaky for spot; fall through to reserved/on-demand on duty cycle.

    be_3yr = break_even_utilization(reserved_3yr_discount)   # ~0.55
    be_1yr = break_even_utilization(reserved_1yr_discount)   # ~0.80
    if duty >= be_3yr:
        # 3yr pays whenever duty>=55% and gives the deepest discount, so it is the
        # default. Drop to a 1yr term ONLY for an ephemeral job (short horizon) whose
        # duty still clears the steeper 1yr break-even — avoids a 3-year lock-in on
        # something that won't live that long.
        if job_days < 7 and duty >= be_1yr:
            return {"tier": "reserved", "term": "1yr", "reason": f"duty {duty:.0%} high but short-lived ({job_days}d)"}
        return {"tier": "reserved", "term": "3yr", "reason": f"duty {duty:.0%}>=55%, steady"}
    return {"tier": "on_demand", "term": None, "reason": f"spiky duty {duty:.0%}<55%"}


def cache_is_worth_it(
    avg_cache_reads: float,
    write_cost_per_m: float,
    base_price_per_m: float,
    read_discount: float = 0.10,
) -> bool:
    """Extension 3: does prompt caching pay off given the reuse rate?

    Writing a cache entry costs `write_cost_per_m` extra (per 1M input tokens, one
    time). Each later read of that prefix saves (1 - read_discount) of the base
    input price. Caching only wins once cumulative read savings beat the write cost.
    """
    per_read_saving = base_price_per_m * (1.0 - read_discount)
    if per_read_saving <= 0:
        return False
    return avg_cache_reads * per_read_saving > write_cost_per_m


def cache_break_even_reads(
    write_cost_per_m: float,
    base_price_per_m: float,
    read_discount: float = 0.10,
) -> float:
    """Minimum number of re-reads of a cached prefix before caching pays off."""
    per_read_saving = base_price_per_m * (1.0 - read_discount)
    return write_cost_per_m / per_read_saving if per_read_saving > 0 else float("inf")


def spot_checkpoint_cost(
    job_hours: float,
    spot_hr: float,
    on_demand_hr: float,
    interrupt_rate: float = 0.05,      # per-hour chance (H100 spot ~<5%)
    ckpt_overhead_frac: float = 0.03,  # steady cost of writing checkpoints
    rework_hours_per_interrupt: float = 0.5,
) -> dict:
    """Effective cost of running a checkpointable job on spot vs on-demand.

    Interruptions waste the compute since the last checkpoint (rework); checkpointing
    adds a small steady overhead. Spot still wins for interruptible jobs.
    """
    expected_interrupts = job_hours * interrupt_rate
    rework_hours = expected_interrupts * rework_hours_per_interrupt
    effective_hours = job_hours * (1.0 + ckpt_overhead_frac) + rework_hours
    spot_cost = effective_hours * spot_hr
    on_demand_cost = job_hours * on_demand_hr
    savings_pct = (1.0 - spot_cost / on_demand_cost) * 100.0 if on_demand_cost > 0 else 0.0
    return {
        "spot_effective_hours": round(effective_hours, 2),
        "spot_cost": round(spot_cost, 2),
        "on_demand_cost": round(on_demand_cost, 2),
        "savings_pct": round(savings_pct, 1),
    }
