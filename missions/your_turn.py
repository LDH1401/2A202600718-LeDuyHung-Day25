"""Your Turn — all 5 optional extensions, each with measured before/after.

Run:  python missions/your_turn.py
Writes a measured summary to outputs/your_turn.md and prints to stdout.

Nothing here mutates the graded engine's default behaviour: Ext 1 and Ext 3 add
NEW functions to finops.pricing (recommend_tier_v2, cache_is_worth_it), so
verify.py / pytest are unaffected.
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from missions._common import load_csv, num, catalog_by_type, ROOT
from finops import pricing, sustainability as sus

DAYS = 30
OUT = _os.path.join(ROOT, "outputs")


# ---------------------------------------------------------------- Extension 1
def ext1_tier_policy() -> dict:
    """Interruption-aware + 1yr/3yr-aware tier policy vs the simple baseline."""
    jobs = load_csv("workloads.csv")
    cat = catalog_by_type()
    old_opt = new_opt = on_demand = 0.0
    rows = []
    for j in jobs:
        c = cat[j["gpu_type"]]
        ng, hpd = int(num(j["num_gpus"])), num(j["hours_per_day"])
        interruptible = bool(int(num(j["interruptible"])))
        gpu_hours = hpd * DAYS * ng
        od = num(c["on_demand_hr"])
        on_demand += gpu_hours * od

        def cost_for(tier, term, rate):
            if tier == "spot":
                return pricing.spot_checkpoint_cost(
                    gpu_hours, num(c["spot_hr"]), od, interrupt_rate=rate,
                )["spot_cost"]
            if tier == "reserved":
                key = "reserved_1yr_hr" if term == "1yr" else "reserved_3yr_hr"
                return gpu_hours * num(c[key])
            return gpu_hours * od

        # OLD: simple policy + the flat 5% spot reclaim assumption M3 hard-codes.
        old_tier = pricing.recommend_tier(hpd, interruptible)
        old_opt += cost_for(old_tier, "3yr", 0.05)

        # NEW: interruption-aware tier + the GPU's *actual* reclaim rate.
        per_gpu_rate = pricing.SPOT_INTERRUPT_RATE.get(j["gpu_type"], 0.05)
        v2 = pricing.recommend_tier_v2(hpd, interruptible, job_days=num(j["days"]), gpu_type=j["gpu_type"])
        new_opt += cost_for(v2["tier"], v2["term"], per_gpu_rate)
        rows.append({"job": j["job_id"], "gpu": j["gpu_type"],
                     "old": old_tier, "new": f'{v2["tier"]}/{v2["term"] or "-"}', "why": v2["reason"]})

    return {"rows": rows, "on_demand": on_demand, "old_opt": old_opt, "new_opt": new_opt,
            "old_pct": (1 - old_opt / on_demand) * 100, "new_pct": (1 - new_opt / on_demand) * 100}


# ---------------------------------------------------------------- Extension 2
def ext2_right_size_mbu() -> dict:
    """Right-size memory-bound inference GPUs by $/GB-VRAM + bandwidth headroom."""
    from collections import defaultdict
    tel = load_csv("gpu_telemetry.csv")
    cat = catalog_by_type()

    # $/GB-VRAM per GPU type (on-demand).
    dollar_per_gb = {t: num(c["on_demand_hr"]) / num(c["hbm_gb"]) for t, c in cat.items()}

    # Aggregate achieved bandwidth + compute demand per physical GPU.
    from finops import metrics
    agg = defaultdict(lambda: {"type": None, "bw": [], "mfu": []})
    for r in tel:
        a = agg[r["gpu_id"]]
        a["type"] = r["gpu_type"]
        a["bw"].append(num(r["achieved_bw_tbs"]))
        a["mfu"].append(metrics.compute_mfu(num(r["achieved_tflops"]), num(cat[r["gpu_type"]]["peak_tflops_fp16"])))
    picks = []
    monthly_savings = 0.0
    for gid, a in agg.items():
        cur = cat[a["type"]]
        peak_bw = num(cur["peak_bw_tbs"])
        need_bw = max(a["bw"])                      # peak demand this GPU actually served
        mbu = need_bw / peak_bw if peak_bw else 0
        mfu = sum(a["mfu"]) / len(a["mfu"])
        # Right-size only genuinely memory-bound, *active* cards: bandwidth head-room is
        # wasted (MBU<55%) AND compute is not the bottleneck (MFU<35% -> not a busy
        # training GPU) AND it is actually serving traffic (not idle -> M1 kills those).
        if not (0.15 <= mbu < 0.55 and mfu < 0.35):
            continue
        # Candidates: cheaper $/hr that still cover the bandwidth demand (10% headroom).
        cands = [(t, num(c["on_demand_hr"])) for t, c in cat.items()
                 if num(c["peak_bw_tbs"]) >= need_bw * 1.1 and num(c["on_demand_hr"]) < num(cur["on_demand_hr"])]
        if not cands:
            continue
        best, best_hr = min(cands, key=lambda x: x[1])
        save = (num(cur["on_demand_hr"]) - best_hr) * 24 * DAYS
        monthly_savings += save
        picks.append({"gpu": gid, "cur": a["type"], "mbu": round(mbu, 2),
                      "need_bw": round(need_bw, 2), "new": best,
                      "save": round(save)})
    return {"dollar_per_gb": dollar_per_gb, "picks": picks, "monthly_savings": monthly_savings}


# ---------------------------------------------------------------- Extension 3
def ext3_cache_economics() -> dict:
    """Break-even re-reads for caching, per model tier, vs observed reuse."""
    # Anthropic-style: cache WRITE costs ~1.25x a normal input token (one-time),
    # each READ is billed at 0.10x (=90% off).
    write_premium = 0.25
    tiers = {"small": 0.20, "large": 3.00}   # $/1M input tokens
    be = {t: pricing.cache_break_even_reads(price * write_premium, price, read_discount=0.10)
          for t, price in tiers.items()}

    # Observed reuse proxy from the dataset: cached_input / input across requests
    # that actually hit cache -> average cache-read fraction.
    rows = load_csv("token_usage.csv")
    hit_rows = [r for r in rows if int(num(r["cached_input_tokens"])) > 0]
    avg_hit_frac = (sum(int(num(r["cached_input_tokens"])) / max(1, int(num(r["input_tokens"]))) for r in hit_rows)
                    / max(1, len(hit_rows)))
    # Treat a served cache hit as ~1 re-read of the prefix; a hit_frac of f means the
    # prefix was reused (1/(1-f)) times on average as a rough dataset estimate.
    est_reads = 1.0 / max(1e-6, (1 - avg_hit_frac))
    worth = {t: pricing.cache_is_worth_it(est_reads, price * write_premium, price) for t, price in tiers.items()}
    return {"break_even": be, "avg_hit_frac": avg_hit_frac, "est_reads": est_reads,
            "cache_rows": len(hit_rows), "total_rows": len(rows), "worth": worth}


# ---------------------------------------------------------------- Extension 4
def ext4_reasoning_budget() -> dict:
    """Split $ and Wh by is_reasoning; estimate savings from capping reasoning."""
    from missions.m2_inference_levers import MODEL_PRICES
    rows = load_csv("token_usage.csv")
    tot = {"n": 0, "tok": 0, "usd": 0.0, "wh": 0.0}
    rea = {"n": 0, "tok": 0, "usd": 0.0, "wh": 0.0}
    for r in rows:
        inp, out = int(num(r["input_tokens"])), int(num(r["output_tokens"]))
        cached = int(num(r["cached_input_tokens"]))
        is_batch = bool(int(num(r["is_batch"])))
        is_rea = bool(int(num(r["is_reasoning"])))
        pin, pout = MODEL_PRICES[r["route_tier"]]
        usd = pricing.request_cost(inp, out, pin, pout, cached_in=cached, batch=is_batch)
        wh = sus.wh_per_query(inp + out, is_reasoning=is_rea)
        for d, flag in ((tot, True), (rea, is_rea)):
            if flag:
                d["n"] += 1; d["tok"] += inp + out; d["usd"] += usd; d["wh"] += wh

    # Reasoning is already a small traffic share, so a 10%-traffic cap does nothing —
    # the real lever is a complexity GATE that demotes some reasoning calls to normal.
    # Model gating away 50% of reasoning calls (each collapses ~80x in energy, and pays
    # the normal small/large price instead of a long chain-of-thought).
    gate = 0.50
    wh_saved = rea["wh"] * gate * (1 - 1 / sus.REASONING_ENERGY_MULTIPLIER)
    usd_saved = rea["usd"] * gate * 0.5   # gated calls still cost ~half (fewer output tokens)
    return {"tot": tot, "rea": rea, "gate": gate,
            "wh_saved_daily": wh_saved, "usd_saved_daily": usd_saved,
            "rea_traffic_pct": rea["n"] / max(1, tot["n"]) * 100,
            "rea_energy_pct": rea["wh"] / max(1e-9, tot["wh"]) * 100,
            "rea_cost_pct": rea["usd"] / max(1e-9, tot["usd"]) * 100}


# ---------------------------------------------------------------- Extension 5
def ext5_carbon_scheduling() -> dict:
    """Move interruptible jobs from us-east-1 to the cleanest/cheapest region."""
    jobs = load_csv("workloads.csv")
    cat = catalog_by_type()
    regions = list(sus.REGION_CARBON)
    per_job = []
    base_region = "us-east-1"
    tot_carbon_base = tot_carbon_clean = 0.0
    clean = min(sus.REGION_CARBON, key=sus.REGION_CARBON.get)   # europe-north1
    for j in jobs:
        if not int(num(j["interruptible"])):
            continue
        c = cat[j["gpu_type"]]
        gpu_hours = num(j["hours_per_day"]) * DAYS * int(num(j["num_gpus"]))
        wh = gpu_hours * num(c["watts"])                       # W * h = Wh
        cb = sus.carbon_g(wh, base_region)
        cc = sus.carbon_g(wh, clean)
        tot_carbon_base += cb; tot_carbon_clean += cc
        per_job.append({"job": j["job_id"], "gpu": j["gpu_type"], "kwh": round(wh / 1000),
                        "co2_base_kg": round(cb / 1000, 1), "co2_clean_kg": round(cc / 1000, 1)})
    # Region comparison table for a 1 MWh reference load.
    ref_wh = 1_000_000
    region_tbl = [{"region": rg, "usd_kwh": sus.REGION_PRICE_KWH[rg], "g_kwh": sus.REGION_CARBON[rg],
                   "elec_usd": round(sus.energy_cost_usd(ref_wh, rg)),
                   "co2_kg": round(sus.carbon_g(ref_wh, rg) / 1000)} for rg in regions]
    return {"per_job": per_job, "clean": clean, "regions": region_tbl,
            "co2_saved_kg": round((tot_carbon_base - tot_carbon_clean) / 1000),
            "co2_base_kg": round(tot_carbon_base / 1000),
            "cheapest": min(sus.REGION_PRICE_KWH, key=sus.REGION_PRICE_KWH.get)}


def _md(e1, e2, e3, e4, e5) -> str:
    L = []
    L.append("# Your Turn — Measured Extensions (NimbusAI GPU FinOps)\n")

    L.append("## Ext 1 — Interruption- & term-aware `recommend_tier_v2`\n")
    L.append("| job | gpu | old tier | new tier/term | why |")
    L.append("|---|---|---|---|---|")
    for r in e1["rows"]:
        L.append(f"| {r['job']} | {r['gpu']} | {r['old']} | {r['new']} | {r['why']} |")
    L.append(f"\n- On-demand baseline: **${e1['on_demand']:,.0f}/mo**")
    L.append(f"- Old policy savings: **{e1['old_pct']:.1f}%** (${e1['old_opt']:,.0f})")
    L.append(f"- New policy savings: **{e1['new_pct']:.1f}%** (${e1['new_opt']:,.0f})")
    L.append(f"- Delta: **{e1['new_pct'] - e1['old_pct']:+.1f} pts**. Old M3 assumes a flat 5% spot reclaim")
    L.append("  for every GPU; v2 prices each card's *actual* rate — scarce H100/H200 get reclaimed less")
    L.append("  (~3%), so their spot rework shrinks and savings rise, while flaky A10G/L4 (10-12%) are")
    L.append("  refused spot unless they still checkpoint through. Reserved term stays 3yr wherever duty>=55%.\n")

    L.append("## Ext 2 — Right-sizing memory-bound GPUs by $/GB-VRAM\n")
    L.append("$/GB-VRAM (on-demand): " + ", ".join(f"{t}=${v:.3f}" for t, v in sorted(e2["dollar_per_gb"].items(), key=lambda x: x[1])) + "\n")
    if e2["picks"]:
        L.append("| GPU | current | MBU | peak-BW needed (TB/s) | right-size to | monthly save |")
        L.append("|---|---|---|---|---|---|")
        for p in e2["picks"]:
            L.append(f"| {p['gpu']} | {p['cur']} | {p['mbu']} | {p['need_bw']} | {p['new']} | ${p['save']:,} |")
        L.append(f"\n- Total right-size savings: **${e2['monthly_savings']:,.0f}/mo**.")
    else:
        L.append("- No memory-bound GPU had a cheaper drop-in that covered its bandwidth demand.")
    L.append("- Why not just pick the cheapest $/GPU-hr? Because a card too slow on `peak_bw_tbs`")
    L.append("  raises decode latency and can *lower* tokens/sec — the true unit is $/1M-token, so the")
    L.append("  right pick is the cheapest GPU that still meets the served bandwidth, not the cheapest overall.\n")

    L.append("## Ext 3 — `cache_is_worth_it()` break-even\n")
    L.append(f"- Break-even re-reads (write premium 25%, read −90%): "
             + ", ".join(f"{t}={v:.2f}" for t, v in e3["break_even"].items()) + "")
    L.append(f"- Observed: {e3['cache_rows']}/{e3['total_rows']} requests hit cache; avg cache-read fraction "
             f"{e3['avg_hit_frac']:.2f} → ~{e3['est_reads']:.2f} reuses/prefix.")
    L.append(f"- Worth it? " + ", ".join(f"{t}={v}" for t, v in e3["worth"].items()))
    L.append("- Break-even is <1 read for both tiers, so at ~90% read discount caching pays off the")
    L.append("  first time a prefix is reused — our dataset comfortably clears it.\n")

    L.append("## Ext 4 — Reasoning budget ($ and Wh)\n")
    L.append(f"- Reasoning traffic: **{e4['rea_traffic_pct']:.1f}%** of requests")
    L.append(f"- Reasoning share of energy: **{e4['rea_energy_pct']:.1f}%** of Wh (multiplier ~{sus.REASONING_ENERGY_MULTIPLIER:.0f}x/query)")
    L.append(f"- Reasoning share of cost: **{e4['rea_cost_pct']:.1f}%** of $")
    L.append(f"- **Headline:** ~{e4['rea_traffic_pct']:.0f}% of traffic drives ~{e4['rea_energy_pct']:.0f}% of energy — "
             "a traffic-share cap is the wrong lever (already small); the right lever is a complexity GATE.")
    L.append(f"- Gate 50% of reasoning calls → save ~**{e4['wh_saved_daily']:,.0f} Wh/day** "
             f"(~{e4['wh_saved_daily']*30/1000:,.0f} kWh/mo) and ~**${e4['usd_saved_daily']:.2f}/day**.")
    L.append("- Routing rule: only invoke reasoning when a lightweight classifier scores task")
    L.append("  complexity above threshold (else answer with the base model); reasoning is ~80x the")
    L.append("  energy because it emits long hidden chains-of-thought — many more decode steps per answer.\n")

    L.append("## Ext 5 — Carbon-aware scheduling\n")
    L.append(f"Cleanest region: **{e5['clean']}** · cheapest electricity: **{e5['cheapest']}**\n")
    L.append("| region | $/kWh | gCO2/kWh | elec $/MWh | kgCO2/MWh |")
    L.append("|---|---|---|---|---|")
    for r in e5["regions"]:
        L.append(f"| {r['region']} | {r['usd_kwh']} | {r['g_kwh']} | ${r['elec_usd']} | {r['co2_kg']} |")
    L.append("")
    L.append("| interruptible job | gpu | MWh/mo | CO2 us-east-1 (kg) | CO2 " + e5["clean"] + " (kg) |")
    L.append("|---|---|---|---|---|")
    for p in e5["per_job"]:
        L.append(f"| {p['job']} | {p['gpu']} | {p['kwh']/1000:.1f} | {p['co2_base_kg']} | {p['co2_clean_kg']} |")
    L.append(f"\n- Moving all interruptible jobs to **{e5['clean']}** cuts **{e5['co2_saved_kg']:,} kg CO2e/mo** "
             f"(from {e5['co2_base_kg']:,} kg, ~{(e5['co2_saved_kg']/max(1,e5['co2_base_kg'])*100):.0f}% less).")
    L.append("- 'Optimal' depends on priorities: europe-north1 is cleanest AND cheap, but latency to")
    L.append("  US users is worst — fine for interruptible *training*, wrong for user-facing inference.\n")
    return "\n".join(L)


def run(verbose: bool = True) -> dict:
    e1, e2, e3, e4, e5 = (ext1_tier_policy(), ext2_right_size_mbu(), ext3_cache_economics(),
                          ext4_reasoning_budget(), ext5_carbon_scheduling())
    md = _md(e1, e2, e3, e4, e5)
    _os.makedirs(OUT, exist_ok=True)
    path = _os.path.join(OUT, "your_turn.md")
    with open(path, "w") as f:
        f.write(md)
    if verbose:
        print("== Your Turn (5 extensions) ==")
        print(f"Ext1 tier policy : old {e1['old_pct']:.1f}% -> new {e1['new_pct']:.1f}% savings "
              f"({e1['new_pct']-e1['old_pct']:+.1f} pts)")
        print(f"Ext2 right-size  : {len(e2['picks'])} GPUs, ${e2['monthly_savings']:,.0f}/mo saved")
        print(f"Ext3 cache       : break-even reads {e3['break_even']}, worth={e3['worth']}")
        print(f"Ext4 reasoning   : {e4['rea_traffic_pct']:.1f}% traffic / {e4['rea_energy_pct']:.1f}% energy; "
              f"50% gate saves {e4['wh_saved_daily']:,.0f} Wh/day")
        print(f"Ext5 carbon      : move to {e5['clean']} -> save {e5['co2_saved_kg']:,} kg CO2e/mo")
        print(f"Written: {path}")
    return {"e1": e1, "e2": e2, "e3": e3, "e4": e4, "e5": e5}


if __name__ == "__main__":
    run()
