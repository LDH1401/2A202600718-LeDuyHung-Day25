"""Unit tests for the Your Turn engine extensions (Ext 1 + Ext 3).

These cover NEW functions only; they do not touch the graded-path assertions.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from finops import pricing


def test_recommend_tier_v2_spot_gated_by_reclaim_rate():
    # Calm flagship GPU, interruptible, part-time -> spot.
    r = pricing.recommend_tier_v2(20, True, job_days=14, gpu_type="H100")
    assert r["tier"] == "spot"
    # Flaky commodity card above the tolerance -> refused spot, falls to duty logic.
    r2 = pricing.recommend_tier_v2(8, True, job_days=22, gpu_type="A10G",
                                   interrupt_rate=0.30, max_tolerable_interrupt=0.15)
    assert r2["tier"] != "spot"


def test_recommend_tier_v2_reserved_term():
    # Steady 24/7, long-lived -> 3yr (deepest discount, pays above 55% duty).
    r = pricing.recommend_tier_v2(24, False, job_days=30, gpu_type="A100")
    assert r["tier"] == "reserved" and r["term"] == "3yr"
    # High duty but ephemeral job -> 1yr term to avoid a 3-year lock-in.
    r2 = pricing.recommend_tier_v2(24, False, job_days=3, gpu_type="A100")
    assert r2["tier"] == "reserved" and r2["term"] == "1yr"
    # Spiky -> on_demand.
    assert pricing.recommend_tier_v2(4, False, gpu_type="A100")["tier"] == "on_demand"


def test_cache_break_even_and_worth_it():
    # 25% write premium, 90% read discount -> break-even ~0.28 reads.
    be = pricing.cache_break_even_reads(0.25 * 3.0, 3.0, read_discount=0.10)
    assert abs(be - 0.25 / 0.90) < 1e-9
    # One re-read clears the break-even -> worth it.
    assert pricing.cache_is_worth_it(1.0, 0.25 * 3.0, 3.0) is True
    # Zero reuse -> never worth it.
    assert pricing.cache_is_worth_it(0.0, 0.25 * 3.0, 3.0) is False
