"""
P1-3 Strict TRAIN+VAL Robustness, Midpoint-Rank Fix, T+1 Open Execution & Sector Diagnostics
=============================================================================================
OOS (2024-01-01 ~ 2026-12-02) REMAINS 100% LOCKED IN THIS SCRIPT!
"""
from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from research_p1_factors import build_or_load_matrix, compute_factors, FifoDividendTaxLedger, load_dividend_pit_events
from research_p1_portfolio import run_daily_mtm_backtest


def cs_midpoint_rank(
    arr: np.ndarray,
    mask: np.ndarray,
    industries: np.ndarray | None = None,
    min_ind_n: int = 12,
    use_zscore: bool = False,
) -> np.ndarray:
    """
    Proper midpoint percentile rank (r + 0.5) / n in (0, 1) — eliminates small-industry edge inflation!
    When use_zscore=True, computes winsorized [-2.5, +2.5] industry z-score mapped to [0, 1].
    """
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float32)

    def _score_vec(vals: np.ndarray) -> np.ndarray:
        n = len(vals)
        order = np.argsort(vals, kind="mergesort")
        r = np.empty(n, dtype=np.float32)
        r[order] = (np.arange(n, dtype=np.float32) + 0.5) / float(n)
        if not use_zscore:
            return r
        # Normal-score / z-score of rank (more tail-responsive without outlier explosion)
        # Approximate probit via clipped standardized rank or z-score of winsorized vals
        lo, hi = np.nanpercentile(vals, [2.0, 98.0])
        vc = np.clip(vals, lo, hi)
        sd = float(np.std(vc))
        if sd < 1e-9:
            return r
        z = np.clip((vc - float(np.mean(vc))) / sd, -2.5, 2.5)
        return ((z + 2.5) / 5.0).astype(np.float32)

    if industries is None:
        for t in range(T):
            m = mask[t] & np.isfinite(arr[t])
            if int(m.sum()) < 30:
                continue
            out[t, m] = _score_vec(arr[t, m])
        return out

    uniq_ind, ind_inv = np.unique(industries, return_inverse=True)
    n_ind = len(uniq_ind)
    for t in range(T):
        m = mask[t] & np.isfinite(arr[t])
        if int(m.sum()) < 30:
            continue
        # Global baseline for small industries (< min_ind_n stocks)
        out[t, m] = _score_vec(arr[t, m])
        idx_m = np.flatnonzero(m)
        ind_m = ind_inv[idx_m]
        for g in range(n_ind):
            loc = idx_m[ind_m == g]
            if len(loc) >= min_ind_n:
                out[t, loc] = _score_vec(arr[t, loc])
    return out


def build_indneutral_score(
    d: dict,
    f: dict,
    *,
    min_mv: float = 50.0,
    min_ind_n: int = 12,
    use_zscore: bool = False,
    global_blend: float = 0.0,
    include_bp_roe: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    elig = (
        f["base_tradable"]
        & (d["total_mv"] >= min_mv)
        & np.isfinite(d["pe_ttm"]) & (d["pe_ttm"] > 0) & (d["pe_ttm"] <= 80.0)
        & np.isfinite(d["eps_ttm"]) & (d["eps_ttm"] > 0.02)
        & np.isfinite(d["ocf_ps_ttm"]) & (d["ocf_ps_ttm"] > 0)
        & np.isfinite(d["roe_ttm"]) & (d["roe_ttm"] >= 5.0)
    )
    inds = d["industries"]

    def _rk(k: str) -> np.ndarray:
        ri = cs_midpoint_rank(f[k], elig, industries=inds, min_ind_n=min_ind_n, use_zscore=use_zscore)
        if global_blend <= 0.0:
            return ri
        rg = cs_midpoint_rank(f[k], elig, industries=None, use_zscore=use_zscore)
        return (1.0 - global_blend) * ri + global_blend * rg

    r_dv = _rk("dv_ttm")
    r_ocfy = _rk("ocf_yield")
    r_dep = _rk("ep_ttm")
    r_qcf = _rk("ocf_to_eps")
    r_lt60 = _rk("low_turn60")
    r_ldv60 = _rk("low_downvol60")

    pairs = [
        (r_dv, 0.20),
        (r_ocfy, 0.18),
        (r_dep, 0.15),
        (r_qcf, 0.12),
        (r_lt60, 0.20),
        (r_ldv60, 0.15),
    ]
    if include_bp_roe:
        r_bp = _rk("bp")
        r_roe = _rk("roe_ttm")
        pairs = [
            (r_dv, 0.18),
            (r_ocfy, 0.15),
            (r_dep, 0.14),
            (r_bp, 0.08),
            (r_qcf, 0.10),
            (r_roe, 0.05),
            (r_lt60, 0.17),
            (r_ldv60, 0.13),
        ]

    num = np.zeros_like(r_dv, dtype=np.float32)
    den = np.zeros_like(r_dv, dtype=np.float32)
    for arr, w in pairs:
        ok = np.isfinite(arr)
        num += np.where(ok, arr * w, 0.0)
        den += np.where(ok, w, 0.0)
    score = np.where(den > 0.5, num / np.maximum(den, 1e-6), np.nan)
    return score, elig


def run_open_exec_check(d: dict, f: dict, score: np.ndarray, elig: np.ndarray, start_date: str, end_date: str, **kw) -> dict:
    """Temporarily replace execution price with T+1 open (by running custom open-price sim) to check close vs open sensitivity."""
    # Simple clean wrapper: compute ratio of open/close on T+1 trade days by adjusting slippage ~ open-to-close gap check
    # Even better: run exact T+1 open execution directly!
    dates = d["dates"]
    close = d["close"].astype(np.float64)
    open_p = d["open"].astype(np.float64)
    raw_close = d["raw_close"].astype(np.float64)
    vol = d["volume"].astype(np.float64)
    mv = d["total_mv"].astype(np.float64)
    amt20 = f["amt20"].astype(np.float64)
    ret1 = f["ret1"].astype(np.float64)
    is_st = d["is_st"]
    pe_ttm = d["pe_ttm"].astype(np.float64)
    industries = d["industries"]
    last_v = d["last_valid_idx"]
    is_delist = d["list_status"] == "D"

    n_hold = kw.get("n_hold", 30)
    buf_rank = kw.get("buf_rank", 120)
    rebal_days = kw.get("rebal_days", 40)
    max_per_ind = kw.get("max_per_ind", 4)
    base_slip_bps = kw.get("base_slip_bps", 15.0)
    small_slip_bps = kw.get("small_slip_bps", 20.0)
    enable_div_tax = kw.get("enable_div_tax", True)
    comm_bps = 2.5

    if enable_div_tax and ("div_tax_ratio" not in d):
        load_dividend_pit_events(d)
    div_ledger = FifoDividendTaxLedger(d.get("div_tax_ratio"), enabled=enable_div_tax)

    i_start = max(130, int(np.searchsorted(dates, start_date, side="left")))
    i_end = min(len(dates) - 1, int(np.searchsorted(dates, end_date, side="right")) - 1)

    cash = 1.0
    shares: dict[int, float] = {}
    last_px: dict[int, float] = {}
    pending_sells: set[int] = set()
    pending_buys: list[int] = []
    nav = np.full(i_end - i_start + 1, np.nan, dtype=np.float64)
    exec_days = set(range(i_start, i_end + 1, rebal_days))
    ind_hist: dict[str, int] = {}

    for t in range(i_start, i_end + 1):
        d_str = dates[t]
        stamp = 0.0010 if d_str < "2023-08-28" else 0.0005
        comm = comm_bps / 10000.0

        div_ledger.accrue_day(t, d_str, last_px)

        for ci in list(shares.keys()):
            if np.isfinite(close[t, ci]) and close[t, ci] > 0:
                last_px[ci] = float(close[t, ci])
            if is_delist[ci] and t >= last_v[ci]:
                liq_p = float(close[last_v[ci], ci]) * 0.90
                div_tax = div_ledger.sell_fifo(ci, shares[ci], d_str, full_close=True)
                cash += shares[ci] * liq_p * (1.0 - comm - stamp - small_slip_bps / 10000.0) - div_tax
                del shares[ci]
                last_px.pop(ci, None)
                pending_sells.discard(ci)

        if t in exec_days:
            t_sig = t - 1
            sc = score[t_sig]
            el = elig[t_sig] & np.isfinite(sc)
            el_idx = np.flatnonzero(el)
            if len(el_idx) >= n_hold:
                ranked = el_idx[np.argsort(-sc[el_idx], kind="mergesort")]
                rank_of = {int(ci): r + 1 for r, ci in enumerate(ranked)}
                kept = []
                ind_c: dict[str, int] = {}
                for ci in list(shares.keys()):
                    hard_bad = bool(is_st[t_sig, ci]) or (np.isfinite(raw_close[t_sig, ci]) and raw_close[t_sig, ci] < 2.0) or (np.isfinite(pe_ttm[t_sig, ci]) and pe_ttm[t_sig, ci] < 0)
                    if (not hard_bad) and rank_of.get(ci, 999999) <= buf_rank:
                        kept.append(ci)
                        ind_c[str(industries[ci])] = ind_c.get(str(industries[ci]), 0) + 1
                    else:
                        pending_sells.add(ci)
                need = max(0, n_hold - len(kept))
                buy_l = []
                for ci in ranked:
                    ci_i = int(ci)
                    if ci_i in shares:
                        continue
                    ins = str(industries[ci_i])
                    if ind_c.get(ins, 0) >= max_per_ind:
                        continue
                    buy_l.append(ci_i)
                    ind_c[ins] = ind_c.get(ins, 0) + 1
                    if len(buy_l) >= need + 8:
                        break
                pending_buys = buy_l

        # Execute at T+1 OPEN price! (Check open gap limit-up/down vs prev close)
        for ci in list(pending_sells):
            if ci not in shares:
                pending_sells.discard(ci)
                continue
            op = open_p[t, ci]
            pc = close[t - 1, ci]
            if np.isfinite(op) and op > 0 and np.isfinite(vol[t, ci]) and vol[t, ci] > 0:
                if not (np.isfinite(pc) and pc > 0 and (op / pc - 1.0) <= -0.095):
                    sr = (small_slip_bps if (mv[t, ci] < 50.0 or amt20[t, ci] < 1e8) else base_slip_bps) / 10000.0
                    div_tax = div_ledger.sell_fifo(ci, shares[ci], d_str, full_close=True)
                    cash += shares[ci] * op * (1.0 - sr - comm - stamp) - div_tax
                    del shares[ci]
                    last_px.pop(ci, None)
                    pending_sells.discard(ci)

        if pending_buys and len(shares) < n_hold and cash > 1e-4:
            cur_eq = cash + sum(shares[ci] * (float(open_p[t, ci]) if np.isfinite(open_p[t, ci]) and open_p[t, ci] > 0 else last_px.get(ci, 0.0)) for ci in shares)
            slots = n_hold - len(shares)
            trad_now = []
            for ci in pending_buys:
                if ci in shares:
                    continue
                op = open_p[t, ci]
                pc = close[t - 1, ci]
                if np.isfinite(op) and op > 0 and np.isfinite(vol[t, ci]) and vol[t, ci] > 0:
                    if not (np.isfinite(pc) and pc > 0 and (op / pc - 1.0) >= 0.095):
                        trad_now.append(ci)
            chosen = trad_now[:slots]
            if chosen:
                per_slot = min(cash * 0.999 / len(chosen), cur_eq / n_hold * 1.05)
                for ci in chosen:
                    spend = min(per_slot, cash)
                    op = float(open_p[t, ci])
                    sr = (small_slip_bps if (mv[t, ci] < 50.0 or amt20[t, ci] < 1e8) else base_slip_bps) / 10000.0
                    gross_b = spend / (1.0 + sr + comm)
                    bought_sh = gross_b / op
                    shares[ci] = bought_sh
                    div_ledger.add_lot(ci, d_str, bought_sh)
                    last_px[ci] = float(close[t, ci]) if np.isfinite(close[t, ci]) and close[t, ci] > 0 else op
                    cash -= spend
                    pending_buys = [x for x in pending_buys if x != ci]
            if len(shares) >= n_hold:
                pending_buys = []

        if t in exec_days:
            for ci in shares:
                ins = str(industries[ci])
                ind_hist[ins] = ind_hist.get(ins, 0) + 1

        eq_val = cash + sum(shares[ci] * last_px.get(ci, 0.0) for ci in shares)
        nav[t - i_start] = eq_val

    nav = nav / nav[0]
    dr = np.diff(nav) / nav[:-1]
    yrs = len(dr) / 242.0
    cagr = (nav[-1] ** (1.0 / yrs) - 1.0) * 100.0
    ann_v = np.std(dr, ddof=1) * np.sqrt(242.0) * 100.0
    shp = (np.mean(dr) * 242.0 - 0.02) / (ann_v / 100.0 + 1e-12)
    mdd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0)) * 100.0
    ann_div_tax = float((div_ledger.total_div_tax / max(yrs, 1e-6)) / float(np.mean(nav))) * 100.0
    return {"cagr": cagr, "vol": ann_v, "sharpe": shp, "max_dd": mdd, "ann_div_tax": ann_div_tax, "ind_hist": ind_hist}


if __name__ == "__main__":
    d = build_or_load_matrix(force_rebuild=False)
    f = compute_factors(d)

    print("\n=== 1. CHECK MIDPOINT RANK FIX + MIN_IND_N + ZSCORE + GLOBAL BLEND (MV>=50亿, TRN & VAL ONLY) ===")
    print(f"{'Variant':<30} | {'TRN_CAGR':>8} {'TRN_Ex':>7} {'TRN_Shp':>7} {'TRN_DD':>7} | {'VAL_CAGR':>8} {'VAL_Ex':>7} {'VAL_Shp':>7} {'VAL_DD':>7} | {'Turn':>5}")
    print("-" * 116)
    variants = [
        ("MidRank_Ind12_Pure", dict(min_ind_n=12, use_zscore=False, global_blend=0.0, include_bp_roe=False)),
        ("MidRank_Ind15_Pure", dict(min_ind_n=15, use_zscore=False, global_blend=0.0, include_bp_roe=False)),
        ("MidRank_Ind12_Glob20", dict(min_ind_n=12, use_zscore=False, global_blend=0.20, include_bp_roe=False)),
        ("MidRank_Ind12_WithBP_ROE", dict(min_ind_n=12, use_zscore=False, global_blend=0.0, include_bp_roe=True)),
        ("ZScore_Ind12_Pure", dict(min_ind_n=12, use_zscore=True, global_blend=0.0, include_bp_roe=False)),
    ]
    best_sc, best_el = None, None
    for vname, vkw in variants:
        sc, el = build_indneutral_score(d, f, min_mv=50.0, **vkw)
        if vname == "MidRank_Ind12_Pure":
            best_sc, best_el = sc, el
        r_t = run_daily_mtm_backtest(d, f, sc, el, start_date="2016-01-04", end_date="2021-12-31", n_hold=30, buf_rank=120, rebal_days=40, max_per_ind=3)
        r_v = run_daily_mtm_backtest(d, f, sc, el, start_date="2022-01-04", end_date="2023-12-29", n_hold=30, buf_rank=120, rebal_days=40, max_per_ind=3)
        print(
            f"{vname:<30} | {r_t['cagr']:+7.2f}% {r_t['excess_cagr']:+6.2f}% {r_t['sharpe']:+7.2f} {r_t['max_dd']:+6.1f}% | "
            f"{r_v['cagr']:+7.2f}% {r_v['excess_cagr']:+6.2f}% {r_v['sharpe']:+7.2f} {r_v['max_dd']:+6.1f}% | {r_t['ann_turn']:4.2f}x"
        )

    print("\n=== 2. ROBUSTNESS PARAMETER GRID ON MidRank_Ind12_Pure (MV>=50亿, TRN & VAL ONLY) ===")
    print(f"{'Config (N/Buf/Reb/Cap/Wt)':<30} | {'TRN_CAGR':>8} {'TRN_Shp':>7} {'TRN_DD':>7} | {'VAL_CAGR':>8} {'VAL_Shp':>7} {'VAL_DD':>7} | {'Turn':>5} {'Cost%':>6}")
    print("-" * 110)
    grid = [
        ("N25_Buf100_R40_C3_EW", dict(n_hold=25, buf_rank=100, rebal_days=40, max_per_ind=3, inv_vol_weight=False)),
        ("N30_Buf120_R40_C3_EW", dict(n_hold=30, buf_rank=120, rebal_days=40, max_per_ind=3, inv_vol_weight=False)),
        ("N30_Buf150_R40_C3_EW", dict(n_hold=30, buf_rank=150, rebal_days=40, max_per_ind=3, inv_vol_weight=False)),
        ("N30_Buf180_R60_C3_EW", dict(n_hold=30, buf_rank=180, rebal_days=60, max_per_ind=3, inv_vol_weight=False)),
        ("N30_Buf120_R20_C3_EW", dict(n_hold=30, buf_rank=120, rebal_days=20, max_per_ind=3, inv_vol_weight=False)),
        ("N30_Buf120_R60_C3_EW", dict(n_hold=30, buf_rank=120, rebal_days=60, max_per_ind=3, inv_vol_weight=False)),
        ("N30_Buf150_R60_C3_InvV", dict(n_hold=30, buf_rank=150, rebal_days=60, max_per_ind=3, inv_vol_weight=True)),
        ("N40_Buf160_R60_C4_EW", dict(n_hold=40, buf_rank=160, rebal_days=60, max_per_ind=4, inv_vol_weight=False)),
        ("N20_Buf80_R40_C2_EW", dict(n_hold=20, buf_rank=80, rebal_days=40, max_per_ind=2, inv_vol_weight=False)),
    ]
    for gname, gkw in grid:
        r_t = run_daily_mtm_backtest(d, f, best_sc, best_el, start_date="2016-01-04", end_date="2021-12-31", **gkw)
        r_v = run_daily_mtm_backtest(d, f, best_sc, best_el, start_date="2022-01-04", end_date="2023-12-29", **gkw)
        print(
            f"{gname:<30} | {r_t['cagr']:+7.2f}% {r_t['sharpe']:+7.2f} {r_t['max_dd']:+6.1f}% | "
            f"{r_v['cagr']:+7.2f}% {r_v['sharpe']:+7.2f} {r_v['max_dd']:+6.1f}% | {r_t['ann_turn']:4.2f}x {r_t['ann_cost']:5.2f}%"
        )

    print("\n=== 3. T+1 OPEN EXECUTION CHECK & INDUSTRY CONCENTRATION CHECK (N30_Buf150_R60_C3_EW, TRN+VAL) ===")
    ro_t = run_open_exec_check(d, f, best_sc, best_el, "2016-01-04", "2021-12-31", n_hold=30, buf_rank=150, rebal_days=60, max_per_ind=3)
    ro_v = run_open_exec_check(d, f, best_sc, best_el, "2022-01-04", "2023-12-29", n_hold=30, buf_rank=150, rebal_days=60, max_per_ind=3)
    print(f"  T+1 OPEN EXEC | TRN: CAGR={ro_t['cagr']:+.2f}%, Sharpe={ro_t['sharpe']:+.2f}, MaxDD={ro_t['max_dd']:+.1f}% | VAL: CAGR={ro_v['cagr']:+.2f}%, Sharpe={ro_v['sharpe']:+.2f}, MaxDD={ro_v['max_dd']:+.1f}%")
    tot_ind = {}
    for src in (ro_t["ind_hist"], ro_v["ind_hist"]):
        for k, v in src.items():
            tot_ind[k] = tot_ind.get(k, 0) + v
    tot_slots = sum(tot_ind.values())
    top12 = sorted(tot_ind.items(), key=lambda x: -x[1])[:12]
    print(f"  Distinct industries held across 2016-2023: {len(tot_ind)}")
    print("  Top 12 industry weights:", ", ".join(f"{k}:{v/tot_slots*100:.1f}%" for k, v in top12))
