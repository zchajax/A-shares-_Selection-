"""
P1-4 ONE-SHOT LOCKED OOS UNBOXING (2024-01-01 ~ 2026-12-02) & FULL 11Y STRESS BATTERY
=====================================================================================
Pre-registered Candidates (frozen strictly from TRAIN 2016-2021 + VAL 2022-2023):
  1. V5_PureInd_8F    : 100% Ind-Neutral 8-factor (dv, ocfy, dep, bp, qcf, roe_dt, lt60, ldv60), N=30, Buf=160, R=60d, Cap=3
  2. V5_Hybrid8020_8F : 80% Ind-Neutral + 20% Global 8-factor, N=30, Buf=160, R=60d, Cap=3
  3. V5_PureInd_6F    : 100% Ind-Neutral 6-factor (dv, ocfy, dep, qcf, lt60, ldv60), N=30, Buf=180, R=60d, Cap=3
"""
from __future__ import annotations

import os
import sys
import json
import sqlite3
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from research_p1_factors import build_or_load_matrix, compute_factors
from research_p1_portfolio import run_daily_mtm_backtest
from research_p1_val_refine import build_indneutral_score, run_open_exec_check


def nw_t_stat(excess_daily: np.ndarray, lag: int = 5) -> float:
    n = len(excess_daily)
    if n < 20:
        return np.nan
    xc = excess_daily - np.mean(excess_daily)
    g0 = float(np.dot(xc, xc) / n)
    v = g0
    for l in range(1, lag + 1):
        w = 1.0 - l / (lag + 1.0)
        v += 2.0 * w * float(np.dot(xc[l:], xc[:-l]) / n)
    return float(np.mean(excess_daily) / np.sqrt(max(v, 1e-18) / n))


def eval_window(nav: np.ndarray, dates: list[str], benches: dict[str, np.ndarray], all_dates: list[str], d0: str, d1: str) -> dict:
    i0 = int(np.searchsorted(dates, d0, side="left"))
    i1 = int(np.searchsorted(dates, d1, side="right")) - 1
    seg = nav[i0:i1 + 1]
    seg = seg / seg[0]
    dr = np.diff(seg) / seg[:-1]
    yrs = len(dr) / 242.0
    cagr = (seg[-1] ** (1.0 / max(yrs, 1e-6)) - 1.0) * 100.0
    vol = float(np.std(dr, ddof=1) * np.sqrt(242.0)) * 100.0
    sharpe = float((np.mean(dr) * 242.0 - 0.02) / (vol / 100.0 + 1e-12))
    mdd = float(np.min(seg / np.maximum.accumulate(seg) - 1.0)) * 100.0
    calmar = cagr / (abs(mdd) + 1e-9)

    # Align benchmarks on exact same dates
    b_i0 = int(np.searchsorted(all_dates, dates[i0], side="left"))
    b_i1 = int(np.searchsorted(all_dates, dates[i1], side="left"))
    out = {"cagr": cagr, "vol": vol, "sharpe": sharpe, "max_dd": mdd, "calmar": calmar}
    for bk in ("hldb", "hs300", "zz500", "zz1000"):
        bseg = benches[bk][b_i0:b_i1 + 1]
        bseg = bseg / bseg[0]
        br = np.diff(bseg) / bseg[:-1]
        bcagr = (bseg[-1] ** (1.0 / max(yrs, 1e-6)) - 1.0) * 100.0
        ex = dr - br
        ir = float((np.mean(ex) * 242.0) / (np.std(ex, ddof=1) * np.sqrt(242.0) + 1e-12))
        out[f"{bk}_cagr"] = bcagr
        out[f"ex_{bk}"] = cagr - bcagr
        out[f"ir_{bk}"] = ir
        out[f"t_{bk}"] = nw_t_stat(ex)
    return out


def yearly_returns(nav: np.ndarray, dates: list[str], benches: dict[str, np.ndarray], all_dates: list[str]) -> list[dict]:
    yrs = sorted(set(d[:4] for d in dates))
    rows = []
    for y in yrs:
        idxs = [i for i, ds in enumerate(dates) if ds.startswith(y)]
        if len(idxs) < 10:
            continue
        i0, i1 = idxs[0], idxs[-1]
        prev_i = max(0, i0 - 1)
        r_strat = (nav[i1] / nav[prev_i] - 1.0) * 100.0
        rec = {"year": y, "split": "OOS" if y >= "2024" else ("VAL" if y >= "2022" else "TRN"), "strat": r_strat}
        for bk in ("hldb", "hs300", "zz500", "zz1000"):
            bi0 = int(np.searchsorted(all_dates, dates[prev_i], side="left"))
            bi1 = int(np.searchsorted(all_dates, dates[i1], side="left"))
            rec[bk] = (benches[bk][bi1] / benches[bk][bi0] - 1.0) * 100.0
        rows.append(rec)
    return rows


def main():
    d = build_or_load_matrix(force_rebuild=False)
    f = compute_factors(d)

    # Pre-registered candidates (ALL evaluated continuously from 2016-01-04 to 2026-12-02 so OOS holdings carry realistically from 2023!)
    cands = [
        ("V5_PureInd_8F", dict(min_mv=50.0, min_ind_n=12, use_zscore=False, global_blend=0.0, include_bp_roe=True), dict(n_hold=30, buf_rank=160, rebal_days=60, max_per_ind=3)),
        ("V5_Hybrid8020_8F", dict(min_mv=50.0, min_ind_n=12, use_zscore=False, global_blend=0.20, include_bp_roe=True), dict(n_hold=30, buf_rank=160, rebal_days=60, max_per_ind=3)),
        ("V5_PureInd_6F", dict(min_mv=50.0, min_ind_n=12, use_zscore=False, global_blend=0.0, include_bp_roe=False), dict(n_hold=30, buf_rank=180, rebal_days=60, max_per_ind=3)),
    ]

    print("\n================ ONE-SHOT LOCKED OOS UNBOXING (CONTINUOUS 2016-01-04 ~ 2026-12-02, MV>=50亿) ================")
    results = {}
    for cname, skw, bkw in cands:
        sc, el = build_indneutral_score(d, f, **skw)
        res = run_daily_mtm_backtest(d, f, sc, el, start_date="2016-01-04", end_date="2026-12-02", **bkw)
        w_full = eval_window(res["nav"], res["dates"], d["benchmarks"], d["dates"], "2016-01-04", "2026-12-02")
        w_trn = eval_window(res["nav"], res["dates"], d["benchmarks"], d["dates"], "2016-01-04", "2021-12-31")
        w_val = eval_window(res["nav"], res["dates"], d["benchmarks"], d["dates"], "2022-01-01", "2023-12-31")
        w_oos = eval_window(res["nav"], res["dates"], d["benchmarks"], d["dates"], "2024-01-01", "2026-12-02")
        results[cname] = (sc, el, bkw, res, w_full, w_trn, w_val, w_oos)

        print(f"\n>>> {cname} (Turn={res['ann_turn']:.2f}x/yr, Cost={res['ann_cost']:.2f}%/yr, DelistHits={res['delist_hits']})")
        for lbl, w in (("FULL 16-26", w_full), ("TRN  16-21", w_trn), ("VAL  22-23", w_val), ("OOS  24-26", w_oos)):
            print(
                f"  {lbl} | CAGR={w['cagr']:+6.2f}% Vol={w['vol']:5.2f}% Shp={w['sharpe']:+5.2f} MaxDD={w['max_dd']:+6.2f}% Calmar={w['calmar']:4.2f} | "
                f"vs512890: {w['ex_hldb']:+6.2f}% (IR={w['ir_hldb']:+5.2f}, NW-t={w['t_hldb']:+5.2f}) | "
                f"vsHS300: {w['ex_hs300']:+6.2f}% (NW-t={w['t_hs300']:+5.2f})"
            )

    # Print benchmarks summary for exact same windows
    print("\n>>> BENCHMARKS REFERENCE (EXACT SAME DATES 2016-01-04 ~ 2026-12-02)")
    ref_dates = results["V5_PureInd_8F"][3]["dates"]
    for bk, blbl in (("hldb", "512890 红利低波"), ("hs300", "510300 沪深300"), ("zz500", "510500 中证500"), ("zz1000", "512100 中证1000")):
        bi0 = int(np.searchsorted(d["dates"], ref_dates[0], side="left"))
        bi1 = int(np.searchsorted(d["dates"], ref_dates[-1], side="left"))
        bnav = d["benchmarks"][bk][bi0:bi1 + 1]
        bnav = bnav / bnav[0]
        wf = eval_window(bnav, ref_dates, d["benchmarks"], d["dates"], "2016-01-04", "2026-12-02")
        wo = eval_window(bnav, ref_dates, d["benchmarks"], d["dates"], "2024-01-01", "2026-12-02")
        print(
            f"  {blbl:<14} | FULL: CAGR={wf['cagr']:+6.2f}% Vol={wf['vol']:5.2f}% Shp={wf['sharpe']:+5.2f} DD={wf['max_dd']:+6.2f}% Cal={wf['calmar']:4.2f} | "
            f"OOS: CAGR={wo['cagr']:+6.2f}% Vol={wo['vol']:5.2f}% Shp={wo['sharpe']:+5.2f} DD={wo['max_dd']:+6.2f}% Cal={wo['calmar']:4.2f}"
        )

    # Detailed yearly + brutal stress tests on primary candidate V5_Hybrid8020_8F & V5_PureInd_8F
    for pick_name in ("V5_PureInd_8F", "V5_Hybrid8020_8F"):
        sc, el, bkw, res, wf, wt, wv, wo = results[pick_name]
        print(f"\n================ YEARLY ATTRIBUTION: {pick_name} ================")
        print(f"{'Year':<6} {'Split':<5} | {'Strategy':>9} {'512890':>9} {'Ex_HLDB':>9} | {'HS300':>8} {'ZZ500':>8} {'ZZ1000':>8}")
        print("-" * 76)
        yrs_r = yearly_returns(res["nav"], res["dates"], d["benchmarks"], d["dates"])
        beats_hldb = 0
        for r in yrs_r:
            ex = r["strat"] - r["hldb"]
            if ex > 0:
                beats_hldb += 1
            print(
                f"{r['year']:<6} {r['split']:<5} | {r['strat']:+8.2f}% {r['hldb']:+8.2f}% {ex:+8.2f}% | "
                f"{r['hs300']:+7.2f}% {r['zz500']:+7.2f}% {r['zz1000']:+7.2f}%"
            )
        print(f"  -> Beat 512890 in {beats_hldb}/{len(yrs_r)} calendar years!")

    # BRUTAL STRESS TESTS ON V5_PureInd_8F & V5_Hybrid8020_8F (whichever has strongest combined Full+OOS balance)
    pick = "V5_PureInd_8F"
    if results["V5_Hybrid8020_8F"][7]["sharpe"] > results["V5_PureInd_8F"][7]["sharpe"] and results["V5_Hybrid8020_8F"][4]["sharpe"] >= results["V5_PureInd_8F"][4]["sharpe"] - 0.03:
        pick = "V5_Hybrid8020_8F"
    sc, el, bkw, res, wf, wt, wv, wo = results[pick]
    g_blend = 0.20 if "Hybrid" in pick else 0.0
    print(f"\n================ BRUTAL INSTITUTIONAL STRESS BATTERY ON {pick} ================")

    # 1. T+1 Open Execution
    ro_full = run_open_exec_check(d, f, sc, el, "2016-01-04", "2026-12-02", **bkw)
    ro_oos = run_open_exec_check(d, f, sc, el, "2024-01-01", "2026-12-02", **bkw)
    print(f"  [Stress 1: T+1 OPEN Exec]  FULL: CAGR={ro_full['cagr']:+.2f}%, Shp={ro_full['sharpe']:+.2f}, DD={ro_full['max_dd']:+.1f}% | OOS: CAGR={ro_oos['cagr']:+.2f}%, Shp={ro_oos['sharpe']:+.2f}, DD={ro_oos['max_dd']:+.1f}%")

    # 2. Extreme Slippage Stress (25/35 bps & 40/50 bps)
    for sb, ss in ((25.0, 35.0), (40.0, 50.0)):
        rs = run_daily_mtm_backtest(d, f, sc, el, start_date="2016-01-04", end_date="2026-12-02", base_slip_bps=sb, small_slip_bps=ss, **bkw)
        ws_f = eval_window(rs["nav"], rs["dates"], d["benchmarks"], d["dates"], "2016-01-04", "2026-12-02")
        ws_o = eval_window(rs["nav"], rs["dates"], d["benchmarks"], d["dates"], "2024-01-01", "2026-12-02")
        print(f"  [Stress 2: Slip {sb:.0f}/{ss:.0f}bps] FULL: CAGR={ws_f['cagr']:+.2f}% (vs512890 {ws_f['ex_hldb']:+.2f}%, t={ws_f['t_hldb']:+.2f}) | OOS: CAGR={ws_o['cagr']:+.2f}% (vs512890 {ws_o['ex_hldb']:+.2f}%)")

    # 3. Capacity / Market-Cap Floor Stress (MV >= 30亿 / 50亿 / 100亿 / 200亿)
    for mv_f in (30.0, 50.0, 100.0, 200.0):
        scm, elm = build_indneutral_score(d, f, min_mv=mv_f, min_ind_n=12, use_zscore=False, global_blend=g_blend, include_bp_roe=True)
        rm = run_daily_mtm_backtest(d, f, scm, elm, start_date="2016-01-04", end_date="2026-12-02", **bkw)
        wm_f = eval_window(rm["nav"], rm["dates"], d["benchmarks"], d["dates"], "2016-01-04", "2026-12-02")
        wm_o = eval_window(rm["nav"], rm["dates"], d["benchmarks"], d["dates"], "2024-01-01", "2026-12-02")
        print(f"  [Stress 3: MV >= {mv_f:3.0f}亿]    FULL: CAGR={wm_f['cagr']:+.2f}% Shp={wm_f['sharpe']:+.2f} (vs512890 {wm_f['ex_hldb']:+.2f}%, t={wm_f['t_hldb']:+.2f}) | OOS: CAGR={wm_o['cagr']:+.2f}% Shp={wm_o['sharpe']:+.2f} (vs512890 {wm_o['ex_hldb']:+.2f}%)")

    # 4. Rebalance Start-Date Phase Sensitivity (Timing Luck Check across all 6 offsets!)
    i_base = int(np.searchsorted(d["dates"], "2016-01-04", side="left"))
    phase_full, phase_oos = [], []
    for off in (0, 10, 20, 30, 40, 50):
        sd_off = d["dates"][i_base + off]
        rp = run_daily_mtm_backtest(d, f, sc, el, start_date=sd_off, end_date="2026-12-02", **bkw)
        wp_f = eval_window(rp["nav"], rp["dates"], d["benchmarks"], d["dates"], sd_off, "2026-12-02")
        wp_o = eval_window(rp["nav"], rp["dates"], d["benchmarks"], d["dates"], "2024-01-01", "2026-12-02")
        phase_full.append(wp_f["cagr"])
        phase_oos.append(wp_o["cagr"])
    print(f"  [Stress 4: 6-Phase Timing] FULL CAGRs: {[round(x,2) for x in phase_full]} (mean={np.mean(phase_full):+.2f}%, std={np.std(phase_full):.2f}%)")
    print(f"                             OOS  CAGRs: {[round(x,2) for x in phase_oos]} (mean={np.mean(phase_oos):+.2f}%, std={np.std(phase_oos):.2f}%)")

    # 5. Live Today Snapshot (2026-12-02) Top-30 Portfolio Inspection!
    t_now = len(d["dates"]) - 1
    conn = sqlite3.connect(r"G:\stock\data_cache\stock.db")
    name_map = dict(conn.execute("SELECT code, name FROM stock_lifecycle").fetchall())
    conn.close()
    sc_now = sc[t_now]
    el_now = el[t_now] & np.isfinite(sc_now)
    idx_now = np.flatnonzero(el_now)
    ranked_now = idx_now[np.argsort(-sc_now[idx_now], kind="mergesort")]
    picked_now = []
    ind_cnt = {}
    for ci in ranked_now:
        ins = str(d["industries"][ci])
        if ind_cnt.get(ins, 0) >= 3:
            continue
        ind_cnt[ins] = ind_cnt.get(ins, 0) + 1
        picked_now.append(int(ci))
        if len(picked_now) >= 30:
            break

    print(f"\n================ LIVE TODAY TOP-30 PORTFOLIO ({d['dates'][t_now]}, {pick}) ================")
    print(f"{'Rk':>2} {'Code':<6} {'Name':<10} {'Industry':<10} | {'Score':>5} {'MV(亿)':>7} {'PE_TTM':>6} {'PB':>5} {'DV%':>5} {'OCFY%':>6} {'ROE%':>5} {'Turn60':>6}")
    print("-" * 96)
    t60 = pd.DataFrame(d["turnover"]).rolling(60, min_periods=30).mean().to_numpy()
    for rk, ci in enumerate(picked_now, 1):
        code = d["codes"][ci]
        nm = name_map.get(code, code)
        ins = str(d["industries"][ci])[:8]
        print(
            f"{rk:2d} {code:<6} {nm:<10} {ins:<10} | {sc_now[ci]*100:5.1f} {d['total_mv'][t_now,ci]:7.0f} "
            f"{d['pe_ttm'][t_now,ci]:6.1f} {d['pb'][t_now,ci]:5.2f} {d['dv_ttm'][t_now,ci]:5.2f} "
            f"{f['ocf_yield'][t_now,ci]*100:6.1f} {d['roe_ttm'][t_now,ci]:5.1f} {t60[t_now,ci]:6.2f}"
        )


if __name__ == "__main__":
    main()
