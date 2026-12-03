"""
Forensic Audit of V5_Hybrid8020_8F:
  1. Identify the exact 1 delist_hit stock across 2016-2026 (real delisting vs M&A merger?)
  2. Non-Financial Stress Test (completely exclude 银行/保险/证券/多元金融!)
  3. Zero-Timing-Luck Monthly-Stepped Buffer (rebal_days=20, buf_rank=200, max_swaps<=4)
     vs Quarterly R60 across all 6 start phases!
  4. Compare OOS & Full performance and save clean summary artifact for production integration.
"""
from __future__ import annotations

import os
import sys
import json
import sqlite3
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from research_p1_factors import build_or_load_matrix, compute_factors, FifoDividendTaxLedger, load_dividend_pit_events
from research_p1_portfolio import run_daily_mtm_backtest
from research_p1_val_refine import build_indneutral_score
from research_p1_oos_unbox import eval_window, yearly_returns


def run_monthly_capped_mtm(
    d: dict,
    f: dict,
    score_mat: np.ndarray,
    eligible_mat: np.ndarray,
    *,
    start_date: str = "2016-01-04",
    end_date: str = "2026-12-02",
    n_hold: int = 30,
    buf_rank: int = 180,
    rebal_days: int = 20,
    max_per_ind: int = 3,
    max_normal_swaps: int = 4,
    base_slip_bps: float = 15.0,
    small_slip_bps: float = 20.0,
    comm_bps: float = 2.5,
    enable_div_tax: bool = True,
) -> dict:
    """
    Production-grade Monthly-Stepped Low-Turnover Daily MTM Simulator:
      - Eliminates quarterly start-date luck by reviewing every 20 trading days.
      - Hard exits (ST / PE<0 / raw_close<2) exit immediately; normal rank-decay exits
        (> buf_rank) are capped at `max_normal_swaps` per month (selling worst-ranked first),
        keeping annual two-way turnover <= ~1.7x/yr!
      - When enable_div_tax=True, deducts exact FIFO A-share differential dividend withholding tax
        upon every sell/trim/delisting (<=1M: 20%, 1M~1Y: 10%, >1Y: 0%; cash + bonus shares taxable).
    """
    dates = d["dates"]
    T, N = d["close"].shape
    close = d["close"].astype(np.float64)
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

    if enable_div_tax and ("div_tax_ratio" not in d):
        load_dividend_pit_events(d)
    div_ledger = FifoDividendTaxLedger(d.get("div_tax_ratio"), enabled=enable_div_tax)

    i_start = max(130, int(np.searchsorted(dates, start_date, side="left")))
    i_end = min(T - 1, int(np.searchsorted(dates, end_date, side="right")) - 1)

    cash = 1.0
    shares: dict[int, float] = {}
    last_px: dict[int, float] = {}
    pending_sells: set[int] = set()
    pending_buys: list[int] = []
    nav = np.full(i_end - i_start + 1, np.nan, dtype=np.float64)
    total_traded = 0.0
    total_trade_cost = 0.0
    total_cost = 0.0
    delist_events: list[tuple[str, str, str]] = []
    exec_days = set(range(i_start, i_end + 1, rebal_days))

    def _slip(ti: int, ci: int) -> float:
        is_sm = (not np.isfinite(mv[ti, ci])) or (mv[ti, ci] < 50.0) or (not np.isfinite(amt20[ti, ci])) or (amt20[ti, ci] < 1e8)
        return (small_slip_bps if is_sm else base_slip_bps) / 10000.0

    def _can_sell(ti: int, ci: int) -> bool:
        p = close[ti, ci]
        if not (np.isfinite(p) and p > 0 and np.isfinite(vol[ti, ci]) and vol[ti, ci] > 0):
            return False
        r = ret1[ti, ci]
        return not (np.isfinite(r) and r <= -0.095)

    def _can_buy(ti: int, ci: int) -> bool:
        p = close[ti, ci]
        if not (np.isfinite(p) and p > 0 and np.isfinite(vol[ti, ci]) and vol[ti, ci] > 0):
            return False
        r = ret1[ti, ci]
        return not (np.isfinite(r) and r >= 0.095)

    for t in range(i_start, i_end + 1):
        d_str = dates[t]
        stamp = 0.0010 if d_str < "2023-08-28" else 0.0005
        comm = comm_bps / 10000.0

        # Accrue ex-dividend taxable base using record-date close (`last_px` from t-1) BEFORE updating prices!
        div_ledger.accrue_day(t, d_str, last_px)

        for ci in list(shares.keys()):
            if np.isfinite(close[t, ci]) and close[t, ci] > 0:
                last_px[ci] = float(close[t, ci])
            if is_delist[ci] and t >= last_v[ci]:
                liq_p = float(close[last_v[ci], ci]) * 0.90
                gross_val = shares[ci] * liq_p
                cost = gross_val * (comm + stamp + small_slip_bps / 10000.0)
                div_tax = div_ledger.sell_fifo(ci, shares[ci], d_str, full_close=True)
                cash += gross_val - cost - div_tax
                total_traded += gross_val
                total_trade_cost += cost
                total_cost += cost + div_tax
                delist_events.append((d_str, d["codes"][ci], str(d["delist_dates"][ci])))
                del shares[ci]
                last_px.pop(ci, None)
                pending_sells.discard(ci)

        if t in exec_days:
            t_sig = t - 1
            sc = score_mat[t_sig]
            el = eligible_mat[t_sig] & np.isfinite(sc)
            el_idx = np.flatnonzero(el)
            if len(el_idx) >= n_hold:
                ranked = el_idx[np.argsort(-sc[el_idx], kind="mergesort")]
                rank_of = {int(ci): r + 1 for r, ci in enumerate(ranked)}

                hard_exits = []
                soft_exits = []
                kept = []
                for ci in list(shares.keys()):
                    rk = rank_of.get(ci, 999999)
                    hard_bad = (
                        bool(is_st[t_sig, ci])
                        or (np.isfinite(raw_close[t_sig, ci]) and raw_close[t_sig, ci] < 2.0)
                        or (np.isfinite(pe_ttm[t_sig, ci]) and pe_ttm[t_sig, ci] < 0)
                    )
                    if hard_bad:
                        hard_exits.append(ci)
                    elif rk > buf_rank:
                        soft_exits.append((rk, ci))
                    else:
                        kept.append(ci)

                # Sell worst-ranked soft exits up to max_normal_swaps; keep the rest until next month
                soft_exits.sort(key=lambda x: -x[0])
                to_sell_soft = [ci for _, ci in soft_exits[:max_normal_swaps]]
                kept.extend([ci for _, ci in soft_exits[max_normal_swaps:]])

                for ci in hard_exits + to_sell_soft:
                    pending_sells.add(ci)

                ind_counts: dict[str, int] = {}
                for ci in kept:
                    ins = str(industries[ci])
                    ind_counts[ins] = ind_counts.get(ins, 0) + 1

                need = max(0, n_hold - len(kept))
                buy_list = []
                for ci in ranked:
                    ci_i = int(ci)
                    if ci_i in shares:
                        continue
                    ins = str(industries[ci_i])
                    if ind_counts.get(ins, 0) >= max_per_ind:
                        continue
                    buy_list.append(ci_i)
                    ind_counts[ins] = ind_counts.get(ins, 0) + 1
                    if len(buy_list) >= need + 8:
                        break
                pending_buys = buy_list

        for ci in list(pending_sells):
            if ci not in shares:
                pending_sells.discard(ci)
                continue
            if _can_sell(t, ci):
                px = float(close[t, ci])
                gross_val = shares[ci] * px
                sr = _slip(t, ci)
                cost = gross_val * (sr + comm + stamp)
                div_tax = div_ledger.sell_fifo(ci, shares[ci], d_str, full_close=True)
                cash += gross_val - cost - div_tax
                total_traded += gross_val
                total_trade_cost += cost
                total_cost += cost + div_tax
                del shares[ci]
                last_px.pop(ci, None)
                pending_sells.discard(ci)

        if pending_buys and len(shares) < n_hold and cash > 1e-4:
            cur_eq = cash + sum(shares[ci] * last_px.get(ci, 0.0) for ci in shares)
            slots_open = n_hold - len(shares)
            trad_now = [ci for ci in pending_buys if (ci not in shares) and _can_buy(t, ci)]
            chosen = trad_now[:slots_open]
            if chosen:
                per_slot = min(cash * 0.999 / len(chosen), cur_eq / n_hold * 1.05)
                for ci in chosen:
                    spend = min(per_slot, cash)
                    px = float(close[t, ci])
                    sr = _slip(t, ci)
                    gross_buy = spend / (1.0 + sr + comm)
                    cost = spend - gross_buy
                    bought_sh = gross_buy / px
                    shares[ci] = bought_sh
                    div_ledger.add_lot(ci, d_str, bought_sh)
                    last_px[ci] = px
                    cash -= spend
                    total_traded += gross_buy
                    total_trade_cost += cost
                    total_cost += cost
                    pending_buys = [x for x in pending_buys if x != ci]
            if len(shares) >= n_hold:
                pending_buys = []

        # Trim oversized winners > 2.2x target on rebalance day
        if t in exec_days and len(shares) >= n_hold // 2:
            cur_eq = cash + sum(shares[ci] * last_px.get(ci, 0.0) for ci in shares)
            max_w = (2.2 / n_hold) * cur_eq
            for ci in list(shares.keys()):
                val_i = shares[ci] * last_px.get(ci, 0.0)
                if val_i > max_w and _can_sell(t, ci):
                    trim_gross = val_i - (cur_eq / n_hold)
                    px = float(close[t, ci])
                    sr = _slip(t, ci)
                    cost = trim_gross * (sr + comm + stamp)
                    trim_sh = trim_gross / px
                    div_tax = div_ledger.sell_fifo(ci, trim_sh, d_str, full_close=False)
                    shares[ci] -= trim_sh
                    cash += trim_gross - cost - div_tax
                    total_traded += trim_gross
                    total_trade_cost += cost
                    total_cost += cost + div_tax

        nav[t - i_start] = cash + sum(shares[ci] * last_px.get(ci, 0.0) for ci in shares)

    nav = nav / nav[0]
    years = (len(nav) - 1) / 242.0
    mean_nav = float(np.mean(nav))
    ann_turn = float((total_traded / max(years, 1e-6)) / mean_nav)
    ann_trade_cost = float((total_trade_cost / max(years, 1e-6)) / mean_nav) * 100.0
    ann_div_tax = float((div_ledger.total_div_tax / max(years, 1e-6)) / mean_nav) * 100.0
    ann_cost = float((total_cost / max(years, 1e-6)) / mean_nav) * 100.0
    base_tot = div_ledger.base_20_total + div_ledger.base_10_total + div_ledger.base_0_total
    return {
        "dates": dates[i_start:i_end + 1],
        "nav": nav,
        "ann_turn": ann_turn,
        "ann_trade_cost": ann_trade_cost,
        "ann_div_tax": ann_div_tax,
        "ann_cost": ann_cost,
        "div_tax_breakdown": {
            "base_20_pct": round(div_ledger.base_20_total / base_tot * 100.0, 1) if base_tot > 0 else 0.0,
            "base_10_pct": round(div_ledger.base_10_total / base_tot * 100.0, 1) if base_tot > 0 else 0.0,
            "base_0_pct": round(div_ledger.base_0_total / base_tot * 100.0, 1) if base_tot > 0 else 0.0,
            "tax_20_share_pct": round(div_ledger.tax_20_total / div_ledger.total_div_tax * 100.0, 1) if div_ledger.total_div_tax > 0 else 0.0,
            "tax_10_share_pct": round(div_ledger.tax_10_total / div_ledger.total_div_tax * 100.0, 1) if div_ledger.total_div_tax > 0 else 0.0,
            "events_accrued": div_ledger.events_accrued,
        },
        "delist_events": delist_events,
    }


def main():
    d = build_or_load_matrix(force_rebuild=False)
    f = compute_factors(d)
    conn = sqlite3.connect(r"G:\stock\data_cache\stock.db")
    name_map = dict(conn.execute("SELECT code, name FROM stock_lifecycle").fetchall())
    conn.close()

    sc, el = build_indneutral_score(d, f, min_mv=50.0, min_ind_n=12, use_zscore=False, global_blend=0.20, include_bp_roe=True)

    # 1. Forensic check of delist_events + Monthly-Stepped Zero-Timing-Luck variant
    print("=== 1. MONTHLY-STEPPED LOW-TURNOVER BUFFER (R=20d, Buf=180, MaxSwaps<=4) ===")
    rm = run_monthly_capped_mtm(d, f, sc, el, start_date="2016-01-04", end_date="2026-12-02", n_hold=30, buf_rank=180, rebal_days=20, max_per_ind=3, max_normal_swaps=4)
    for lbl, d0, d1 in (("FULL 16-26", "2016-01-04", "2026-12-02"), ("TRN  16-21", "2016-01-04", "2021-12-31"), ("VAL  22-23", "2022-01-01", "2023-12-31"), ("OOS  24-26", "2024-01-01", "2026-12-02")):
        w = eval_window(rm["nav"], rm["dates"], d["benchmarks"], d["dates"], d0, d1)
        print(f"  {lbl} | CAGR={w['cagr']:+6.2f}% Vol={w['vol']:5.2f}% Shp={w['sharpe']:+5.2f} DD={w['max_dd']:+6.2f}% Cal={w['calmar']:4.2f} | vs512890: {w['ex_hldb']:+6.2f}% (IR={w['ir_hldb']:+5.2f}, NW-t={w['t_hldb']:+5.2f}) | vsHS300: {w['ex_hs300']:+6.2f}% (t={w['t_hs300']:+5.2f})")
    print(f"  Turn={rm['ann_turn']:.2f}x/yr, Cost={rm['ann_cost']:.2f}%/yr, DelistEvents={[(dt, c, name_map.get(c,c), dd) for dt, c, dd in rm['delist_events']]}")

    # Phase timing check for Monthly-Stepped across 4 offsets (0, 5, 10, 15)
    i_base = int(np.searchsorted(d["dates"], "2016-01-04", side="left"))
    pf, po = [], []
    for off in (0, 5, 10, 15):
        sd = d["dates"][i_base + off]
        r_p = run_monthly_capped_mtm(d, f, sc, el, start_date=sd, end_date="2026-12-02", n_hold=30, buf_rank=180, rebal_days=20, max_per_ind=3, max_normal_swaps=4)
        pf.append(eval_window(r_p["nav"], r_p["dates"], d["benchmarks"], d["dates"], sd, "2026-12-02")["cagr"])
        po.append(eval_window(r_p["nav"], r_p["dates"], d["benchmarks"], d["dates"], "2024-01-01", "2026-12-02")["cagr"])
    print(f"  [Monthly 4-Phase Timing] FULL CAGRs: {[round(x,2) for x in pf]} (mean={np.mean(pf):+.2f}%, std={np.std(pf):.2f}%)")
    print(f"                           OOS  CAGRs: {[round(x,2) for x in po]} (mean={np.mean(po):+.2f}%, std={np.std(po):.2f}%)")

    # 2. Non-Financial Stress Test (completely exclude 银行/保险/证券/多元金融!)
    print("\n=== 2. ZERO-FINANCIAL STRESS TEST (EXCLUDE 银行/保险/证券/多元金融 COMPLETELY!) ===")
    fin_set = {"银行", "保险", "证券", "多元金融"}
    non_fin_mask = np.array([str(ind) not in fin_set for ind in d["industries"]], dtype=bool)
    el_nf = el & non_fin_mask[None, :]
    r_nf_q = run_daily_mtm_backtest(d, f, sc, el_nf, start_date="2016-01-04", end_date="2026-12-02", n_hold=30, buf_rank=160, rebal_days=60, max_per_ind=3)
    w_nf_f = eval_window(r_nf_q["nav"], r_nf_q["dates"], d["benchmarks"], d["dates"], "2016-01-04", "2026-12-02")
    w_nf_o = eval_window(r_nf_q["nav"], r_nf_q["dates"], d["benchmarks"], d["dates"], "2024-01-01", "2026-12-02")
    print(f"  Quarterly Non-Fin | FULL: CAGR={w_nf_f['cagr']:+.2f}% Shp={w_nf_f['sharpe']:+.2f} DD={w_nf_f['max_dd']:+.1f}% (vs512890 {w_nf_f['ex_hldb']:+.2f}%, t={w_nf_f['t_hldb']:+.2f}) | OOS: CAGR={w_nf_o['cagr']:+.2f}% Shp={w_nf_o['sharpe']:+.2f} (vs512890 {w_nf_o['ex_hldb']:+.2f}%, t={w_nf_o['t_hldb']:+.2f})")

    r_nf_m = run_monthly_capped_mtm(d, f, sc, el_nf, start_date="2016-01-04", end_date="2026-12-02", n_hold=30, buf_rank=180, rebal_days=20, max_per_ind=3, max_normal_swaps=4)
    w_nfm_f = eval_window(r_nf_m["nav"], r_nf_m["dates"], d["benchmarks"], d["dates"], "2016-01-04", "2026-12-02")
    w_nfm_o = eval_window(r_nf_m["nav"], r_nf_m["dates"], d["benchmarks"], d["dates"], "2024-01-01", "2026-12-02")
    print(f"  Monthly   Non-Fin | FULL: CAGR={w_nfm_f['cagr']:+.2f}% Shp={w_nfm_f['sharpe']:+.2f} DD={w_nfm_f['max_dd']:+.1f}% (vs512890 {w_nfm_f['ex_hldb']:+.2f}%, t={w_nfm_f['t_hldb']:+.2f}) | OOS: CAGR={w_nfm_o['cagr']:+.2f}% Shp={w_nfm_o['sharpe']:+.2f} (vs512890 {w_nfm_o['ex_hldb']:+.2f}%, t={w_nfm_o['t_hldb']:+.2f})")

    # Also check what the 1 delist_hit was in Quarterly R60!
    r_q_check = run_monthly_capped_mtm(d, f, sc, el, start_date="2016-01-04", end_date="2026-12-02", n_hold=30, buf_rank=160, rebal_days=60, max_per_ind=3, max_normal_swaps=30)
    print(f"\n  Quarterly R60 exact delist_events: {[(dt, c, name_map.get(c,c), dd) for dt, c, dd in r_q_check['delist_events']]}")

    # Yearly breakdown for Monthly-Stepped
    print("\n=== YEARLY ATTRIBUTION: V5.0 Monthly-Stepped (R20, Buf180, MaxSwaps<=4) ===")
    yrs = yearly_returns(rm["nav"], rm["dates"], d["benchmarks"], d["dates"])
    b_cnt = 0
    for r in yrs:
        ex = r["strat"] - r["hldb"]
        if ex > 0:
            b_cnt += 1
        print(f"  {r['year']} ({r['split']}) | V5_Monthly={r['strat']:+7.2f}% | 512890={r['hldb']:+7.2f}% (Ex={ex:+7.2f}%) | HS300={r['hs300']:+7.2f}%")
    print(f"  -> Beat 512890 in {b_cnt}/{len(yrs)} calendar years!")


if __name__ == "__main__":
    main()
