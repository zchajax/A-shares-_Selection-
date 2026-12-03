"""
P1-2 Institutional Low-Turnover Multi-Factor Portfolio Research (TRAIN & VAL ONLY)
==================================================================================
STRICT ANTI-OVERFITTING PROTOCOL:
  - This phase evaluates architectures STRICTLY on:
      * TRAIN : 2016-01-01 ~ 2021-12-31
      * VAL   : 2022-01-01 ~ 2023-12-31
  - OOS (2024-01-01 ~ 2026-12-02) is LOCKED and NOT printed until design is frozen.
  - Daily Mark-to-Market real cash & shares simulation:
      * Signal computed strictly from T close (with T-known PIT financials).
      * Orders executed at T+1 close (cannot buy if T+1 ret >= +9.5% or suspended;
        cannot sell if T+1 ret <= -9.5% or suspended — carried forward until tradable!).
      * Realistic costs:
          - Slippage: 15 bps one-way (20 bps if MV < 50亿 or amt20 < 1亿)
          - Commission: 2.5 bps both ways
          - Stamp tax: 10 bps sell pre-2023-08-28, 5 bps sell post-2023-08-28
      * Delisting while held: forced liquidation at last_valid_close * 0.90 (-10% haircut).
"""
from __future__ import annotations

import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from research_p1_factors import build_or_load_matrix, compute_factors, FifoDividendTaxLedger, load_dividend_pit_events


def cs_rank_mat(arr: np.ndarray, mask: np.ndarray, industries: np.ndarray | None = None) -> np.ndarray:
    """Cross-sectional percentile rank in [0, 1] per day (optionally industry-neutralized)."""
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    if industries is None:
        for t in range(T):
            m = mask[t] & np.isfinite(arr[t])
            cnt = int(m.sum())
            if cnt < 30:
                continue
            vals = arr[t, m]
            order = np.argsort(vals, kind="mergesort")
            ranks = np.empty(cnt, dtype=np.float32)
            ranks[order] = np.linspace(0.0, 1.0, cnt, dtype=np.float32)
            out[t, m] = ranks
        return out

    # Industry-neutralized percentile rank (fallback to global rank for tiny industries < 8 stocks)
    uniq_ind, ind_inv = np.unique(industries, return_inverse=True)
    n_ind = len(uniq_ind)
    for t in range(T):
        m = mask[t] & np.isfinite(arr[t])
        cnt = int(m.sum())
        if cnt < 30:
            continue
        # Global rank baseline
        vals_all = arr[t, m]
        ord_all = np.argsort(vals_all, kind="mergesort")
        r_all = np.empty(cnt, dtype=np.float32)
        r_all[ord_all] = np.linspace(0.0, 1.0, cnt, dtype=np.float32)
        out[t, m] = r_all

        # Within-industry rank for industries with >= 8 valid stocks on day t
        idx_m = np.flatnonzero(m)
        ind_m = ind_inv[idx_m]
        for g in range(n_ind):
            loc = idx_m[ind_m == g]
            if len(loc) >= 8:
                vg = arr[t, loc]
                og = np.argsort(vg, kind="mergesort")
                rg = np.empty(len(loc), dtype=np.float32)
                rg[og] = np.linspace(0.0, 1.0, len(loc), dtype=np.float32)
                out[t, loc] = rg
    return out


def cs_size_neutral_rank(arr: np.ndarray, log_mv: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Rank of OLS residual after regressing factor rank on log(MV) per day."""
    r_x = cs_rank_mat(arr, mask)
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        m = mask[t] & np.isfinite(r_x[t]) & np.isfinite(log_mv[t])
        cnt = int(m.sum())
        if cnt < 50:
            continue
        y = r_x[t, m].astype(np.float64)
        x = log_mv[t, m].astype(np.float64)
        xm = x - x.mean()
        ym = y - y.mean()
        beta = float(np.dot(xm, ym) / (np.dot(xm, xm) + 1e-12))
        resid = ym - beta * xm
        order = np.argsort(resid, kind="mergesort")
        ranks = np.empty(cnt, dtype=np.float32)
        ranks[order] = np.linspace(0.0, 1.0, cnt, dtype=np.float32)
        out[t, m] = ranks
    return out


def audit_factor_orthogonality(d: dict, f: dict):
    """Check correlation & size/industry-neutralized ICs strictly on TRAIN (2016-2021) & VAL (2022-2023)."""
    dates = np.array(d["dates"])
    trad = f["base_tradable"] & (d["total_mv"] >= 50.0)
    log_mv = np.log(np.where(d["total_mv"] > 1.0, d["total_mv"], np.nan)).astype(np.float32)
    fwd = f["fwd120"]

    trn_idxs = [i for i in range(130, len(dates) - 130, 40) if "2016-01-01" <= dates[i] <= "2021-12-31"]
    val_idxs = [i for i in range(130, len(dates) - 130, 40) if "2022-01-01" <= dates[i] <= "2023-12-31"]

    keys = ["dv_ttm", "ocf_yield", "deduct_ep", "ep_ttm", "bp", "ocf_to_eps", "roe_dt", "low_turn60", "low_downvol60"]
    print("\n=== SIZE-NEUTRAL & INDUSTRY-NEUTRAL IC AUDIT (fwd120, MV>=50亿, TRN+VAL ONLY) ===")
    print(f"{'Factor':<14} | {'Raw_TRN':>8} {'Raw_VAL':>8} | {'SzN_TRN':>8} {'SzN_VAL':>8} | {'IndN_TRN':>8} {'IndN_VAL':>8}")
    print("-" * 78)

    def _mean_ic(mat, idxs):
        ics = []
        for t in idxs:
            m = trad[t] & np.isfinite(mat[t]) & np.isfinite(fwd[t])
            if m.sum() < 100:
                continue
            rx = pd.Series(mat[t, m]).rank().to_numpy()
            ry = pd.Series(fwd[t, m]).rank().to_numpy()
            ic = np.corrcoef(rx, ry)[0, 1]
            if np.isfinite(ic):
                ics.append(ic)
        return float(np.mean(ics)) if ics else np.nan

    raw_ranks = {}
    for k in keys:
        r_raw = cs_rank_mat(f[k], trad)
        r_szn = cs_size_neutral_rank(f[k], log_mv, trad)
        r_ind = cs_rank_mat(f[k], trad, industries=d["industries"])
        raw_ranks[k] = r_raw
        print(
            f"{k:<14} | {_mean_ic(r_raw, trn_idxs):+8.4f} {_mean_ic(r_raw, val_idxs):+8.4f} | "
            f"{_mean_ic(r_szn, trn_idxs):+8.4f} {_mean_ic(r_szn, val_idxs):+8.4f} | "
            f"{_mean_ic(r_ind, trn_idxs):+8.4f} {_mean_ic(r_ind, val_idxs):+8.4f}"
        )

    # Average pairwise rank correlation on TRN dates
    print("\n=== PAIRWISE RANK CORRELATION (TRAIN 2016-2021, MV>=50亿) ===")
    corr_sum = np.zeros((len(keys), len(keys)), dtype=np.float64)
    n_ok = 0
    for t in trn_idxs:
        cols = [raw_ranks[k][t] for k in keys]
        mat = np.vstack(cols)
        m = trad[t] & np.all(np.isfinite(mat), axis=0)
        if m.sum() < 100:
            continue
        corr_sum += np.corrcoef(mat[:, m])
        n_ok += 1
    corr_avg = corr_sum / max(1, n_ok)
    hdr = " " * 14 + "".join(f"{k[:9]:>10}" for k in keys)
    print(hdr)
    for i, k in enumerate(keys):
        row_s = f"{k:<14}" + "".join(f"{corr_avg[i, j]:+10.2f}" for j in range(len(keys)))
        print(row_s)


def run_daily_mtm_backtest(
    d: dict,
    f: dict,
    score_mat: np.ndarray,
    eligible_mat: np.ndarray,
    *,
    start_date: str = "2016-01-04",
    end_date: str = "2023-12-31",
    n_hold: int = 30,
    buf_rank: int = 100,
    rebal_days: int = 40,
    max_per_ind: int = 4,
    inv_vol_weight: bool = False,
    base_slip_bps: float = 15.0,
    small_slip_bps: float = 20.0,
    comm_bps: float = 2.5,
    enable_div_tax: bool = True,
) -> dict:
    """
    100% Strict Daily Mark-to-Market Cash+Shares Portfolio Simulator.
      - Signal at close of day t_sig; executes at close of t_exec = t_sig + 1!
      - Cannot buy if t_exec is suspended or limit-up (>= +9.5%).
      - Cannot sell if t_exec is suspended or limit-down (<= -9.5%) -> stays held and retries daily!
      - Forced liquidation if stock delists while held: exits at last_valid_close * 0.90.
      - Daily NAV marked using last known close (with delist haircut immediately upon last_valid_idx).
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
    vol60 = (-f["low_vol60"]).astype(np.float64)
    is_st = d["is_st"]
    pe_ttm = d["pe_ttm"].astype(np.float64)
    industries = d["industries"]
    last_v = d["last_valid_idx"]
    is_delist = d["list_status"] == "D"

    if enable_div_tax and ("div_tax_ratio" not in d):
        load_dividend_pit_events(d)
    div_ledger = FifoDividendTaxLedger(d.get("div_tax_ratio"), enabled=enable_div_tax)

    i_start = int(np.searchsorted(dates, start_date, side="left"))
    i_end = int(np.searchsorted(dates, end_date, side="right")) - 1
    i_start = max(130, i_start)
    i_end = min(T - 1, i_end)

    cash = 1.0
    shares: dict[int, float] = {}          # stock_idx -> share count (on adjusted close basis)
    last_px: dict[int, float] = {}         # last known adjusted close for MTM when suspended
    pending_sells: set[int] = set()        # stocks queued to sell (e.g., hit limit-down / suspended)
    pending_buys: list[int] = []           # ranked buy queue from latest rebalance signal

    nav = np.full(i_end - i_start + 1, np.nan, dtype=np.float64)
    total_traded = 0.0
    total_trade_cost = 0.0
    total_cost = 0.0
    delist_hits = 0
    rebal_counter = 0

    def _slip_rate(t_idx: int, ci: int) -> float:
        m_v = mv[t_idx, ci]
        a_v = amt20[t_idx, ci]
        is_small = (not np.isfinite(m_v)) or (m_v < 50.0) or (not np.isfinite(a_v)) or (a_v < 1e8)
        bps = small_slip_bps if is_small else base_slip_bps
        return bps / 10000.0

    def _stamp_rate(date_str: str) -> float:
        return 0.0010 if date_str < "2023-08-28" else 0.0005

    def _can_trade_sell(t_idx: int, ci: int) -> bool:
        p = close[t_idx, ci]
        if not (np.isfinite(p) and p > 0 and np.isfinite(vol[t_idx, ci]) and vol[t_idx, ci] > 0):
            return False
        r = ret1[t_idx, ci]
        if np.isfinite(r) and r <= -0.095:
            return False
        return True

    def _can_trade_buy(t_idx: int, ci: int) -> bool:
        p = close[t_idx, ci]
        if not (np.isfinite(p) and p > 0 and np.isfinite(vol[t_idx, ci]) and vol[t_idx, ci] > 0):
            return False
        r = ret1[t_idx, ci]
        if np.isfinite(r) and r >= 0.095:
            return False
        return True

    rebal_schedule = set(range(i_start, i_end, rebal_days))
    # Signal generated on day t_sig triggers execution on t_sig + 1 (except day i_start uses i_start-1 signal!)
    exec_days = set(range(i_start, i_end + 1, rebal_days))

    for t in range(i_start, i_end + 1):
        d_str = dates[t]
        stamp = _stamp_rate(d_str)
        comm = comm_bps / 10000.0

        # 0. Accrue ex-dividend taxable base using record-date close (`last_px` from t-1) BEFORE updating prices!
        div_ledger.accrue_day(t, d_str, last_px)

        # 1. Update last known prices & check delisting hits BEFORE trading
        for ci in list(shares.keys()):
            if np.isfinite(close[t, ci]) and close[t, ci] > 0:
                last_px[ci] = float(close[t, ci])
            # Delisting check: if stock is delisted and today >= last_valid_idx
            if is_delist[ci] and t >= last_v[ci]:
                liq_p = float(close[last_v[ci], ci]) * 0.90
                gross_val = shares[ci] * liq_p
                cost = gross_val * (comm + stamp + small_slip_bps / 10000.0)
                div_tax = div_ledger.sell_fifo(ci, shares[ci], d_str, full_close=True)
                cash += gross_val - cost - div_tax
                total_traded += gross_val
                total_trade_cost += cost
                total_cost += cost + div_tax
                del shares[ci]
                last_px.pop(ci, None)
                pending_sells.discard(ci)
                delist_hits += 1

        # 2. Check if today is a scheduled rebalance execution day (signal strictly from t-1!)
        if t in exec_days:
            t_sig = t - 1
            sc = score_mat[t_sig]
            elig = eligible_mat[t_sig] & np.isfinite(sc)
            elig_idx = np.flatnonzero(elig)
            if len(elig_idx) >= n_hold:
                order = np.argsort(-sc[elig_idx], kind="mergesort")
                ranked = elig_idx[order]
                # Map code -> rank (1-based)
                rank_of = {int(ci): r + 1 for r, ci in enumerate(ranked)}

                # Decide which current holdings to KEEP vs SELL (Rank-Buffer Hysteresis!)
                kept: list[int] = []
                ind_counts: dict[str, int] = {}
                for ci in list(shares.keys()):
                    rk = rank_of.get(ci, 999999)
                    # Hard safety exit even inside buffer: ST or severely loss-making or < 2元
                    hard_bad = (
                        bool(is_st[t_sig, ci])
                        or (np.isfinite(raw_close[t_sig, ci]) and raw_close[t_sig, ci] < 2.0)
                        or (np.isfinite(pe_ttm[t_sig, ci]) and pe_ttm[t_sig, ci] < 0)
                    )
                    if (not hard_bad) and (rk <= buf_rank):
                        kept.append(ci)
                        ind_s = str(industries[ci])
                        ind_counts[ind_s] = ind_counts.get(ind_s, 0) + 1
                    else:
                        pending_sells.add(ci)

                # Fill remaining slots up to n_hold from top-ranked eligible stocks respecting industry cap
                need = max(0, n_hold - len(kept))
                kept_set = set(kept)
                buy_list: list[int] = []
                for ci in ranked:
                    ci_int = int(ci)
                    if ci_int in kept_set or ci_int in shares:
                        continue
                    ind_s = str(industries[ci_int])
                    if ind_counts.get(ind_s, 0) >= max_per_ind:
                        continue
                    buy_list.append(ci_int)
                    ind_counts[ind_s] = ind_counts.get(ind_s, 0) + 1
                    if len(buy_list) >= need + 8:  # keep 8 backups in case top pick hits limit-up!
                        break
                pending_buys = buy_list
                rebal_counter += 1

        # 3. Execute pending sells today (if not suspended/limit-down)
        for ci in list(pending_sells):
            if ci not in shares:
                pending_sells.discard(ci)
                continue
            if _can_trade_sell(t, ci):
                px = float(close[t, ci])
                gross_val = shares[ci] * px
                sr = _slip_rate(t, ci)
                cost = gross_val * (sr + comm + stamp)
                div_tax = div_ledger.sell_fifo(ci, shares[ci], d_str, full_close=True)
                cash += gross_val - cost - div_tax
                total_traded += gross_val
                total_trade_cost += cost
                total_cost += cost + div_tax
                del shares[ci]
                last_px.pop(ci, None)
                pending_sells.discard(ci)

        # 4. Execute pending buys (only on rebalance day + next 2 days if liquidity/limit-up blocked)
        if pending_buys and len(shares) < n_hold and cash > 1e-4:
            # Compute current total equity for target position sizing
            cur_eq = cash + sum(shares[ci] * last_px.get(ci, 0.0) for ci in shares)
            slots_open = n_hold - len(shares)
            # Filter tradable buys today
            tradable_now = [ci for ci in pending_buys if (ci not in shares) and _can_trade_buy(t, ci)]
            chosen = tradable_now[:slots_open]
            if chosen:
                if inv_vol_weight:
                    raw_w = np.array([1.0 / max(0.01, float(vol60[t - 1, ci]) if np.isfinite(vol60[t - 1, ci]) else 0.025) for ci in chosen])
                    raw_w = raw_w / raw_w.sum()
                    alloc_total = min(cash * 0.999, cur_eq * (len(chosen) / n_hold))
                    allocs = alloc_total * raw_w
                else:
                    # Target equal weight ~ cur_eq / n_hold capped by available cash
                    per_slot = min(cash * 0.999 / len(chosen), cur_eq / n_hold * 1.05)
                    allocs = np.full(len(chosen), per_slot, dtype=np.float64)

                for ci, alloc in zip(chosen, allocs):
                    if alloc <= 1e-5 or cash <= 1e-5:
                        continue
                    spend = min(alloc, cash)
                    px = float(close[t, ci])
                    sr = _slip_rate(t, ci)
                    # Total cash spent = gross_buy * (1 + sr + comm)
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

            # Clear remaining buy queue after filling slots
            if len(shares) >= n_hold:
                pending_buys = []

        # 5. Rebalance drift trimming only if a single stock grows > 2.2x target weight on rebalance day
        if t in exec_days and len(shares) >= n_hold // 2:
            cur_eq = cash + sum(shares[ci] * last_px.get(ci, 0.0) for ci in shares)
            max_w = (2.2 / n_hold) * cur_eq
            for ci in list(shares.keys()):
                val_i = shares[ci] * last_px.get(ci, 0.0)
                if val_i > max_w and _can_trade_sell(t, ci):
                    trim_gross = val_i - (cur_eq / n_hold)
                    px = float(close[t, ci])
                    sr = _slip_rate(t, ci)
                    cost = trim_gross * (sr + comm + stamp)
                    trim_sh = trim_gross / px
                    div_tax = div_ledger.sell_fifo(ci, trim_sh, d_str, full_close=False)
                    shares[ci] -= trim_sh
                    cash += trim_gross - cost - div_tax
                    total_traded += trim_gross
                    total_trade_cost += cost
                    total_cost += cost + div_tax

        # 6. Mark-to-Market daily NAV
        eq_val = cash + sum(shares[ci] * last_px.get(ci, 0.0) for ci in shares)
        nav[t - i_start] = eq_val

    # Compute exact institutional daily MTM metrics
    nav = nav / nav[0]
    daily_r = np.diff(nav) / nav[:-1]
    n_days = len(daily_r)
    years = n_days / 242.0
    cagr = float(nav[-1] ** (1.0 / max(years, 1e-6)) - 1.0)
    ann_vol = float(np.std(daily_r, ddof=1) * np.sqrt(242.0))
    rf = 0.02
    sharpe = float((np.mean(daily_r) * 242.0 - rf) / (ann_vol + 1e-12))
    peak = np.maximum.accumulate(nav)
    dd = nav / peak - 1.0
    max_dd = float(np.min(dd))
    calmar = float(cagr / (abs(max_dd) + 1e-9))
    mean_nav = float(np.mean(nav))
    ann_turn = float((total_traded / max(years, 1e-6)) / mean_nav)
    ann_trade_cost = float((total_trade_cost / max(years, 1e-6)) / mean_nav)
    ann_div_tax = float((div_ledger.total_div_tax / max(years, 1e-6)) / mean_nav)
    ann_cost = float((total_cost / max(years, 1e-6)) / mean_nav)
    base_tot = div_ledger.base_20_total + div_ledger.base_10_total + div_ledger.base_0_total

    # Benchmark alignment & Information Ratio / Newey-West t-stat vs 512890 (hldb) and HS300
    hldb_seg = d["benchmarks"]["hldb"][i_start:i_end + 1]
    hldb_seg = hldb_seg / hldb_seg[0]
    hldb_r = np.diff(hldb_seg) / hldb_seg[:-1]
    hldb_cagr = float(hldb_seg[-1] ** (1.0 / max(years, 1e-6)) - 1.0)

    ex_hldb = daily_r - hldb_r
    ir_hldb = float((np.mean(ex_hldb) * 242.0) / (np.std(ex_hldb, ddof=1) * np.sqrt(242.0) + 1e-12))
    # Newey-West t-stat (lag=5) on daily excess return vs 512890
    lag = 5
    xc = ex_hldb - np.mean(ex_hldb)
    g0 = float(np.dot(xc, xc) / n_days)
    nw_var = g0
    for l in range(1, lag + 1):
        w_l = 1.0 - l / (lag + 1.0)
        gl = float(np.dot(xc[l:], xc[:-l]) / n_days)
        nw_var += 2.0 * w_l * gl
    nw_t_hldb = float(np.mean(ex_hldb) / (np.sqrt(max(nw_var, 1e-18) / n_days)))

    return {
        "dates": dates[i_start:i_end + 1],
        "nav": nav,
        "hldb_nav": hldb_seg,
        "cagr": cagr * 100.0,
        "hldb_cagr": hldb_cagr * 100.0,
        "excess_cagr": (cagr - hldb_cagr) * 100.0,
        "vol": ann_vol * 100.0,
        "sharpe": sharpe,
        "max_dd": max_dd * 100.0,
        "calmar": calmar,
        "ann_turn": ann_turn,
        "ann_trade_cost": ann_trade_cost * 100.0,
        "ann_div_tax": ann_div_tax * 100.0,
        "ann_cost": ann_cost * 100.0,
        "div_tax_breakdown": {
            "base_20_pct": round(div_ledger.base_20_total / base_tot * 100.0, 1) if base_tot > 0 else 0.0,
            "base_10_pct": round(div_ledger.base_10_total / base_tot * 100.0, 1) if base_tot > 0 else 0.0,
            "base_0_pct": round(div_ledger.base_0_total / base_tot * 100.0, 1) if base_tot > 0 else 0.0,
            "tax_20_share_pct": round(div_ledger.tax_20_total / div_ledger.total_div_tax * 100.0, 1) if div_ledger.total_div_tax > 0 else 0.0,
            "tax_10_share_pct": round(div_ledger.tax_10_total / div_ledger.total_div_tax * 100.0, 1) if div_ledger.total_div_tax > 0 else 0.0,
            "events_accrued": div_ledger.events_accrued,
        },
        "ir_hldb": ir_hldb,
        "nw_t_hldb": nw_t_hldb,
        "delist_hits": delist_hits,
    }


def build_composite_scores(d: dict, f: dict, min_mv: float = 30.0) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """
    Build clean, economically grounded 4-pillar composites (ZERO ML / ZERO overfitting).
    Hard Quality-Safety Eligible Universe:
      - Base strict PIT tradable (not ST, days>=120, raw_close>=2, amt20>=3000万, MV>=min_mv)
      - Profitable & Cash-Backed: pe_ttm > 0, deduct_eps_ttm > 0, ocf_ps_ttm > 0, roe_ttm >= 5.0
    """
    elig = (
        f["base_tradable"]
        & (d["total_mv"] >= min_mv)
        & np.isfinite(d["pe_ttm"]) & (d["pe_ttm"] > 0) & (d["pe_ttm"] <= 80.0)
        & np.isfinite(d["deduct_eps_ttm"]) & (d["deduct_eps_ttm"] > 0)
        & np.isfinite(d["ocf_ps_ttm"]) & (d["ocf_ps_ttm"] > 0)
        & np.isfinite(d["roe_ttm"]) & (d["roe_ttm"] >= 5.0)
    )
    print(f"[Composite] Eligible quality-safe universe (MV>={min_mv:.0f}亿): avg {elig[130:].sum(axis=1).mean():.0f} stocks/day")

    # Compute percentile ranks strictly inside eligible universe
    r_dv = cs_rank_mat(f["dv_ttm"], elig)
    r_ocfy = cs_rank_mat(f["ocf_yield"], elig)
    r_dep = cs_rank_mat(f["deduct_ep"], elig)
    r_ep = cs_rank_mat(f["ep_ttm"], elig)
    r_bp = cs_rank_mat(f["bp"], elig)
    r_qcf = cs_rank_mat(f["ocf_to_eps"], elig)
    r_roedt = cs_rank_mat(f["roe_dt"], elig)
    r_lt20 = cs_rank_mat(f["low_turn20"], elig)
    r_lt60 = cs_rank_mat(f["low_turn60"], elig)
    r_ldv60 = cs_rank_mat(f["low_downvol60"], elig)
    r_lv120 = cs_rank_mat(f["low_vol120"], elig)

    # Industry-neutralized versions for testing cross-industry alpha
    r_dv_i = cs_rank_mat(f["dv_ttm"], elig, industries=d["industries"])
    r_ocfy_i = cs_rank_mat(f["ocf_yield"], elig, industries=d["industries"])
    r_dep_i = cs_rank_mat(f["deduct_ep"], elig, industries=d["industries"])
    r_qcf_i = cs_rank_mat(f["ocf_to_eps"], elig, industries=d["industries"])
    r_lt60_i = cs_rank_mat(f["low_turn60"], elig, industries=d["industries"])
    r_ldv60_i = cs_rank_mat(f["low_downvol60"], elig, industries=d["industries"])

    def _blend(*pairs):
        num = np.zeros_like(r_dv, dtype=np.float32)
        den = np.zeros_like(r_dv, dtype=np.float32)
        for arr, w in pairs:
            ok = np.isfinite(arr)
            num += np.where(ok, arr * w, 0.0)
            den += np.where(ok, w, 0.0)
        return np.where(den > 0.5, num / np.maximum(den, 1e-6), np.nan)

    # 5 Clean, Economically Distinct Candidate Architectures (Simple Fixed Weights!)
    composites = {
        # A: Pure Dividend + LowVol (DIY enhanced 512890 control)
        "A_DivLowVol": _blend(
            (r_dv, 0.45), (r_ldv60, 0.30), (r_lv120, 0.25)
        ),
        # B: 4-Pillar Equal-Pillar Institutional Core (25% CashDiv, 25% EarningsVal, 25% CashQuality, 25% LowRiskPMO)
        "B_4Pillar_Equal": _blend(
            (r_dv, 0.15), (r_ocfy, 0.10),          # 25% Cash & Dividend Yield
            (r_dep, 0.15), (r_bp, 0.10),           # 25% Core Earnings & Book Value
            (r_qcf, 0.15), (r_roedt, 0.10),        # 25% Cash-Flow Backing & Quality
            (r_lt60, 0.15), (r_ldv60, 0.10),       # 25% Low Turnover & Low Downside Vol
        ),
        # C: Dividend + CashYield + LowTurnover-PMO (Strongest ICIR Pillars from Train+Val Audit)
        "C_CashDiv_PMO": _blend(
            (r_dv, 0.22), (r_ocfy, 0.18),          # 40% Real Cash & Dividend Yield
            (r_dep, 0.12), (r_qcf, 0.13),          # 25% Deducted EP + Cash Coverage
            (r_lt60, 0.20), (r_ldv60, 0.15),       # 35% Low Turnover + Low Downside Vol
        ),
        # D: Industry-Neutral 4-Pillar (Forces cross-industry selection — NOT a bank/coal clone!)
        "D_IndNeutral_4P": _blend(
            (r_dv_i, 0.20), (r_ocfy_i, 0.18),
            (r_dep_i, 0.15), (r_qcf_i, 0.12),
            (r_lt60_i, 0.20), (r_ldv60_i, 0.15),
        ),
        # E: Hybrid 50% Global + 50% Industry-Neutral (Best of both worlds: avoids extreme overvalued sectors & picks sector leaders)
        "E_Hybrid_GlobalInd": _blend(
            (r_dv, 0.12), (r_dv_i, 0.10),
            (r_ocfy, 0.10), (r_ocfy_i, 0.08),
            (r_dep, 0.08), (r_dep_i, 0.07),
            (r_qcf, 0.08), (r_qcf_i, 0.05),
            (r_lt60, 0.10), (r_lt60_i, 0.08),
            (r_ldv60, 0.08), (r_ldv60_i, 0.06),
        ),
    }
    return composites, elig


if __name__ == "__main__":
    d = build_or_load_matrix(force_rebuild=False)
    f = compute_factors(d)
    audit_factor_orthogonality(d, f)

    # Evaluate STRICTLY on TRAIN (2016-2021) and VAL (2022-2023) — OOS 2024-2026 REMAINS LOCKED!
    for min_mv in (30.0, 50.0):
        print(f"\n==================== DAILY MTM ARCHITECTURE ABLATION (MV >= {min_mv:.0f}亿, TRN & VAL ONLY) ====================")
        composites, elig = build_composite_scores(d, f, min_mv=min_mv)
        print(f"{'Model':<20} | {'TRN_CAGR':>8} {'TRN_Ex':>7} {'TRN_Shp':>7} {'TRN_DD':>7} {'TRN_IR':>6} | {'VAL_CAGR':>8} {'VAL_Ex':>7} {'VAL_Shp':>7} {'VAL_DD':>7} {'VAL_IR':>6} | {'Turn':>5} {'Del':>3}")
        print("-" * 124)
        for name, sc in composites.items():
            r_trn = run_daily_mtm_backtest(
                d, f, sc, elig,
                start_date="2016-01-04", end_date="2021-12-31",
                n_hold=30, buf_rank=120, rebal_days=40, max_per_ind=4,
            )
            r_val = run_daily_mtm_backtest(
                d, f, sc, elig,
                start_date="2022-01-04", end_date="2023-12-29",
                n_hold=30, buf_rank=120, rebal_days=40, max_per_ind=4,
            )
            print(
                f"{name:<20} | {r_trn['cagr']:+7.2f}% {r_trn['excess_cagr']:+6.2f}% {r_trn['sharpe']:+7.2f} {r_trn['max_dd']:+6.1f}% {r_trn['ir_hldb']:+6.2f} | "
                f"{r_val['cagr']:+7.2f}% {r_val['excess_cagr']:+6.2f}% {r_val['sharpe']:+7.2f} {r_val['max_dd']:+6.1f}% {r_val['ir_hldb']:+6.2f} | "
                f"{r_trn['ann_turn']:4.2f}x {r_trn['delist_hits']+r_val['delist_hits']:3d}"
            )
        print(f"  [Benchmark 512890 红利低波] TRN(2016-2021): {r_trn['hldb_cagr']:+.2f}%/yr | VAL(2022-2023): {r_val['hldb_cagr']:+.2f}%/yr")
