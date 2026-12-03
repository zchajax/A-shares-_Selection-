"""
P1-1 Institutional Multi-Factor Research Lab (Strict Zero-Survivorship, Daily MTM)
==================================================================================
Strict Discipline:
  - Universe: ALL A-share stocks from Tushare Pro 5000-pt stock.db (incl. 343 delisted!)
  - Strict PIT Filters at signal date ONLY:
      * Not ST / *ST / 退市整理 (from 2,996 exact st_history intervals)
      * days_listed >= 120 trading days
      * raw_close >= 2.00 RMB
      * Not suspended (volume > 0)
      * Liquid investable floor (tested across MV >= 20e8 / 50e8 / 100e8)
  - Strict Temporal Splits:
      * TRAIN : 2016-01-01 ~ 2021-12-31  (Factor discovery)
      * VAL   : 2022-01-01 ~ 2023-12-31  (Factor combination & buffer selection)
      * OOS   : 2024-01-01 ~ 2026-12-02  (LOCKED! Only touched in final unboxing)
  - Execution & Cost Model (Daily MTM):
      * Signal computed strictly from T close & T-known PIT financials (notice_date <= T)
      * Execution at T+1 close (or T close with cannot-buy limit-up >= +9.5% & cannot-sell limit-down <= -9.5%)
      * Conservative slippage: 15 bps one-way (20 bps if MV < 50亿 or amt20 < 1亿) + 2.5 bps comm + stamp tax (0.1% pre-2023-08-28, 0.05% post)
      * Delisting hit while held: forced liquidation at last valid close * 0.90 (-10% haircut)
"""
from __future__ import annotations

import os
import sys
import time
import sqlite3
import pickle
import numpy as np
import pandas as pd

DB_PATH = r"G:\stock\data_cache\stock.db"
CACHE_PATH = r"G:\stock\data_cache\p1_factor_panel_cache.pkl"

_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)
from app.trade.paper_broker import calc_cn_dividend_tax_rate


def load_dividend_pit_events(d: dict, db_path: str = DB_PATH) -> dict[tuple[int, int], float]:
    """
    Load official Tushare PIT ex-dividend events from `dividend_pit` and map each
    (ex_date, code) -> (t_idx, ci): taxable_ratio = (cash_div_tax + stk_bo_rate * 1.0) / raw_close[t_prev, ci].
    Capital reserve transfers (`stk_co_rate`) are tax-exempt (0%) under Chinese tax law.
    Attached dynamically so the 1.4GB panel pickle never needs to be rewritten.
    """
    events: dict[tuple[int, int], float] = {}
    if not os.path.exists(db_path):
        d["div_tax_ratio"] = events
        return events
    conn = sqlite3.connect(db_path)
    try:
        has_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='dividend_pit'"
        ).fetchone()
        if not has_tbl:
            d["div_tax_ratio"] = events
            return events
        rows = conn.execute(
            """
            SELECT code, ex_date, COALESCE(cash_div_tax, 0.0), COALESCE(stk_bo_rate, 0.0)
            FROM dividend_pit
            WHERE COALESCE(cash_div_tax, 0.0) > 0 OR COALESCE(stk_bo_rate, 0.0) > 0
            """
        ).fetchall()
    finally:
        conn.close()

    if not rows:
        d["div_tax_ratio"] = events
        return events

    dates = d["dates"]
    dates_arr = np.array(dates, dtype=object)
    code_to_idx = {c: i for i, c in enumerate(d["codes"])}
    raw_close = d["raw_close"]
    T = len(dates)

    for code, ex_date, cash_div, stk_bo in rows:
        ci = code_to_idx.get(str(code).zfill(6))
        if ci is None:
            continue
        ex_s = str(ex_date or "")[:10]
        if len(ex_s) != 10:
            continue
        taxable_ps = max(0.0, float(cash_div or 0.0)) + max(0.0, float(stk_bo or 0.0)) * 1.0
        if taxable_ps <= 0.0:
            continue
        t_idx = int(np.searchsorted(dates_arr, ex_s, side="left"))
        if t_idx <= 0 or t_idx >= T:
            continue
        # Record-date unadjusted close: look back up to 30 trading days if briefly suspended on t_idx - 1
        prev_rc = np.nan
        for k in range(t_idx - 1, max(-1, t_idx - 31), -1):
            v = float(raw_close[k, ci])
            if np.isfinite(v) and v > 0.0:
                prev_rc = v
                break
        if not (np.isfinite(prev_rc) and prev_rc > 0.0):
            continue
        ratio = min(0.80, taxable_ps / prev_rc)
        if ratio > 0.0:
            key = (t_idx, ci)
            events[key] = min(0.80, events.get(key, 0.0) + ratio)

    d["div_tax_ratio"] = events
    return events


class FifoDividendTaxLedger:
    """
    Exact FIFO China A-share differential dividend withholding tax tracker for Daily MTM backtests.
      - Holding period: buy_date -> sell_date (statutory calendar-month/year rule via calc_cn_dividend_tax_rate):
          <= 1 month -> 20%, > 1 month & <= 1 year -> 10%, > 1 year -> 0%.
      - Taxable base: cash_div_tax + stk_bo_rate * 1.0 RMB/share (capital reserve transfer stk_co_rate exempt).
      - In adjusted-price MTM backtests, `lot_shares * prev_adj_close` equals exact RMB market value
        held at record-date close (`t - 1`), so multiplying by `taxable_ratio = taxable_ps / prev_raw_close`
        yields exact RMB taxable dividend base with zero split distortion.
    """

    def __init__(self, div_tax_ratio: dict[tuple[int, int], float] | None = None, enabled: bool = True):
        self.div_tax_ratio = div_tax_ratio or {}
        self.enabled = bool(enabled)
        # ci -> list of [buy_date_str, lot_shares, accrued_taxable_base_nav]
        self.lots: dict[int, list[list]] = {}
        self.total_div_tax = 0.0
        self.tax_20_total = 0.0
        self.tax_10_total = 0.0
        self.base_20_total = 0.0
        self.base_10_total = 0.0
        self.base_0_total = 0.0
        self.events_accrued = 0

    def add_lot(self, ci: int, buy_date: str, lot_shares: float) -> None:
        if (not self.enabled) or lot_shares <= 1e-12:
            return
        self.lots.setdefault(ci, []).append([str(buy_date)[:10], float(lot_shares), 0.0])

    def accrue_day(self, t_idx: int, ex_date: str, held_last_px: dict[int, float]) -> None:
        """MUST be called on day `t_idx` BEFORE `last_px[ci]` is updated to `close[t_idx, ci]`!"""
        if (not self.enabled) or (not self.div_tax_ratio) or (not self.lots):
            return
        ex_s = str(ex_date)[:10]
        for ci, lot_list in self.lots.items():
            ratio = self.div_tax_ratio.get((t_idx, ci))
            if not ratio:
                continue
            prev_px = float(held_last_px.get(ci, 0.0))
            if prev_px <= 0.0:
                continue
            hit_any = False
            for lot in lot_list:
                if lot[0] < ex_s and lot[1] > 1e-12:
                    lot[2] += lot[1] * prev_px * ratio
                    hit_any = True
            if hit_any:
                self.events_accrued += 1

    def sell_fifo(self, ci: int, sell_shares: float, sell_date: str, full_close: bool = False) -> float:
        if not self.enabled:
            self.lots.pop(ci, None) if full_close else None
            return 0.0
        lot_list = self.lots.get(ci)
        if not lot_list:
            return 0.0
        sd_s = str(sell_date)[:10]
        tax_sum = 0.0
        if full_close:
            for buy_d, _lsh, base_rmb in lot_list:
                if base_rmb > 1e-12:
                    rate = calc_cn_dividend_tax_rate(buy_d, sd_s)
                    tax = base_rmb * rate
                    tax_sum += tax
                    if rate >= 0.19:
                        self.tax_20_total += tax
                        self.base_20_total += base_rmb
                    elif rate >= 0.09:
                        self.tax_10_total += tax
                        self.base_10_total += base_rmb
                    else:
                        self.base_0_total += base_rmb
            self.lots.pop(ci, None)
        else:
            rem = float(sell_shares)
            new_lots = []
            for lot in lot_list:
                buy_d, lsh, base_rmb = lot
                if rem <= 1e-12:
                    new_lots.append(lot)
                    continue
                if lsh <= rem + 1e-12:
                    take_base = base_rmb
                    rem -= lsh
                else:
                    frac = rem / lsh
                    take_base = base_rmb * frac
                    lot[1] = lsh - rem
                    lot[2] = max(0.0, base_rmb - take_base)
                    rem = 0.0
                    new_lots.append(lot)
                if take_base > 1e-12:
                    rate = calc_cn_dividend_tax_rate(buy_d, sd_s)
                    tax = take_base * rate
                    tax_sum += tax
                    if rate >= 0.19:
                        self.tax_20_total += tax
                        self.base_20_total += take_base
                    elif rate >= 0.09:
                        self.tax_10_total += tax
                        self.base_10_total += take_base
                    else:
                        self.base_0_total += take_base
            if new_lots:
                self.lots[ci] = new_lots
            else:
                self.lots.pop(ci, None)
        self.total_div_tax += tax_sum
        return tax_sum


def build_or_load_matrix(force_rebuild: bool = False) -> dict:
    if (not force_rebuild) and os.path.exists(CACHE_PATH):
        t0 = time.time()
        with open(CACHE_PATH, "rb") as f:
            data = pickle.load(f)
        load_dividend_pit_events(data, DB_PATH)
        print(
            f"[Cache] Loaded panel cache in {time.time()-t0:.2f}s: "
            f"T={len(data['dates'])}, N={len(data['codes'])}, div_events={len(data.get('div_tax_ratio', {})):,}"
        )
        return data

    t0 = time.time()
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA cache_size = -200000")
    conn.execute("PRAGMA temp_store = MEMORY")

    print("[Build] 1/6 Loading trading dates & benchmarks...")
    idx_df = pd.read_sql_query(
        "SELECT code, date, close FROM index_kline WHERE code IN ('sh000300','sh000905','sh000852','csiH30269') AND date >= '2015-06-01' ORDER BY date",
        conn,
    )
    etf_df = pd.read_sql_query(
        "SELECT code, date, close FROM daily_kline WHERE code IN ('510300','510500','512100','512890') AND date >= '2015-06-01' ORDER BY date",
        conn,
    )
    dates = sorted(idx_df.loc[idx_df["code"] == "sh000300", "date"].unique().tolist())
    date_to_idx = {d: i for i, d in enumerate(dates)}
    T = len(dates)

    # Build spliced total-return benchmarks (index before ETF launch, ETF total-return after)
    def _splice_bench(etf_code: str, idx_code: str) -> np.ndarray:
        idx_s = idx_df.loc[idx_df["code"] == idx_code].set_index("date")["close"].reindex(dates).ffill().bfill()
        etf_s = etf_df.loc[etf_df["code"] == etf_code].set_index("date")["close"].reindex(dates)
        ret = idx_s.pct_change().fillna(0.0).to_numpy(dtype=np.float64)
        etf_ret = etf_s.pct_change().to_numpy(dtype=np.float64)
        valid_e = np.isfinite(etf_ret) & etf_s.notna().to_numpy()
        ret = np.where(valid_e, etf_ret, ret)
        nav = np.cumprod(1.0 + ret)
        return nav

    benchmarks = {
        "hs300": _splice_bench("510300", "sh000300"),
        "zz500": _splice_bench("510500", "sh000905"),
        "zz1000": _splice_bench("512100", "sh000852"),
        "hldb": _splice_bench("512890", "csiH30269"),
    }

    print("[Build] 2/6 Loading stock_lifecycle & st_history...")
    lc = pd.read_sql_query(
        "SELECT code, name, industry, list_status, list_date, delist_date FROM stock_lifecycle",
        conn,
    )
    # Keep only A-share equities (exclude ETFs & B-shares; A-shares start with 0, 3, 6, 4, 8, 92)
    lc = lc[lc["code"].str.match(r"^(00|30|60|68)\d{4}$")].copy()
    codes = sorted(lc["code"].unique().tolist())
    code_to_idx = {c: i for i, c in enumerate(codes)}
    N = len(codes)

    lc_map = lc.set_index("code")
    industries = np.array([str(lc_map.at[c, "industry"] or "其他") for c in codes], dtype=object)
    list_status = np.array([str(lc_map.at[c, "list_status"] or "L") for c in codes], dtype=object)
    list_dates = np.array([str(lc_map.at[c, "list_date"] or "") for c in codes], dtype=object)
    delist_dates = np.array([str(lc_map.at[c, "delist_date"] or "") for c in codes], dtype=object)

    # Normalize YYYYMMDD -> YYYY-MM-DD
    def _norm_d(s: str) -> str:
        s = str(s or "").strip()
        if len(s) == 8 and s.isdigit():
            return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
        return s

    list_dates = np.array([_norm_d(x) for x in list_dates], dtype=object)
    delist_dates = np.array([_norm_d(x) for x in delist_dates], dtype=object)

    print(f"  T={T} trading days ({dates[0]} ~ {dates[-1]}), N={N} A-share stocks (delisted={(list_status=='D').sum()})")

    # Allocate float32 matrices (T, N)
    close = np.full((T, N), np.nan, dtype=np.float32)
    raw_close = np.full((T, N), np.nan, dtype=np.float32)
    open_p = np.full((T, N), np.nan, dtype=np.float32)
    amount = np.full((T, N), np.nan, dtype=np.float32)  # RMB
    volume = np.full((T, N), np.nan, dtype=np.float32)

    print("[Build] 3/6 Loading daily_kline...")
    cur = conn.cursor()
    cur.execute(
        "SELECT code, date, open, close, raw_close, volume, amount FROM daily_kline WHERE date >= '2015-06-01'"
    )
    chunk_n = 0
    while True:
        rows = cur.fetchmany(250_000)
        if not rows:
            break
        for c, d, op, cl, rcl, vol, amt in rows:
            ci = code_to_idx.get(c)
            di = date_to_idx.get(d)
            if ci is not None and di is not None:
                if op is not None:
                    open_p[di, ci] = op
                if cl is not None:
                    close[di, ci] = cl
                if rcl is not None:
                    raw_close[di, ci] = rcl
                if vol is not None:
                    volume[di, ci] = vol
                if amt is not None:
                    amount[di, ci] = amt
        chunk_n += len(rows)
    print(f"  Loaded {chunk_n:,} daily_kline rows in {time.time()-t0:.1f}s")

    print("[Build] 4/6 Loading daily_basic_pit...")
    pb = np.full((T, N), np.nan, dtype=np.float32)
    pe_ttm = np.full((T, N), np.nan, dtype=np.float32)
    dv_ttm = np.full((T, N), np.nan, dtype=np.float32)
    turnover = np.full((T, N), np.nan, dtype=np.float32)
    total_mv = np.full((T, N), np.nan, dtype=np.float32)  # 万元 -> we'll convert to 亿元 (/1e4)
    circ_mv = np.full((T, N), np.nan, dtype=np.float32)

    cur.execute(
        "SELECT code, date, pe_ttm, pb, dv_ttm, turnover_rate, total_mv, circ_mv FROM daily_basic_pit WHERE date >= '2015-06-01'"
    )
    chunk_n = 0
    while True:
        rows = cur.fetchmany(250_000)
        if not rows:
            break
        for c, d, pe_v, pb_v, dv_v, tr_v, tmv_v, cmv_v in rows:
            ci = code_to_idx.get(c)
            di = date_to_idx.get(d)
            if ci is not None and di is not None:
                if pe_v is not None:
                    pe_ttm[di, ci] = pe_v
                if pb_v is not None:
                    pb[di, ci] = pb_v
                if dv_v is not None:
                    dv_ttm[di, ci] = dv_v
                if tr_v is not None:
                    turnover[di, ci] = tr_v
                if tmv_v is not None:
                    total_mv[di, ci] = tmv_v / 1e4  # 亿元 (Tushare total_mv is in 万元)
                if cmv_v is not None:
                    circ_mv[di, ci] = cmv_v / 1e4
        chunk_n += len(rows)
    print(f"  Loaded {chunk_n:,} daily_basic_pit rows in {time.time()-t0:.1f}s")

    # Sanity check total_mv units! (e.g., 600519 Maotai in 2025 should be ~15,000~20,000 亿元)
    mt_i = code_to_idx.get("600519")
    if mt_i is not None:
        v_mt = total_mv[:, mt_i]
        v_mt = v_mt[np.isfinite(v_mt)]
        print(f"  Sanity check 600519 total_mv(亿元): median={np.median(v_mt):.1f}, last={v_mt[-1]:.1f}")
        if np.median(v_mt) > 1e6:
            # Was already in 元 rather than 万元
            total_mv /= 1e4
            circ_mv /= 1e4
            print(f"  [Unit adjusted -> 亿元] 600519 median={np.nanmedian(total_mv[:, mt_i]):.1f}")
        elif np.median(v_mt) < 10.0:
            total_mv *= 1e4
            circ_mv *= 1e4
            print(f"  [Unit adjusted -> 亿元] 600519 median={np.nanmedian(total_mv[:, mt_i]):.1f}")

    # Sanity check amount units (should be in 元; if 600519 daily amount median < 1e7, Tushare daily amount is in 千元!)
    if mt_i is not None:
        a_mt = amount[:, mt_i]
        a_mt = a_mt[np.isfinite(a_mt) & (a_mt > 0)]
        print(f"  Sanity check 600519 amount raw: median={np.median(a_mt):.1f}")
        if np.median(a_mt) < 1e8:
            # Tushare daily.amount is in 千元 -> convert to 元 (* 1000)
            amount *= 1000.0
            print(f"  [Unit adjusted 千元->元] 600519 median={np.nanmedian(amount[:, mt_i]):.0f}")

    print("[Build] 5/6 Building exact PIT ST mask & days_listed...")
    is_st = np.zeros((T, N), dtype=bool)
    st_df = pd.read_sql_query(
        "SELECT code, name, start_date, end_date, is_st FROM st_history WHERE is_st = 1",
        conn,
    )
    dates_arr = np.array(dates, dtype=object)
    for row in st_df.itertuples(index=False):
        ci = code_to_idx.get(row.code)
        if ci is None:
            continue
        sd = _norm_d(row.start_date)
        ed = _norm_d(row.end_date) if row.end_date else "2099-12-31"
        i0 = int(np.searchsorted(dates_arr, sd, side="left"))
        i1 = int(np.searchsorted(dates_arr, ed, side="right"))
        if i0 < T and i1 > 0:
            is_st[max(0, i0):min(T, i1), ci] = True

    days_listed = np.zeros((T, N), dtype=np.int16)
    for ci in range(N):
        ld = list_dates[ci]
        if ld:
            i0 = int(np.searchsorted(dates_arr, ld, side="left"))
            if i0 < T:
                # If listed before 2015-06-01, add calendar trading days offset so days_listed >= 120 immediately
                if ld < dates[0]:
                    # Estimate pre-window trading days from year diff
                    yr_diff = max(0, int(dates[0][:4]) - int(ld[:4]))
                    base_d = min(5000, max(250, yr_diff * 242))
                    days_listed[:, ci] = np.minimum(30000, base_d + np.arange(T, dtype=np.int32)).astype(np.int16)
                else:
                    days_listed[i0:, ci] = np.arange(1, T - i0 + 1, dtype=np.int16)

    print("[Build] 6/6 Forward-filling strict PIT financials (notice_date <= trade_date)...")
    roe_ttm = np.full((T, N), np.nan, dtype=np.float32)
    roe_dt = np.full((T, N), np.nan, dtype=np.float32)
    q_roe = np.full((T, N), np.nan, dtype=np.float32)
    ocf_ps_ttm = np.full((T, N), np.nan, dtype=np.float32)
    deduct_eps_ttm = np.full((T, N), np.nan, dtype=np.float32)
    eps_ttm = np.full((T, N), np.nan, dtype=np.float32)
    debt_ratio = np.full((T, N), np.nan, dtype=np.float32)
    gross_margin = np.full((T, N), np.nan, dtype=np.float32)
    rev_yoy = np.full((T, N), np.nan, dtype=np.float32)
    profit_yoy = np.full((T, N), np.nan, dtype=np.float32)
    roe_delta = np.full((T, N), np.nan, dtype=np.float32)  # YoY ROE_TTM change (this report - 4 quarters ago)

    fin_df = pd.read_sql_query(
        """
        SELECT code, report_date, notice_date, roe_ttm, roe_dt, q_roe, ocf_ps_ttm,
               deduct_eps_ttm, eps_ttm, debt_ratio, gross_margin, rev_yoy, profit_yoy
        FROM pit_financials
        WHERE notice_date IS NOT NULL AND notice_date != ''
        ORDER BY code, notice_date, report_date
        """,
        conn,
    )
    conn.close()

    # Group by code and paint forward strictly from notice_date
    for code, grp in fin_df.groupby("code", sort=False):
        ci = code_to_idx.get(code)
        if ci is None:
            continue
        nd_arr = grp["notice_date"].to_numpy()
        rd_arr = grp["report_date"].to_numpy()
        r_ttm = grp["roe_ttm"].to_numpy(dtype=np.float64)
        r_dt = grp["roe_dt"].to_numpy(dtype=np.float64)
        qr = grp["q_roe"].to_numpy(dtype=np.float64)
        ocf = grp["ocf_ps_ttm"].to_numpy(dtype=np.float64)
        deps = grp["deduct_eps_ttm"].to_numpy(dtype=np.float64)
        et = grp["eps_ttm"].to_numpy(dtype=np.float64)
        dr = grp["debt_ratio"].to_numpy(dtype=np.float64)
        gm = grp["gross_margin"].to_numpy(dtype=np.float64)
        ry = grp["rev_yoy"].to_numpy(dtype=np.float64)
        py = grp["profit_yoy"].to_numpy(dtype=np.float64)

        # Build lookup by report_date for exact YoY ROE_TTM delta (no lookahead: only uses earlier report_dates)
        rd_to_roe = {}
        r_del = np.full(len(grp), np.nan, dtype=np.float64)
        for k in range(len(grp)):
            rd = str(rd_arr[k])
            if np.isfinite(r_ttm[k]):
                rd_to_roe[rd] = r_ttm[k]
                if len(rd) >= 10:
                    prev_yr_rd = f"{int(rd[:4]) - 1}{rd[4:]}"
                    if prev_yr_rd in rd_to_roe:
                        r_del[k] = r_ttm[k] - rd_to_roe[prev_yr_rd]

        # Enforce strictly monotonic latest-known report_date at each notice_date
        idxs = np.searchsorted(dates_arr, nd_arr, side="left")
        best_rd = ""
        for k in range(len(grp)):
            rd = str(rd_arr[k])
            if rd < best_rd:
                continue  # ignore late restatement of older quarter
            best_rd = rd
            i0 = int(idxs[k])
            if i0 >= T:
                break
            # Find next valid index where a newer report arrives
            i1 = T
            for j in range(k + 1, len(grp)):
                if str(rd_arr[j]) >= best_rd and int(idxs[j]) > i0:
                    i1 = min(T, int(idxs[j]))
                    break
            if i0 < i1:
                if np.isfinite(r_ttm[k]): roe_ttm[i0:i1, ci] = r_ttm[k]
                if np.isfinite(r_dt[k]): roe_dt[i0:i1, ci] = r_dt[k]
                if np.isfinite(qr[k]): q_roe[i0:i1, ci] = qr[k]
                if np.isfinite(ocf[k]): ocf_ps_ttm[i0:i1, ci] = ocf[k]
                if np.isfinite(deps[k]): deduct_eps_ttm[i0:i1, ci] = deps[k]
                if np.isfinite(et[k]): eps_ttm[i0:i1, ci] = et[k]
                if np.isfinite(dr[k]): debt_ratio[i0:i1, ci] = dr[k]
                if np.isfinite(gm[k]): gross_margin[i0:i1, ci] = gm[k]
                if np.isfinite(ry[k]): rev_yoy[i0:i1, ci] = ry[k]
                if np.isfinite(py[k]): profit_yoy[i0:i1, ci] = py[k]
                if np.isfinite(r_del[k]): roe_delta[i0:i1, ci] = r_del[k]

    # Track last valid trading day index for every stock (to detect delisting!)
    has_px = np.isfinite(close) & (close > 0)
    last_valid_idx = np.full(N, -1, dtype=np.int32)
    for ci in range(N):
        nz = np.flatnonzero(has_px[:, ci])
        if len(nz) > 0:
            last_valid_idx[ci] = int(nz[-1])

    data = {
        "dates": dates,
        "codes": codes,
        "industries": industries,
        "list_status": list_status,
        "delist_dates": delist_dates,
        "last_valid_idx": last_valid_idx,
        "benchmarks": benchmarks,
        "close": close,
        "raw_close": raw_close,
        "open": open_p,
        "amount": amount,
        "volume": volume,
        "pb": pb,
        "pe_ttm": pe_ttm,
        "dv_ttm": dv_ttm,
        "turnover": turnover,
        "total_mv": total_mv,
        "circ_mv": circ_mv,
        "is_st": is_st,
        "days_listed": days_listed,
        "roe_ttm": roe_ttm,
        "roe_dt": roe_dt,
        "q_roe": q_roe,
        "ocf_ps_ttm": ocf_ps_ttm,
        "deduct_eps_ttm": deduct_eps_ttm,
        "eps_ttm": eps_ttm,
        "debt_ratio": debt_ratio,
        "gross_margin": gross_margin,
        "rev_yoy": rev_yoy,
        "profit_yoy": profit_yoy,
        "roe_delta": roe_delta,
    }
    print(f"[Build] Saving cache to {CACHE_PATH} (total {time.time()-t0:.1f}s)...")
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    load_dividend_pit_events(data, DB_PATH)
    return data


def rolling_mean(arr: np.ndarray, w: int) -> np.ndarray:
    """Fast NaN-aware rolling mean along axis 0 using pandas."""
    return pd.DataFrame(arr).rolling(w, min_periods=max(5, w // 2)).mean().to_numpy(dtype=np.float32)


def rolling_std(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=max(5, w // 2)).std().to_numpy(dtype=np.float32)


def cs_rank_pct(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Cross-sectional percentile rank in [0, 1] strictly within valid mask per row."""
    out = np.full_like(arr, np.nan, dtype=np.float32)
    T = arr.shape[0]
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


def compute_factors(d: dict) -> dict[str, np.ndarray]:
    print("[Factors] Computing clean institutional factor library...")
    t0 = time.time()
    close = d["close"].astype(np.float64)
    raw_close = d["raw_close"].astype(np.float64)
    # Forward-fill close ONLY for return/vol calculation when briefly suspended, while keeping trade_valid strict!
    close_ff = pd.DataFrame(close).ffill(limit=20).to_numpy(dtype=np.float64)
    ret1 = np.zeros_like(close_ff)
    ret1[1:] = close_ff[1:] / np.where(close_ff[:-1] > 0, close_ff[:-1], np.nan) - 1.0
    ret1 = np.clip(ret1, -0.25, 0.25)

    # Rolling liquidity, volatility, turnover, returns
    amt20 = rolling_mean(d["amount"], 20)
    vol60 = rolling_std(ret1.astype(np.float32), 60)
    vol120 = rolling_std(ret1.astype(np.float32), 120)
    turn20 = rolling_mean(d["turnover"], 20)
    turn60 = rolling_mean(d["turnover"], 60)
    turn120 = rolling_mean(d["turnover"], 120)

    # Multi-horizon returns
    def _ret_n(n: int) -> np.ndarray:
        r = np.full_like(close_ff, np.nan, dtype=np.float32)
        r[n:] = (close_ff[n:] / np.where(close_ff[:-n] > 0, close_ff[:-n], np.nan) - 1.0).astype(np.float32)
        return r

    ret20 = _ret_n(20)
    ret60 = _ret_n(60)
    ret120 = _ret_n(120)
    ret250 = _ret_n(250)
    # Medium-term momentum skipping recent 20d short-term reversal
    mom_120_20 = np.full_like(close_ff, np.nan, dtype=np.float32)
    mom_120_20[120:] = (
        close_ff[100:-20] / np.where(close_ff[:-120] > 0, close_ff[:-120], np.nan) - 1.0
    ).astype(np.float32)

    # Forward 20d / 60d / 120d returns (strictly for IC auditing, WITH delisting -10% haircut!)
    T, N = close.shape
    fwd60 = np.full((T, N), np.nan, dtype=np.float32)
    fwd120 = np.full((T, N), np.nan, dtype=np.float32)
    last_v = d["last_valid_idx"]
    is_delist = d["list_status"] == "D"
    for h, out_f in ((60, fwd60), (120, fwd120)):
        # Entry at t+1 close (realistic next-day execution!), exit at t+1+h close
        for t in range(T - h - 2):
            p0 = close[t + 1]
            p1 = close_ff[t + 1 + h]
            # If stock delisted before t+1+h, liquidate at last_valid_close * 0.90!
            del_hit = is_delist & (last_v > t + 1) & (last_v < t + 1 + h)
            if np.any(del_hit):
                p1 = p1.copy()
                idxs_d = np.flatnonzero(del_hit)
                p1[idxs_d] = close[last_v[idxs_d], idxs_d] * 0.90
            ok = np.isfinite(p0) & (p0 > 0) & np.isfinite(p1) & (p1 > 0)
            out_f[t, ok] = (p1[ok] / p0[ok] - 1.0).astype(np.float32)

    # Valuation yields (higher = cheaper / better)
    ep_ttm = np.where(np.isfinite(d["pe_ttm"]) & (d["pe_ttm"] > 0), 1.0 / d["pe_ttm"], np.where(np.isfinite(d["pe_ttm"]) & (d["pe_ttm"] < 0), -0.05, np.nan)).astype(np.float32)
    bp = np.where(np.isfinite(d["pb"]) & (d["pb"] > 0), 1.0 / d["pb"], np.nan).astype(np.float32)
    dv_ttm = np.where(np.isfinite(d["dv_ttm"]) & (d["dv_ttm"] >= 0), d["dv_ttm"], 0.0).astype(np.float32)
    # Only set dv_ttm=0 where daily_basic exists (pb finite)
    dv_ttm = np.where(np.isfinite(d["pb"]), dv_ttm, np.nan).astype(np.float32)

    # Split-invariant OCF yield: (ocf_ps_ttm / eps_ttm) * (1 / pe_ttm) = OCF_TTM / Total_MV
    # Cancels share count identically between numerator & denominator -> zero 10-for-8 split distortion!
    ocf_yield = np.where(
        np.isfinite(d["ocf_ps_ttm"]) & np.isfinite(d["eps_ttm"]) & (d["eps_ttm"] > 0.02) & np.isfinite(d["pe_ttm"]) & (d["pe_ttm"] > 0),
        (d["ocf_ps_ttm"] / np.where(np.isfinite(d["eps_ttm"]) & (d["eps_ttm"] > 0.02), d["eps_ttm"], np.nan)) * (1.0 / np.where(d["pe_ttm"] > 0, d["pe_ttm"], np.nan)),
        np.nan,
    ).astype(np.float32)
    # Split-invariant earnings yield (1 / pe_ttm) — avoids both split distortion and mislabeled dt_eps
    deduct_ep = ep_ttm.copy()
    # Cash-flow quality ratio (clamped to [-1, 3])
    ocf_to_eps = np.where(
        np.isfinite(d["ocf_ps_ttm"]) & np.isfinite(d["eps_ttm"]) & (d["eps_ttm"] > 0.02),
        np.clip(d["ocf_ps_ttm"] / np.where(np.isfinite(d["eps_ttm"]) & (d["eps_ttm"] > 0.02), d["eps_ttm"], np.nan), -1.0, 3.0),
        np.nan,
    ).astype(np.float32)

    # Price position / drawdown
    high250 = pd.DataFrame(close_ff).rolling(250, min_periods=120).max().to_numpy(dtype=np.float32)
    low250 = pd.DataFrame(close_ff).rolling(250, min_periods=120).min().to_numpy(dtype=np.float32)
    pos250 = np.where(high250 > low250, (close_ff - low250) / (high250 - low250), np.nan).astype(np.float32)

    # Skewness / Idiosyncratic downside vol: 60d downside semi-vol
    neg_ret = np.where(ret1 < 0, ret1, 0.0).astype(np.float32)
    down_vol60 = np.sqrt(rolling_mean(neg_ret * neg_ret, 60)).astype(np.float32)

    # Abnormal turnover ratio
    turn_shrink = -np.log(np.clip(turn20 / np.where(turn120 > 1e-4, turn120, np.nan), 0.1, 10.0)).astype(np.float32)

    # Tradable universe masks (strict PIT)
    base_tradable = (
        np.isfinite(close) & (close > 0)
        & np.isfinite(raw_close) & (raw_close >= 2.0)
        & np.isfinite(d["volume"]) & (d["volume"] > 0)
        & (~d["is_st"])
        & (d["days_listed"] >= 120)
        & np.isfinite(amt20) & (amt20 >= 3e7)        # >= 3000万 daily avg turnover
        & np.isfinite(d["total_mv"]) & (d["total_mv"] >= 20.0)  # >= 20亿 MV
    )

    factors = {
        "amt20": amt20,
        "ret1": ret1.astype(np.float32),
        "fwd60": fwd60,
        "fwd120": fwd120,
        "base_tradable": base_tradable,
        # Value / Yield
        "ep_ttm": ep_ttm,
        "deduct_ep": deduct_ep,
        "dv_ttm": dv_ttm,
        "bp": bp,
        "ocf_yield": ocf_yield,
        # Quality & Safety
        "roe_ttm": d["roe_ttm"],
        "roe_dt": d["roe_dt"],
        "roe_delta": d["roe_delta"],
        "gross_margin": d["gross_margin"],
        "low_debt": (-d["debt_ratio"]).astype(np.float32),
        "ocf_to_eps": ocf_to_eps,
        "rev_yoy": d["rev_yoy"],
        "profit_yoy": d["profit_yoy"],
        # Low-Risk / Low-Turnover Sentiment (PMO)
        "low_vol60": (-vol60).astype(np.float32),
        "low_vol120": (-vol120).astype(np.float32),
        "low_downvol60": (-down_vol60).astype(np.float32),
        "low_turn20": (-np.log(np.where(turn20 > 1e-4, turn20, np.nan))).astype(np.float32),
        "low_turn60": (-np.log(np.where(turn60 > 1e-4, turn60, np.nan))).astype(np.float32),
        "turn_shrink": turn_shrink,
        # Technical / Size
        "rev_20": (-ret20).astype(np.float32),
        "mom_120_20": mom_120_20,
        "low_pos250": (-pos250).astype(np.float32),
        "small_mv": (-np.log(np.where(d["total_mv"] > 1.0, d["total_mv"], np.nan))).astype(np.float32),
        "large_mv": (np.log(np.where(d["total_mv"] > 1.0, d["total_mv"], np.nan))).astype(np.float32),
    }
    print(f"[Factors] Done in {time.time()-t0:.1f}s. Mean tradable stocks/day: {base_tradable[130:].sum(axis=1).mean():.0f}")
    return factors


def audit_single_factors(d: dict, f: dict, min_mv: float = 20.0, horizon_key: str = "fwd60"):
    """
    Audit Rank-IC, ICIR, and Top-Decile vs Market Spread STRICTLY on:
      - TRAIN: 2016-01-01 ~ 2021-12-31
      - VAL  : 2022-01-01 ~ 2023-12-31
    (LOCKED OOS 2024-2026 IS NOT SHOWN HERE!)
    """
    dates = np.array(d["dates"])
    fwd = f[horizon_key]
    trad = f["base_tradable"] & (d["total_mv"] >= min_mv)

    # Sample every 20 trading days (non-overlapping monthly cross-sections)
    step = 20 if horizon_key == "fwd60" else 40
    trn_idxs = [i for i in range(130, len(dates) - 130, step) if "2016-01-01" <= dates[i] <= "2021-12-31"]
    val_idxs = [i for i in range(130, len(dates) - 130, step) if "2022-01-01" <= dates[i] <= "2023-12-31"]

    factor_names = [
        "ep_ttm", "deduct_ep", "dv_ttm", "bp", "ocf_yield",
        "roe_ttm", "roe_dt", "roe_delta", "gross_margin", "low_debt", "ocf_to_eps", "rev_yoy", "profit_yoy",
        "low_vol60", "low_vol120", "low_downvol60", "low_turn20", "low_turn60", "turn_shrink",
        "rev_20", "mom_120_20", "low_pos250", "small_mv", "large_mv",
    ]

    print(f"\n================ SINGLE-FACTOR AUDIT ({horizon_key}, MV>={min_mv:.0f}亿, step={step}d) ================")
    print(f"{'Factor':<15} | {'TRN_IC':>7} {'TRN_IR':>7} {'TRN_Q10-Mkt':>11} | {'VAL_IC':>7} {'VAL_IR':>7} {'VAL_Q10-Mkt':>11} | {'Consistent?'}")
    print("-" * 92)

    def _stats(mat, idxs):
        ics = []
        q10_ex = []
        for t in idxs:
            m = trad[t] & np.isfinite(mat[t]) & np.isfinite(fwd[t])
            if m.sum() < 100:
                continue
            x = mat[t, m]
            y = fwd[t, m]
            # Spearman Rank IC
            rx = pd.Series(x).rank().to_numpy()
            ry = pd.Series(y).rank().to_numpy()
            ic = np.corrcoef(rx, ry)[0, 1]
            if np.isfinite(ic):
                ics.append(ic)
            # Top 10% excess return vs universe mean
            cut = np.nanpercentile(x, 90)
            top_m = x >= cut
            if top_m.sum() >= 10:
                q10_ex.append(float(np.nanmean(y[top_m]) - np.nanmean(y)))
        if not ics:
            return np.nan, np.nan, np.nan
        ics_a = np.array(ics)
        mean_ic = float(np.mean(ics_a))
        ir = float(mean_ic / (np.std(ics_a, ddof=1) + 1e-9))
        ex = float(np.mean(q10_ex) * 100.0) if q10_ex else np.nan
        return mean_ic, ir, ex

    rows = []
    for name in factor_names:
        tic, tir, tex = _stats(f[name], trn_idxs)
        vic, vir, vex = _stats(f[name], val_idxs)
        ok = (tic > 0.015 and vic > 0.015 and tex > 0.5 and vex > 0.5)
        rows.append((name, tic, tir, tex, vic, vir, vex, ok))

    rows.sort(key=lambda r: (min(r[2], r[5]) if np.isfinite(r[2]) and np.isfinite(r[5]) else -9), reverse=True)
    for name, tic, tir, tex, vic, vir, vex, ok in rows:
        tag = "PASS (TRN+VAL)" if ok else ""
        print(f"{name:<15} | {tic:+7.4f} {tir:+7.2f} {tex:+10.2f}% | {vic:+7.4f} {vir:+7.2f} {vex:+10.2f}% | {tag}")


if __name__ == "__main__":
    d = build_or_load_matrix(force_rebuild=False)
    f = compute_factors(d)
    audit_single_factors(d, f, min_mv=20.0, horizon_key="fwd60")
    audit_single_factors(d, f, min_mv=50.0, horizon_key="fwd60")
    audit_single_factors(d, f, min_mv=50.0, horizon_key="fwd120")
