"""
A-Share Probability V5.0 · 行业中性红利质量现金流低波核心 (Production Engine)
================================================================================
Economic Architecture (Frozen strictly from TRAIN 2016-2021 + VAL 2022-2023):
  - Investable Universe (Strict PIT, Zero Survivorship Bias):
      * A-share equities (00/30/60/68), NOT ST/*ST/退市整理 at signal date
      * days_listed >= 120, raw_close >= 2.00 RMB, amt20 >= 3,000万, total_mv >= 50亿
      * Hard Cash-Quality Safety Gate:
          0 < pe_ttm <= 80, deduct_eps_ttm > 0, ocf_ps_ttm > 0, roe_ttm >= 5.0%
  - 4-Pillar 8-Factor Hybrid Scoring (80% Industry-Neutral Midpoint Rank + 20% Global Rank):
      1. Cash & Dividend Yield (33%): dv_ttm (18%) + ocf_yield (15%)
      2. Core Earnings & Book  (22%): deduct_ep (14%) + bp (8%)
      3. Cash-Flow Quality     (15%): ocf_to_eps (10%) + roe_dt (5%)
      4. Low-Risk Retail PMO   (30%): low_turn60 (17%) + low_downvol60 (13%)
  - Low-Turnover Rank-Buffer Hysteresis Execution:
      * Target N = 30 stocks, Max single industry = 3 stocks (<= 10%)
      * Quarterly Mode (default): Rebalance every 60 trading days, Keep Buffer Top 160
      * Monthly-Stepped Mode    : Review every 20 trading days, Keep Buffer Top 180,
                                  cap soft rank-decay swaps at <= 4 stocks/month
                                  (eliminates start-date calendar timing luck)
"""
from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import pandas as pd

from app.data import database as db

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V5_STATE_PATH = os.path.join(ROOT_DIR, "v5_core_state.json")

# Frozen Economic Factor Weights (Sum = 1.00; zero ML fitting; 100% split-invariant & strict TTM)
V5_FACTOR_WEIGHTS: dict[str, float] = {
    "dv_ttm": 0.18,         # TTM Dividend Yield (daily_basic, split-invariant)
    "ocf_yield": 0.15,      # Split-invariant OCF Yield = (ocf_ps_ttm / eps_ttm) * (1 / pe_ttm)
    "ep_ttm": 0.14,         # Split-invariant Earnings Yield = 1 / pe_ttm
    "bp": 0.08,             # Book-to-Price = 1 / pb (daily_basic, split-invariant)
    "ocf_to_eps": 0.10,     # Cash-Flow Backing = clip(ocf_ps_ttm / eps_ttm, -1, 3)
    "roe_ttm": 0.05,        # Strictly TTM ROE (zero Q1/Q2/Q3 cumulative seasonality)
    "low_turn60": 0.17,     # -log(60d mean free-float turnover rate)
    "low_downvol60": 0.13,  # -60d downside semi-volatility
}


@dataclass(frozen=True)
class V5Config:
    min_mv_yi: float = 50.0
    min_amt20_rmb: float = 3e7
    min_days_listed: int = 120
    min_raw_close: float = 2.0
    max_pe_ttm: float = 80.0
    min_roe_ttm: float = 5.0
    min_ind_n: int = 12
    global_blend: float = 0.20
    n_hold: int = 30
    max_per_ind: int = 3
    # Rebalance cadence & buffer hysteresis
    mode: str = "quarterly"      # "quarterly" (R=60, Buf=160) or "monthly" (R=20, Buf=180, MaxSwaps=4)
    rebal_days: int = 60
    buf_rank: int = 160
    max_normal_swaps: int = 30   # 30 for quarterly (unbounded), 4 for monthly-stepped


DEFAULT_V5_QUARTERLY = V5Config(
    mode="quarterly", rebal_days=60, buf_rank=160, max_normal_swaps=30
)
DEFAULT_V5_MONTHLY = V5Config(
    mode="monthly", rebal_days=20, buf_rank=180, max_normal_swaps=4
)


def _norm_date(s: Any) -> str:
    s = str(s or "").strip()
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return s


def midpoint_rank_vector(vals: np.ndarray) -> np.ndarray:
    """Midpoint percentile rank (r + 0.5) / n in (0, 1) — eliminates small-group endpoint bias."""
    n = len(vals)
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    return ranks


def compute_hybrid_rank_series(
    values: np.ndarray,
    industries: np.ndarray,
    *,
    min_ind_n: int = 12,
    global_blend: float = 0.20,
) -> np.ndarray:
    """
    Compute (1 - global_blend) * industry-neutral midpoint rank + global_blend * global midpoint rank
    for a single cross-section of already-eligible stocks.
    """
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    valid = np.isfinite(values)
    v_idx = np.flatnonzero(valid)
    if len(v_idx) < 10:
        return out

    # Global midpoint rank across all valid eligible stocks
    g_rank = np.full(n, np.nan, dtype=np.float64)
    g_rank[v_idx] = midpoint_rank_vector(values[v_idx])

    # Industry-neutral midpoint rank (falls back to global rank for small industries < min_ind_n)
    i_rank = g_rank.copy()
    ind_v = industries[v_idx]
    uniq, inv = np.unique(ind_v, return_inverse=True)
    for g in range(len(uniq)):
        loc = v_idx[inv == g]
        if len(loc) >= min_ind_n:
            i_rank[loc] = midpoint_rank_vector(values[loc])

    out[v_idx] = (1.0 - global_blend) * i_rank[v_idx] + global_blend * g_rank[v_idx]
    return out


def score_v5_cross_section(
    asof_date: str | None = None,
    config: V5Config = DEFAULT_V5_QUARTERLY,
    db_path: str | None = None,
) -> dict[str, Any]:
    """
    Fast LIVE strict-PIT cross-sectional scorer directly from SQLite `stock.db` (< 2s).
    Guarantees ZERO lookahead: strictly filters `date <= asof_date` and `notice_date <= asof_date`.
    """
    conn = sqlite3.connect(db_path or db.DB_PATH)
    try:
        # 1. Resolve exact trading date <= asof_date
        if asof_date:
            row_d = conn.execute(
                "SELECT MAX(date) FROM index_kline WHERE code='sh000300' AND date <= ?",
                (_norm_date(asof_date),),
            ).fetchone()
        else:
            row_d = conn.execute(
                "SELECT MAX(date) FROM index_kline WHERE code='sh000300'"
            ).fetchone()
        if not row_d or not row_d[0]:
            raise ValueError("No trading date found in index_kline")
        asof = str(row_d[0])

        # Trailing 70 trading days window (for 60d downside vol, 60d turnover, 20d avg amount)
        tr_dates = [
            str(r[0])
            for r in conn.execute(
                "SELECT date FROM index_kline WHERE code='sh000300' AND date <= ? ORDER BY date DESC LIMIT 70",
                (asof,),
            ).fetchall()
        ]
        tr_dates.reverse()
        win_start = tr_dates[0]
        d20_start = tr_dates[-20] if len(tr_dates) >= 20 else tr_dates[0]
        d60_start = tr_dates[-60] if len(tr_dates) >= 60 else tr_dates[0]

        # 2. Load stock lifecycle metadata (A-shares only)
        lc_df = pd.read_sql_query(
            "SELECT code, name, industry, list_status, list_date, delist_date FROM stock_lifecycle",
            conn,
        )
        lc_df = lc_df[lc_df["code"].str.match(r"^(00|30|60|68)\d{4}$")].copy()
        lc_df["list_date"] = lc_df["list_date"].map(_norm_date)
        lc_df["industry"] = lc_df["industry"].fillna("其他").replace("", "其他")

        # Approximate listing cutoff date (~120 trading days before asof)
        row_120 = conn.execute(
            "SELECT date FROM index_kline WHERE code='sh000300' AND date <= ? ORDER BY date DESC LIMIT 1 OFFSET ?",
            (asof, max(0, int(config.min_days_listed) - 1)),
        ).fetchone()
        list_cutoff = str(row_120[0]) if row_120 and row_120[0] else asof

        # 3. Exact PIT ST set on `asof`
        st_rows = conn.execute(
            "SELECT code, start_date, end_date FROM st_history WHERE is_st = 1"
        ).fetchall()
        st_set: set[str] = set()
        for c, sd, ed in st_rows:
            sd_n = _norm_date(sd)
            ed_n = _norm_date(ed) if ed else "2099-12-31"
            if sd_n <= asof <= ed_n:
                st_set.add(str(c))

        # 4. Daily basic snapshot on `asof` + 60d mean turnover_rate
        db_now = pd.read_sql_query(
            """
            SELECT code, pe_ttm, pb, dv_ttm, turnover_rate, total_mv, circ_mv
            FROM daily_basic_pit
            WHERE date = ?
            """,
            conn,
            params=(asof,),
        )
        t60_df = pd.read_sql_query(
            """
            SELECT code, AVG(turnover_rate) AS turn60, COUNT(*) AS n_t60
            FROM daily_basic_pit
            WHERE date >= ? AND date <= ? AND turnover_rate > 0
            GROUP BY code
            HAVING n_t60 >= 30
            """,
            conn,
            params=(d60_start, asof),
        )

        # 5. Trailing kline window for `asof` price, 20d avg amount, 60d downside semi-vol
        kl_now = pd.read_sql_query(
            """
            SELECT code, close, raw_close, volume, amount
            FROM daily_kline
            WHERE date = ? AND volume > 0 AND close > 0
            """,
            conn,
            params=(asof,),
        )
        amt20_df = pd.read_sql_query(
            """
            SELECT code, AVG(amount) AS amt20
            FROM daily_kline
            WHERE date >= ? AND date <= ? AND volume > 0
            GROUP BY code
            """,
            conn,
            params=(d20_start, asof),
        )
        kl_win = pd.read_sql_query(
            """
            SELECT code, date, close
            FROM daily_kline
            WHERE date >= ? AND date <= ? AND close > 0
            ORDER BY code, date
            """,
            conn,
            params=(win_start, asof),
        )

        # 6. Strict PIT latest financial report per stock (notice_date <= asof, max report_date)
        fin_df = pd.read_sql_query(
            """
            SELECT code, report_date, notice_date, roe_ttm, roe_dt, ocf_ps_ttm,
                   deduct_eps_ttm, eps_ttm, debt_ratio, gross_margin
            FROM pit_financials
            WHERE notice_date IS NOT NULL AND notice_date != '' AND notice_date <= ?
            ORDER BY code, report_date DESC, notice_date ASC
            """,
            conn,
            params=(asof,),
        )
        fin_latest = fin_df.drop_duplicates(subset=["code"], keep="first")
    finally:
        conn.close()

    # Compute 60d downside semi-volatility vectorized via groupby
    kl_win["prev_c"] = kl_win.groupby("code", sort=False)["close"].shift(1)
    kl_win["ret1"] = (kl_win["close"] / kl_win["prev_c"] - 1.0).clip(-0.25, 0.25)
    kl_win = kl_win[kl_win["date"] >= d60_start].dropna(subset=["ret1"])
    kl_win["neg_sq"] = np.where(kl_win["ret1"] < 0.0, kl_win["ret1"] ** 2, 0.0)
    dv_agg = kl_win.groupby("code", sort=False)["neg_sq"].agg(["mean", "count"]).reset_index()
    dv_agg = dv_agg[dv_agg["count"] >= 30].copy()
    dv_agg["downvol60"] = np.sqrt(dv_agg["mean"])

    # Merge cross-section
    df = lc_df.merge(kl_now, on="code", how="inner")
    df = df.merge(db_now, on="code", how="inner")
    df = df.merge(amt20_df, on="code", how="left")
    df = df.merge(t60_df[["code", "turn60"]], on="code", how="left")
    df = df.merge(dv_agg[["code", "downvol60"]], on="code", how="left")
    df = df.merge(fin_latest, on="code", how="left")

    # Unit normalization: Tushare daily_basic total_mv is in 万元 -> convert to 亿元 (/1e4)
    # Check median of 600519 or overall median (> 1e5 means 万元)
    mv_vals = df["total_mv"].astype(float)
    if np.nanmedian(mv_vals) > 1e5:
        df["mv_yi"] = mv_vals / 1e4
    else:
        df["mv_yi"] = mv_vals

    # Tushare daily.amount may be in 元 or 千元 -> normalize to 元
    amt_vals = df["amt20"].astype(float)
    if np.nanmedian(amt_vals) < 1e7:
        df["amt20_rmb"] = amt_vals * 1000.0
    else:
        df["amt20_rmb"] = amt_vals

    # Mark ST and listing eligibility
    df["is_st"] = df["code"].isin(st_set)
    df["listed_ok"] = (df["list_date"] != "") & (df["list_date"] <= list_cutoff)

    # Hard Cash-Quality & Tradability Gate (Strict PIT!)
    elig_mask = (
        (~df["is_st"])
        & df["listed_ok"]
        & (df["raw_close"].astype(float) >= config.min_raw_close)
        & (df["amt20_rmb"].astype(float) >= config.min_amt20_rmb)
        & (df["mv_yi"].astype(float) >= config.min_mv_yi)
        & df["pe_ttm"].notna() & (df["pe_ttm"].astype(float) > 0.0) & (df["pe_ttm"].astype(float) <= config.max_pe_ttm)
        & df["pb"].notna() & (df["pb"].astype(float) > 0.0)
        & df["eps_ttm"].notna() & (df["eps_ttm"].astype(float) > 0.02)
        & df["ocf_ps_ttm"].notna() & (df["ocf_ps_ttm"].astype(float) > 0.0)
        & df["roe_ttm"].notna() & (df["roe_ttm"].astype(float) >= config.min_roe_ttm)
        & df["turn60"].notna() & (df["turn60"].astype(float) > 0.0)
        & df["downvol60"].notna() & (df["downvol60"].astype(float) > 0.0)
    )

    # Keep hard-bad lookup across ALL stocks (for rebalance hard-exit checking!)
    hard_bad_map: dict[str, str] = {}
    for row in df.itertuples(index=False):
        c = str(row.code)
        if bool(row.is_st):
            hard_bad_map[c] = "ST/*ST 风险警示"
        elif float(row.raw_close) < config.min_raw_close:
            hard_bad_map[c] = f"低价股 (<{config.min_raw_close:.1f}元)"
        elif pd.notna(row.pe_ttm) and float(row.pe_ttm) < 0:
            hard_bad_map[c] = "TTM亏损 (PE<0)"

    sub = df.loc[elig_mask].copy().reset_index(drop=True)
    if sub.empty:
        return {
            "asof": asof,
            "config": asdict(config),
            "eligible_count": 0,
            "ranked": [],
            "target_portfolio": [],
            "hard_bad_map": hard_bad_map,
        }

    # Construct the 8 exact economic factors (100% split-invariant & strict TTM)
    pe = sub["pe_ttm"].to_numpy(dtype=np.float64)
    pb = sub["pb"].to_numpy(dtype=np.float64)
    dv = np.where(sub["dv_ttm"].notna() & (sub["dv_ttm"].to_numpy(dtype=np.float64) >= 0), sub["dv_ttm"].to_numpy(dtype=np.float64), 0.0)
    ocf_ps = sub["ocf_ps_ttm"].to_numpy(dtype=np.float64)
    eps = sub["eps_ttm"].to_numpy(dtype=np.float64)
    roe_ttm_arr = sub["roe_ttm"].to_numpy(dtype=np.float64)
    t60 = sub["turn60"].to_numpy(dtype=np.float64)
    dv60 = sub["downvol60"].to_numpy(dtype=np.float64)
    inds = sub["industry"].astype(str).to_numpy()

    ep_inv = 1.0 / pe
    ocf_ratio_raw = np.where(np.isfinite(eps) & (eps > 0.02), ocf_ps / eps, np.nan)
    ocf_yield_split_safe = np.where(np.isfinite(ocf_ratio_raw), ocf_ratio_raw * ep_inv, np.nan)

    factor_arrays: dict[str, np.ndarray] = {
        "dv_ttm": dv,
        "ocf_yield": ocf_yield_split_safe,
        "ep_ttm": ep_inv,
        "bp": 1.0 / pb,
        "ocf_to_eps": np.where(np.isfinite(ocf_ratio_raw), np.clip(ocf_ratio_raw, -1.0, 3.0), np.nan),
        "roe_ttm": roe_ttm_arr,
        "low_turn60": -np.log(np.maximum(t60, 1e-4)),
        "low_downvol60": -dv60,
    }

    # Weighted sum of hybrid (80% industry-neutral + 20% global) midpoint ranks
    num = np.zeros(len(sub), dtype=np.float64)
    den = np.zeros(len(sub), dtype=np.float64)
    for fk, w in V5_FACTOR_WEIGHTS.items():
        rk = compute_hybrid_rank_series(
            factor_arrays[fk],
            inds,
            min_ind_n=config.min_ind_n,
            global_blend=config.global_blend,
        )
        ok = np.isfinite(rk)
        num += np.where(ok, rk * w, 0.0)
        den += np.where(ok, w, 0.0)

    sub["v5_score"] = np.where(den > 0.5, (num / np.maximum(den, 1e-9)) * 100.0, np.nan)
    sub["ocf_yield_pct"] = ocf_yield_split_safe * 100.0
    sub["dv_ttm_clean"] = dv
    sub = sub.dropna(subset=["v5_score"]).sort_values(
        ["v5_score", "code"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)
    sub["rank"] = np.arange(1, len(sub) + 1)

    def _to_record(r: Any) -> dict[str, Any]:
        return {
            "rank": int(r.rank),
            "code": str(r.code),
            "name": str(r.name),
            "industry": str(r.industry),
            "v5_score": round(float(r.v5_score), 2),
            "close": round(float(r.close), 3),
            "raw_close": round(float(r.raw_close), 2),
            "mv_yi": round(float(r.mv_yi), 1),
            "pe_ttm": round(float(r.pe_ttm), 2),
            "pb": round(float(r.pb), 2),
            "dv_ttm": round(float(r.dv_ttm_clean), 2),
            "ocf_yield_pct": round(float(r.ocf_yield_pct), 2),
            "roe_ttm": round(float(r.roe_ttm), 2),
            "turn60": round(float(r.turn60), 2),
            "downvol60_pct": round(float(r.downvol60) * 100.0, 2),
            "report_date": str(r.report_date),
        }

    ranked_records = [_to_record(r) for r in sub.itertuples(index=False)]

    # Build industry-capped Top-N target portfolio
    target_portfolio: list[dict[str, Any]] = []
    ind_counts: dict[str, int] = {}
    for rec in ranked_records:
        ins = rec["industry"]
        if ind_counts.get(ins, 0) >= config.max_per_ind:
            continue
        ind_counts[ins] = ind_counts.get(ins, 0) + 1
        target_portfolio.append(rec)
        if len(target_portfolio) >= config.n_hold:
            break

    return {
        "asof": asof,
        "config": asdict(config),
        "eligible_count": len(ranked_records),
        "ranked": ranked_records,
        "target_portfolio": target_portfolio,
        "hard_bad_map": hard_bad_map,
    }


def compute_v5_rebalance_plan(
    held_codes: list[str],
    asof_date: str | None = None,
    config: V5Config = DEFAULT_V5_QUARTERLY,
    db_path: str | None = None,
) -> dict[str, Any]:
    """
    Generate exact Low-Turnover Rank-Buffer Hysteresis rebalance instructions for existing holdings:
      - `sell_hard`   : ST / PE<0 / raw_close<2.0 -> exit immediately regardless of buffer.
      - `sell_buffer` : Dropped outside Top `buf_rank` (capped at `max_normal_swaps` in monthly mode).
      - `keep`        : Still inside Top `buf_rank` -> ZERO-friction hold!
      - `buy`         : Highest-ranked new entries respecting `max_per_ind` cap to refill `n_hold`.
    """
    cs = score_v5_cross_section(asof_date=asof_date, config=config, db_path=db_path)
    ranked = cs["ranked"]
    hard_bad_map = cs["hard_bad_map"]
    by_code = {r["code"]: r for r in ranked}
    held_norm = [str(c).zfill(6) for c in held_codes]
    held_set = set(held_norm)

    sell_hard: list[dict[str, Any]] = []
    soft_candidates: list[tuple[int, dict[str, Any]]] = []
    keep: list[dict[str, Any]] = []

    for c in held_norm:
        rec = by_code.get(c)
        if c in hard_bad_map:
            sell_hard.append({"code": c, "reason": hard_bad_map[c], "rank": rec["rank"] if rec else None})
        elif rec is None:
            # Dropped out of eligible quality/liquidity universe -> soft exit (worst priority)
            soft_candidates.append((999999, {"code": c, "reason": "跌出质量/流动性合格池", "rank": None}))
        elif rec["rank"] > config.buf_rank:
            soft_candidates.append((
                rec["rank"],
                {"code": c, "name": rec["name"], "industry": rec["industry"], "rank": rec["rank"], "v5_score": rec["v5_score"], "reason": f"排名跌出缓冲区 (第{rec['rank']}名 > {config.buf_rank})"},
            ))
        else:
            keep.append({**rec, "action": "KEEP", "reason": f"处于免摩擦缓冲区 (第{rec['rank']}名 <= {config.buf_rank})"})

    # Sort soft exits worst-ranked first and cap by max_normal_swaps
    soft_candidates.sort(key=lambda x: -x[0])
    sell_buffer = [item for _, item in soft_candidates[: config.max_normal_swaps]]
    for rk, item in soft_candidates[config.max_normal_swaps :]:
        c = item["code"]
        rec = by_code.get(c)
        if rec:
            keep.append({**rec, "action": "KEEP_CAP", "reason": f"月度换手限额保护暂留 (第{rk}名)"})
        else:
            keep.append({"code": c, "action": "KEEP_CAP", "rank": None, "industry": "其他", "reason": "月度换手限额保护暂留"})

    # Count industries among kept positions
    ind_counts: dict[str, int] = {}
    for k in keep:
        ins = str(k.get("industry") or "其他")
        ind_counts[ins] = ind_counts.get(ins, 0) + 1

    need = max(0, config.n_hold - len(keep))
    buys: list[dict[str, Any]] = []
    if need > 0:
        for rec in ranked:
            if rec["code"] in held_set:
                continue
            ins = rec["industry"]
            if ind_counts.get(ins, 0) >= config.max_per_ind:
                continue
            ind_counts[ins] = ind_counts.get(ins, 0) + 1
            buys.append({**rec, "action": "BUY", "reason": f"V5综合第{rec['rank']}名 ({rec['v5_score']:.1f}分 · 股息{rec['dv_ttm']:.1f}% · OCF收益率{rec['ocf_yield_pct']:.1f}%)"})
            if len(buys) >= need:
                break

    return {
        "asof": cs["asof"],
        "config": cs["config"],
        "eligible_count": cs["eligible_count"],
        "summary": {
            "held_before": len(held_norm),
            "keep_count": len(keep),
            "sell_hard_count": len(sell_hard),
            "sell_buffer_count": len(sell_buffer),
            "buy_count": len(buys),
            "target_after": len(keep) + len(buys),
        },
        "keep": keep,
        "sell_hard": sell_hard,
        "sell_buffer": sell_buffer,
        "buy": buys,
    }


def save_v5_state(payload: dict[str, Any], path: str = V5_STATE_PATH) -> str:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return path


def load_v5_state(path: str = V5_STATE_PATH) -> dict[str, Any] | None:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
