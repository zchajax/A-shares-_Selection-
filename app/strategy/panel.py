"""
策略层 - 因子面板
================
技术因子的定义只在这里：
  动量 = 近 20 日涨幅(%)
  趋势 = (ma5 - ma60) / ma60
  量能 = 近 5 日均量 / 近 20 日均量

fwd_ret 是可成交的毛收益：信号日收盘之后，次日开盘买入，持有 horizon 个交易日，
到期开盘卖出。涨停开盘、跌停开盘、停牌、复权断裂都不给出收益（记在 block 列）。
基本面没有历史序列，不进这张表。
"""
import numpy as np
import pandas as pd

from ..data import database as db
from . import protocol as proto


TECH_FACTORS = list(proto.TECH_FACTORS)
_FACTOR_CN = {"momentum": "动量", "trend": "趋势", "volume": "量能"}

_PREPARED = None
_AUDIT = None


def _load_raw() -> pd.DataFrame:
    etf = {str(c).zfill(6) for c in db.load_etf_codes()}
    with db.get_conn() as conn:
        dk_cols = {r[1] for r in conn.execute("PRAGMA table_info(daily_kline)").fetchall()}
        has_dual = ("raw_close" in dk_cols and "adj_factor" in dk_cols)
        sql = (
            "SELECT code, date, open, high, low, close, volume, amount, "
            "COALESCE(raw_close, close) AS raw_close, "
            "COALESCE(adj_factor, 1.0) AS adj_factor FROM daily_kline"
            if has_dual
            else "SELECT code, date, open, high, low, close, volume, amount, "
                 "close AS raw_close, 1.0 AS adj_factor FROM daily_kline"
        )
        raw = pd.read_sql(sql, conn)
    raw["code"] = raw["code"].astype(str).str.zfill(6)
    raw["date"] = raw["date"].astype(str)
    raw = raw.loc[~raw["code"].isin(etf)]
    # 0/3/6 开头是沪深A股（含全部退市股）。15/51/58 等基金代码不进这次检验。
    raw = raw.loc[raw["code"].str.startswith(("0", "3", "6"))]
    raw = raw.sort_values(["code", "date"], kind="mergesort")
    return raw.reset_index(drop=True)


def _compute_st_mask(dates_arr: np.ndarray, st_intervals: list[tuple[str, str]]) -> np.ndarray:
    """严格 Point-in-Time：根据历史更名区间计算每一交易日是否处于 ST/*ST/退市整理状态。"""
    n = len(dates_arr)
    if not st_intervals or n == 0:
        return np.zeros(n, dtype=bool)
    mask = np.zeros(n, dtype=bool)
    for sd, ed in st_intervals:
        mask |= (dates_arr >= sd) & (dates_arr <= ed)
    return mask


def _compute_days_listed(dates_arr: np.ndarray, list_date: str) -> np.ndarray:
    """计算每一交易日相对上市日的约计交易日数（用于新股60日次新过滤，零未来函数）。"""
    n = len(dates_arr)
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    if list_date and len(list_date) >= 10:
        # 若上市日期早于样本起点，则从样本第一天起已充分上市
        if str(list_date)[:10] <= "2015-01-01":
            return np.full(n, 500, dtype=np.int32)
        try:
            ld_ts = pd.Timestamp(str(list_date)[:10])
            dt_idx = pd.to_datetime(dates_arr, errors="coerce")
            cal_diff = (dt_idx - ld_ts).days.to_numpy(dtype=float)
            return np.maximum(0, np.round(cal_diff * (244.0 / 365.0))).astype(np.int32)
        except Exception:
            pass
    return np.arange(n, dtype=np.int32) + 1


def invalidate_cache():
    """当本地数据库日线更新后，清空内存面板缓存以便重新加载最新行情。"""
    global _PREPARED, _AUDIT
    _PREPARED = None
    _AUDIT = None


def load_recent_market(cal_days: int = 450) -> list[dict]:
    """
    仅加载最近 cal_days 个自然日(约 300 个交易日)的日线面板，
    专供每日增量更新后极速重算当日 10/60/120 日截面特征与候选池(耗时仅 2~3 秒)。
    """
    from datetime import date, timedelta
    since = (date.today() - timedelta(days=int(cal_days))).isoformat()
    etf = {str(c).zfill(6) for c in db.load_etf_codes()}
    with db.get_conn() as conn:
        dk_cols = {r[1] for r in conn.execute("PRAGMA table_info(daily_kline)").fetchall()}
        has_dual = ("raw_close" in dk_cols and "adj_factor" in dk_cols)
        sql = (
            "SELECT code, date, open, high, low, close, volume, amount, "
            "COALESCE(raw_close, close) AS raw_close, "
            "COALESCE(adj_factor, 1.0) AS adj_factor "
            "FROM daily_kline WHERE date >= ?"
            if has_dual
            else "SELECT code, date, open, high, low, close, volume, amount, "
                 "close AS raw_close, 1.0 AS adj_factor "
                 "FROM daily_kline WHERE date >= ?"
        )
        raw = pd.read_sql(sql, conn, params=(since,))
    if raw.empty:
        return []
    raw["code"] = raw["code"].astype(str).str.zfill(6)
    raw = raw.loc[~raw["code"].isin(etf)]
    raw = raw.loc[raw["code"].str.startswith(("0", "3", "6"))]
    raw = raw.sort_values(["code", "date"], kind="mergesort").reset_index(drop=True)

    slist = db.load_stock_list()
    lifecycle = db.load_stock_lifecycle()
    st_map = db.load_st_history()
    submap = db.load_subsector_map() or {}
    indmap = dict(submap)
    for c_k, lc in lifecycle.items():
        if lc.get("industry"):
            indmap.setdefault(c_k, lc["industry"])
    if slist is not None and not slist.empty:
        slist = slist.copy()
        slist["code"] = slist["code"].astype(str).str.zfill(6)
        for c_k, ind_v in zip(slist["code"], slist["industry"]):
            if ind_v and str(ind_v).strip() and str(ind_v) != "None":
                indmap[c_k] = ind_v

    frames = []
    for code, g in raw.groupby("code", sort=False):
        if len(g) < proto.WARMUP:
            continue
        c_str = str(code)
        lc = lifecycle.get(c_str) or {}
        dates_arr = g["date"].astype(str).to_numpy()
        close = g["close"].to_numpy(dtype=float)
        high = g["high"].to_numpy(dtype=float)
        low = g["low"].to_numpy(dtype=float)
        vol = g["volume"].to_numpy(dtype=float)
        amt = pd.to_numeric(g["amount"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        raw_close = pd.to_numeric(g["raw_close"], errors="coerce").fillna(pd.Series(close)).to_numpy(dtype=float)
        adj_f = pd.to_numeric(g["adj_factor"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
        frames.append({
            "code": c_str,
            "industry": indmap.get(c_str) or "未分类",
            "date": dates_arr,
            "open": g["open"].to_numpy(dtype=float),
            "high": high,
            "low": low,
            "close": close,
            "raw_close": raw_close,
            "adj_factor": adj_f,
            "volume": vol,
            "amount": amt,
            "is_st": _compute_st_mask(dates_arr, st_map.get(c_str) or []),
            "days_listed": _compute_days_listed(dates_arr, lc.get("list_date", "")),
            "list_status": lc.get("list_status", "L"),
            "delist_date": lc.get("delist_date", ""),
            "limit": proto.limit_ratio(c_str),
        })
    return frames


def load_market(progress_cb=None):
    """读入并算好因子的逐股表（含全部退市股与历史 ST 掩码，零幸存者偏差）。同一进程里只做一次。"""
    global _PREPARED, _AUDIT
    if _PREPARED is not None:
        if progress_cb:
            progress_cb(1, 1)
        return _PREPARED, _AUDIT

    raw = _load_raw()
    slist = db.load_stock_list()
    lifecycle = db.load_stock_lifecycle()
    st_map = db.load_st_history()
    submap = db.load_subsector_map() or {}
    indmap = dict(submap)
    for c_k, lc in lifecycle.items():
        if lc.get("industry"):
            indmap.setdefault(c_k, lc["industry"])
    if slist is None or slist.empty:
        names = pd.DataFrame(columns=["code", "name"])
    else:
        slist = slist.copy()
        slist["code"] = slist["code"].astype(str).str.zfill(6)
        for c_k, ind_v in zip(slist["code"], slist["industry"]):
            if ind_v and str(ind_v).strip() and str(ind_v) != "None":
                indmap[c_k] = ind_v
        names = slist

    last = raw.groupby("code", sort=False)["date"].agg(["min", "max", "count"])
    global_max = str(raw["date"].max()) if not raw.empty else ""
    global_min = str(raw["date"].min()) if not raw.empty else ""
    n_survive = int((last["max"] == global_max).sum()) if len(last) else 0
    delisted_codes_in_raw = sum(
        1 for c in last.index if (lifecycle.get(str(c)) or {}).get("list_status") == "D"
    )
    n_delist_name = delisted_codes_in_raw
    if n_delist_name == 0 and not names.empty and "name" in names.columns:
        n_delist_name = int(names["name"].fillna("").astype(str).str.contains("退").sum())

    prev_close = raw.groupby("code", sort=False)["close"].shift(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        day_ret = raw["close"].to_numpy(dtype=float) / prev_close.to_numpy(dtype=float) - 1.0
    n_break = int(np.nansum(np.abs(day_ret) > proto.BREAK_ABS))

    _AUDIT = {
        "n_rows": int(len(raw)),
        "n_codes": int(raw["code"].nunique()) if len(raw) else 0,
        "date_min": global_min,
        "date_max": global_max,
        "n_end_on_last": n_survive,
        "n_name_delist": n_delist_name,
        "n_delisted_in_panel": int(delisted_codes_in_raw),
        "n_stock_list": int(len(names)),
        "n_break_rows": n_break,
        "n_start_after_2022": int((last["min"] > "2022-01-01").sum()) if len(last) else 0,
    }

    frames = []
    total = int(raw["code"].nunique()) if len(raw) else 0
    for i, (code, g) in enumerate(raw.groupby("code", sort=False)):
        if progress_cb and (i % 50 == 0 or i + 1 == total):
            progress_cb(i + 1, total)
        g = g.reset_index(drop=True)
        if len(g) < proto.WARMUP + 2:
            continue
        c_str = str(code)
        lc = lifecycle.get(c_str) or {}
        dates_arr = g["date"].astype(str).to_numpy()
        close = g["close"].to_numpy(dtype=float)
        high = g["high"].to_numpy(dtype=float)
        low = g["low"].to_numpy(dtype=float)
        vol = g["volume"].to_numpy(dtype=float)
        amt = pd.to_numeric(g["amount"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        raw_close = pd.to_numeric(g["raw_close"], errors="coerce").fillna(pd.Series(close)).to_numpy(dtype=float)
        adj_f = pd.to_numeric(g["adj_factor"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
        mom = pd.Series(close).pct_change(20).to_numpy() * 100.0
        ma5 = pd.Series(close).rolling(5).mean().to_numpy()
        ma60 = pd.Series(close).rolling(60).mean().to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            trend = (ma5 - ma60) / ma60
        vser = pd.Series(vol)
        with np.errstate(invalid="ignore", divide="ignore"):
            volf = (vser.rolling(5).mean() / vser.rolling(20).mean().replace(0, np.nan)).to_numpy()
        industry = indmap.get(c_str) or "未分类"
        frames.append({
            "code": c_str,
            "industry": industry,
            "date": dates_arr,
            "open": g["open"].to_numpy(dtype=float),
            "high": high,
            "low": low,
            "close": close,
            "raw_close": raw_close,
            "adj_factor": adj_f,
            "volume": vol,
            "amount": amt,
            "is_st": _compute_st_mask(dates_arr, st_map.get(c_str) or []),
            "days_listed": _compute_days_listed(dates_arr, lc.get("list_date", "")),
            "list_status": lc.get("list_status", "L"),
            "delist_date": lc.get("delist_date", ""),
            "momentum": mom,
            "trend": trend,
            "volume_f": volf,
            "limit": proto.limit_ratio(c_str),
        })
    _PREPARED = frames
    return _PREPARED, _AUDIT


def _signals_from_prepared(item: dict, horizon: int, min_hist: int) -> pd.DataFrame | None:
    """
    由一只股票的数组生成信号行。block: ok/limit_up/limit_down/suspend/break/missing。
    【P0-5 抗幸存者偏差修复】：
      - 对于已退市股票 (list_status=='D' 或 delist_date 非空)，不再截断退市前最后 horizon 个交易日的信号；
        若持有期内触发退市，按最后交易日收盘价并施加 -10% 退市强平折价真实计入亏损！
      - 同步透传信号日严格 Point-in-Time 的 is_st / raw_close / days_listed，杜绝未来函数与事后过滤。
    """
    close = item["close"]
    open_ = item["open"]
    vol = item["volume"]
    dates = item["date"]
    n = close.size
    is_delisted = (str(item.get("list_status") or "") == "D") or bool(item.get("delist_date"))
    last = (n - 3) if is_delisted else (n - 1 - (1 + horizon))
    start = min_hist - 1
    if start > last or n < min_hist + 2:
        return None
    i = np.arange(start, last + 1)
    entry = i + 1
    raw_exit = i + 1 + horizon
    delist_hit = raw_exit >= n
    exit_ = np.minimum(raw_exit, n - 1)
    brk = np.zeros(n, dtype=np.int32)
    with np.errstate(invalid="ignore", divide="ignore"):
        day_ret = np.empty(n)
        day_ret[0] = np.nan
        day_ret[1:] = close[1:] / close[:-1] - 1.0
    brk[1:] = np.abs(day_ret[1:]) > proto.BREAK_ABS
    cbrk = np.cumsum(brk)
    # brk[i+1 .. exit_] = cbrk[exit_] - cbrk[i]
    n_break = cbrk[exit_] - cbrk[i]
    window_break = n_break > 0

    entry_open = open_[entry]
    exit_open = np.where(delist_hit, close[n - 1] * 0.90, open_[exit_]).astype(float)
    real_exit_idx = exit_.copy()
    entry_prev = close[i]
    exit_prev = close[np.maximum(0, exit_ - 1)]
    entry_vol = vol[entry]
    exit_vol = vol[exit_]
    lim_by_bar = proto.limit_ratio_array(item.get("code", ""), dates)
    lim_e = lim_by_bar[entry]
    lim_x = lim_by_bar[exit_]
    with np.errstate(invalid="ignore", divide="ignore"):
        gap_e = entry_open / entry_prev - 1.0
        gap_x = exit_open / exit_prev - 1.0

    block = np.full(i.size, "ok", dtype=object)
    bad = ~(
        np.isfinite(entry_open) & np.isfinite(exit_open)
        & np.isfinite(entry_prev) & np.isfinite(exit_prev)
        & (entry_open > 0) & (exit_open > 0)
    )
    block[bad] = "missing"
    block[(block == "ok") & window_break] = "break"
    # 入场受阻（停牌或开盘涨停买不进）：资金仍为现金，不产生持仓
    block[(block == "ok") & (entry_vol <= 0)] = "suspend"
    up = (block == "ok") & np.isfinite(gap_e) & (gap_e >= lim_e - proto.LIMIT_EPS)
    block[up] = "limit_up"

    # 【修复 R03】：对于已经成功买入 (block == 'ok') 但到期日遇到跌停或停牌卖不出的持仓（非退市强平），
    # 严禁将其置为 NaN 从回测样本中删掉（避免抹除连续跌停尾部亏损）！
    # 而是向后顺延寻找后续第一个非停牌且未封死跌停的可卖交易日开盘价真实结算（若直至样本末日仍不可卖则按末日收盘盯市结算）。
    exit_stuck = (block == "ok") & (~delist_hit) & (
        (exit_vol <= 0)
        | (np.isfinite(gap_x) & (gap_x <= -(lim_x - proto.LIMIT_EPS)))
    )
    if np.any(exit_stuck):
        stuck_indices = np.where(exit_stuck)[0]
        for k_pos in stuck_indices:
            cur_x = int(exit_[k_pos])
            settled = False
            for nxt in range(cur_x + 1, min(n, cur_x + 30)):
                v_nxt = vol[nxt]
                o_nxt = open_[nxt]
                pc_nxt = close[nxt - 1]
                if v_nxt > 0 and np.isfinite(o_nxt) and o_nxt > 0 and np.isfinite(pc_nxt) and pc_nxt > 0:
                    g_nxt = o_nxt / pc_nxt - 1.0
                    if g_nxt > -(lim_by_bar[nxt] - proto.LIMIT_EPS):
                        exit_open[k_pos] = o_nxt
                        real_exit_idx[k_pos] = nxt
                        settled = True
                        break
            if not settled:
                last_idx = n - 1
                end_px = close[last_idx] if (np.isfinite(close[last_idx]) and close[last_idx] > 0) else exit_open[k_pos]
                exit_open[k_pos] = end_px * (0.90 if is_delisted else 1.0)
                real_exit_idx[k_pos] = last_idx

    with np.errstate(invalid="ignore", divide="ignore"):
        gross = exit_open / entry_open - 1.0
    gross = np.where(block == "ok", gross, np.nan)

    mom = item["momentum"][i]
    trend = item["trend"][i]
    volf = item["volume_f"][i]
    is_st_arr = item["is_st"][i] if "is_st" in item else np.zeros(i.size, dtype=bool)
    raw_c_arr = item["raw_close"][i] if "raw_close" in item else close[i]
    days_l_arr = item["days_listed"][i] if "days_listed" in item else np.full(i.size, 500, dtype=np.int32)
    keep = np.isfinite(mom) & np.isfinite(trend) & np.isfinite(volf) & (block != "missing")
    if not np.any(keep):
        return None
    return pd.DataFrame({
        "date": dates[i[keep]],
        "code": item["code"],
        "industry": item["industry"],
        "momentum": mom[keep],
        "trend": trend[keep],
        "volume": volf[keep],
        "fwd_ret": gross[keep],
        "block": block[keep],
        "entry_date": dates[entry[keep]],
        "exit_date": dates[real_exit_idx[keep]],
        "is_st": is_st_arr[keep],
        "raw_close": raw_c_arr[keep],
        "days_listed": days_l_arr[keep],
        "delist_hit": delist_hit[keep],
    })


def build_panel(fwd_days: int = 5, min_len: int = None, progress_cb=None) -> pd.DataFrame:
    """
    长表面板。date 是信号日（因子只用到这一天收盘）。
    fwd_ret 只在 block=='ok' 时有值，单位是开盘到开盘的毛收益。
    """
    if min_len is None:
        min_len = proto.WARMUP
    prepared, _ = load_market(progress_cb=progress_cb)
    frames = []
    for item in prepared:
        sig = _signals_from_prepared(item, int(fwd_days), int(min_len))
        if sig is not None and not sig.empty:
            frames.append(sig)
    cols = ["date", "code", "industry", "momentum", "trend", "volume",
            "fwd_ret", "block", "entry_date", "exit_date"]
    if not frames:
        return pd.DataFrame(columns=cols)
    return pd.concat(frames, ignore_index=True)


def sample_rebalance_dates(panel: pd.DataFrame, step: int) -> list:
    """每隔 step 个信号日取一个调仓日，使持有期首尾相接、收益不重叠。"""
    dates = sorted(panel["date"].astype(str).unique())
    if step <= 1:
        return dates
    return dates[::step]


def self_check_signals() -> list[str]:
    """用构造出来的价格核对涨停分类，不读数据库。"""
    n = 100
    close = np.full(n, 10.0)
    open_ = np.full(n, 10.0)
    open_[90] = 11.0  # 相对前收 10，正好 +10%
    dates = pd.bdate_range("2024-01-01", periods=n).strftime("%Y-%m-%d").to_numpy()
    item = {
        "code": "600000",
        "industry": "银行",
        "date": dates,
        "open": open_,
        "close": close,
        "volume": np.full(n, 1000.0),
        "momentum": np.full(n, 1.0),
        "trend": np.full(n, 0.01),
        "volume_f": np.full(n, 1.0),
        "limit": 0.10,
    }
    # 因子在检验里直接给定，warmup 仍按索引截断。
    sig = _signals_from_prepared(item, horizon=5, min_hist=90)
    ok = True
    lines = []

    def check(name, cond):
        nonlocal ok
        ok = ok and bool(cond)
        lines.append(("PASS " if cond else "FAIL ") + name)

    check("合成序列能生成信号", sig is not None and not sig.empty)
    if sig is not None and not sig.empty:
        hit = sig.loc[sig["entry_date"] == dates[90]]
        check("10% 开盘被标成涨停且没有收益",
              len(hit) == 1 and hit.iloc[0]["block"] == "limit_up"
              and not np.isfinite(hit.iloc[0]["fwd_ret"]))
        flat = sig.loc[sig["block"] == "ok"]
        check("其余平盘有成交且毛收益为 0",
              len(flat) > 0 and np.nanmax(np.abs(flat["fwd_ret"].to_numpy())) < 1e-12)
    if not ok:
        raise RuntimeError("信号分类核对失败:\n" + "\n".join(lines))
    return lines
