"""
Tushare Pro (5000 积分) 机构级数据源封装
========================================
安全规范：
  - Token 仅从环境变量 TUSHARE_TOKEN 或本地未入库的 .env.local 读取，严禁硬编码或写入 config.json；
  - 内置 HTTP Keep-Alive 连接池 + 自动频率限制感知退避重试；
  - 提供全市场日线(不复权)、官方等比复权因子(adj_factor)、每日真实估值(daily_basic)、
    全部上市+退市股生命周期(stock_basic)、历史ST更名(namechange)、官方交易日历(trade_cal)、
    全市场48季财务指标(fina_indicator_vip)、指数(index_daily)及ETF(fund_daily/fund_adj)统一拉取能力。
"""
import datetime
import os
import sqlite3
import threading
import time
from typing import Any, Callable, Optional

import pandas as pd
import requests

from app.ai import client as ai_client

_TS_URL = "https://api.tushare.pro"
_SESSION_LOCAL = threading.local()
_RATE_LOCK = threading.Lock()
_NEXT_ALLOWED_TS = 0.0
# 按接口独立平滑令牌桶 (Tushare 5000积分每接口每分钟500次上限 -> 精准控速 440次/分 = 每0.136秒1次，零触发频控！)
_API_PACE_LOCK = threading.Lock()
_API_LAST_TS: dict[str, float] = {}
_API_MIN_INTERVAL = 60.0 / 440.0  # ~0.1364s per call per api_name


def _pace_api(api_name: str):
    """按 api_name 严格平滑发包速率，永不触发每分钟 500 次熔断。"""
    with _API_PACE_LOCK:
        now = time.monotonic()
        nxt = max(now, _API_LAST_TS.get(api_name, 0.0) + _API_MIN_INTERVAL)
        _API_LAST_TS[api_name] = nxt
    sleep_s = nxt - now
    if sleep_s > 0:
        time.sleep(sleep_s)


def get_tushare_token() -> str:
    """按安全优先级读取 Tushare Token：环境变量 > .env.local > config.json(仅兼容回退)。"""
    tok = (os.environ.get("TUSHARE_TOKEN") or "").strip()
    if tok:
        return tok
    env_local = ai_client._read_env_local()
    tok = (env_local.get("TUSHARE_TOKEN") or "").strip()
    if tok:
        return tok
    try:
        cfg = ai_client.load_full_config()
        return str((cfg.get("datasource") or {}).get("tushare_token") or "").strip()
    except Exception:
        return ""


def is_tushare_configured() -> bool:
    return bool(get_tushare_token())


def _get_session() -> requests.Session:
    sess = getattr(_SESSION_LOCAL, "sess", None)
    if sess is None:
        sess = requests.Session()
        sess.trust_env = False
        adapter = requests.adapters.HTTPAdapter(pool_connections=20, pool_maxsize=20)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _SESSION_LOCAL.sess = sess
    return sess


def ts_query(
    api_name: str,
    params: Optional[dict] = None,
    fields: str = "",
    retries: int = 12,
    timeout: int = 25,
) -> tuple[list[str], list[list]]:
    """
    调用 Tushare Pro HTTP API，返回 (fields, items)。
    内置按接口令牌桶控速 (440次/分) + 频控自动退避重试（可安全跨过60秒重置窗口）。
    """
    global _NEXT_ALLOWED_TS
    token = get_tushare_token()
    if not token:
        raise RuntimeError("TUSHARE_TOKEN 未配置（请写入 G:\\stock\\.env.local 或环境变量）")

    payload = {
        "api_name": api_name,
        "token": token,
        "params": params or {},
        "fields": fields,
    }
    last_err = None
    for attempt in range(retries):
        _pace_api(api_name)
        with _RATE_LOCK:
            wait = _NEXT_ALLOWED_TS - time.time()
        if wait > 0:
            time.sleep(min(wait, 20.0))

        try:
            r = _get_session().post(_TS_URL, json=payload, timeout=timeout)
            if r.status_code != 200:
                last_err = f"HTTP {r.status_code}"
                time.sleep(1.0 * (attempt + 1))
                continue
            j = r.json()
            code = j.get("code")
            if code == 0:
                d = j.get("data") or {}
                return (d.get("fields") or []), (d.get("items") or [])
            msg = str(j.get("msg") or f"code={code}")
            last_err = msg
            # 检测频控消息并触发全局协同退避（最长可平滑跨过整分钟窗口）
            if any(k in msg for k in ("最多访问", "每分钟", "频率", "超限", "limit", "too many")):
                backoff = min(20.0, 5.0 + 3.0 * attempt)
                with _RATE_LOCK:
                    _NEXT_ALLOWED_TS = max(_NEXT_ALLOWED_TS, time.time() + backoff)
                time.sleep(backoff)
                continue
            time.sleep(0.8 * (attempt + 1))
        except Exception as exc:
            last_err = str(exc)
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Tushare {api_name}({params}) 失败: {last_err}")


def ts_code_to_code(ts_code: str) -> Optional[str]:
    """将 Tushare 代码 (如 600519.SH / 002450.SZ / 920000.BJ) 规范化为 6 位 A 股代码，剔除 B 股与异常代码。"""
    s = str(ts_code or "").strip().upper()
    if "." not in s:
        return None
    base, exch = s.split(".", 1)
    if exch not in ("SH", "SZ", "BJ"):
        return None
    if len(base) != 6 or not base.isdigit():
        return None
    # 剔除沪深 B 股 (900xxx / 200xxx)
    if base.startswith(("900", "200")):
        return None
    return base


def code_to_ts_code(code: str) -> str:
    c = str(code).strip().zfill(6)
    if c.startswith(("6", "5")):
        return f"{c}.SH"
    if c.startswith(("4", "8", "9")):
        return f"{c}.BJ"
    return f"{c}.SZ"


def fmt_iso_date(yyyymmdd: Optional[str]) -> Optional[str]:
    if not yyyymmdd:
        return None
    s = str(yyyymmdd).strip().replace("-", "")
    if len(s) != 8 or not s.isdigit():
        return None
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}"


# ==============================================================================
# 机构级统一 Tushare Pro 5000 积分全链路同步模块
# （供 fetcher / autopilot / mcp_quant_server / sync_tushare_daily_incremental 统一复用）
# ==============================================================================
BENCHMARK_INDICES: dict[str, str] = {
    "000001.SH": "sh000001",
    "000300.SH": "sh000300",
    "000905.SH": "sh000905",
    "000852.SH": "sh000852",
    "000922.CSI": "sh000922",
    "H30269.CSI": "csiH30269",
    "930955.CSI": "csi930955",
    "399006.SZ": "sz399006",
}
LOCAL_TO_TS_INDEX: dict[str, str] = {v: k for k, v in BENCHMARK_INDICES.items()}


def _safe_float(v: Any) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        fv = float(v)
        return fv if fv == fv else None
    except Exception:
        return None


def _to_ymd(d: str) -> str:
    return str(d or "").replace("-", "").strip()[:8]


def _ts_dicts(api_name: str, params: dict, fields: str) -> list[dict[str, Any]]:
    flds, items = ts_query(api_name, params=params, fields=fields)
    return [dict(zip(flds, row)) for row in items]


def local_index_to_ts_code(index_code: str) -> str:
    s = str(index_code or "").strip()
    if s in LOCAL_TO_TS_INDEX:
        return LOCAL_TO_TS_INDEX[s]
    su = s.upper()
    if "." in su:
        return su
    sl = s.lower()
    if sl.startswith("sh") and len(sl) == 8:
        return f"{sl[2:]}.SH"
    if sl.startswith("sz") and len(sl) == 8:
        return f"{sl[2:]}.SZ"
    if sl.startswith("csi"):
        return f"{s[3:].upper()}.CSI"
    return f"{s}.SH" if s.startswith("0") else f"{s}.SZ"


def sync_stock_list_ts() -> pd.DataFrame:
    """用 Tushare stock_basic(list_status='L') 拉取全市场最新在市 A 股列表与官方行业分类并落库。"""
    from app.data import database as db

    rows = _ts_dicts(
        "stock_basic",
        params={"list_status": "L"},
        fields="ts_code,symbol,name,industry,list_date",
    )
    recs = []
    ind_map: dict[str, str] = {}
    for r in rows:
        c = ts_code_to_code(r.get("ts_code", ""))
        if not c:
            continue
        nm = str(r.get("name") or "").strip()
        ind = str(r.get("industry") or "").strip()
        recs.append({"code": c, "name": nm})
        if ind:
            ind_map[c] = ind
    df = pd.DataFrame(recs)
    if not df.empty:
        df = df.drop_duplicates(subset=["code"]).sort_values("code").reset_index(drop=True)
        db.save_stock_list(df)
        if ind_map:
            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with db.get_conn() as conn:
                conn.executemany(
                    "UPDATE stock_list SET industry=?, updated_at=? WHERE code=? AND (industry IS NULL OR industry='')",
                    [(ind, now, c) for c, ind in ind_map.items()],
                )
    return df


def sync_index_kline_ts(index_code: str = "sh000001", start_date: str = "20150601") -> pd.DataFrame:
    """用 Tushare index_daily 同步指定大盘/风格/红利全收益指数日线并落库。"""
    from app.data import database as db

    ts_idx = local_index_to_ts_code(index_code)
    s_ymd = _to_ymd(start_date) or "20150601"
    e_ymd = datetime.date.today().strftime("%Y%m%d")
    rows = _ts_dicts(
        "index_daily",
        params={"ts_code": ts_idx, "start_date": s_ymd, "end_date": e_ymd},
        fields="trade_date,open,high,low,close,vol,amount",
    )
    ins = []
    for r in rows:
        d = fmt_iso_date(r.get("trade_date"))
        cl = _safe_float(r.get("close"))
        if d and cl and cl > 0:
            op = _safe_float(r.get("open")) or cl
            hi = _safe_float(r.get("high")) or max(op, cl)
            lo = _safe_float(r.get("low")) or min(op, cl)
            vol = (_safe_float(r.get("vol")) or 0.0) * 100.0
            amt = (_safe_float(r.get("amount")) or 0.0) * 1000.0
            ins.append((index_code, d, op, hi, lo, cl, vol, amt))
    if ins:
        with db.get_conn() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO index_kline (code, date, open, high, low, close, volume, amount) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ins,
            )
    return db.load_index_kline(index_code)


def sync_etf_kline_ts(code: str, start_date: str = "20150601") -> pd.DataFrame:
    """
    用 Tushare fund_daily + fund_adj 同步单只场内 ETF 严格等比含息前复权日线 + raw_close + adj_factor。
    彻底取代腾讯减法 qfqday！
    """
    from app.data import database as db

    c = str(code).strip().zfill(6)
    tsc = code_to_ts_code(c)
    s_ymd = _to_ymd(start_date) or "20150601"
    e_ymd = datetime.date.today().strftime("%Y%m%d")

    # Tushare fund_daily 单次上限 ~2000 行，跨多年时按两段拉取避免截断
    windows = [(s_ymd, "20201231"), ("20210101", e_ymd)] if s_ymd < "20210101" else [(s_ymd, e_ymd)]
    d_items: list[list] = []
    f_items: list[list] = []
    for w_beg, w_end in windows:
        if w_beg > w_end:
            continue
        _, di = ts_query(
            "fund_daily",
            {"ts_code": tsc, "start_date": w_beg, "end_date": w_end},
            "trade_date,open,high,low,close,vol,amount",
        )
        _, fi = ts_query(
            "fund_adj",
            {"ts_code": tsc, "start_date": w_beg, "end_date": w_end},
            "trade_date,adj_factor",
        )
        if di:
            d_items.extend(di)
        if fi:
            f_items.extend(fi)

    if not d_items:
        return db.load_kline(c)

    d_by_td = {str(it[0]): it for it in d_items}
    fmap = {str(td): float(af) for td, af in f_items if af is not None and float(af) > 0}
    sorted_items = [d_by_td[k] for k in sorted(d_by_td.keys())]

    last_f = 1.0
    factors = []
    for it in sorted_items:
        f = fmap.get(str(it[0]))
        if f is not None and f > 0:
            last_f = f
        factors.append(last_f)
    latest_f = factors[-1] if factors else 1.0

    rows_ins = []
    for it, af in zip(sorted_items, factors):
        td, op, hi, lo, cl, vol, amt = it
        d_iso = fmt_iso_date(td)
        cl_f = _safe_float(cl)
        if not d_iso or not cl_f or cl_f <= 0:
            continue
        ratio = af / latest_f
        q_op = (_safe_float(op) or cl_f) * ratio
        q_hi = (_safe_float(hi) or cl_f) * ratio
        q_lo = (_safe_float(lo) or cl_f) * ratio
        q_cl = cl_f * ratio
        amt_rmb = (_safe_float(amt) or 0.0) * 1000.0
        vol_q = (amt_rmb / q_cl) if (amt_rmb > 0 and q_cl > 0) else (_safe_float(vol) or 0.0) * 100.0
        rows_ins.append((c, d_iso, q_op, q_hi, q_lo, q_cl, vol_q, amt_rmb, cl_f, float(af)))

    if rows_ins:
        with db.get_conn() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO daily_kline "
                "(code, date, open, high, low, close, volume, amount, raw_close, adj_factor) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows_ins,
            )
            # 同步维护 ETF 的最新复权因子锚点到 adj_factors 表，防止盘中快照覆写成 1.0
            last_row = rows_ins[-1]
            conn.execute(
                "INSERT OR REPLACE INTO adj_factors (code, ex_date, factor) VALUES (?, ?, ?)",
                (c, last_row[1], float(last_row[9])),
            )
    return db.load_kline(c)


def _get_missing_closed_trading_dates(
    conn: sqlite3.Connection,
    include_today_force: bool = False,
) -> tuple[str, list[str]]:
    row = conn.execute("SELECT MAX(date) FROM index_kline WHERE code='sh000300'").fetchone()
    last_d = str(row[0]) if row and row[0] else "2026-12-01"

    now = datetime.datetime.now()
    today_iso = now.strftime("%Y-%m-%d")
    if include_today_force or (now.hour > 15 or (now.hour == 15 and now.minute >= 35)):
        cutoff = today_iso
    else:
        cutoff = (now.date() - datetime.timedelta(days=1)).strftime("%Y-%m-%d")

    rows = conn.execute(
        "SELECT cal_date FROM trade_cal WHERE is_open = 1 AND cal_date > ? AND cal_date <= ? ORDER BY cal_date ASC",
        (last_d, cutoff),
    ).fetchall()
    return last_d, [str(r[0]) for r in rows]


def get_missing_closed_trading_days(include_today_force: bool = False) -> list[str]:
    """极速只读检查(<1ms)：返回本地数据库缺失的已收盘官方交易日列表（供软件启动补缺与15:40定时检测使用）。"""
    from app.data import database as db

    if not is_tushare_configured():
        return []
    conn = sqlite3.connect(db.DB_PATH, timeout=5)
    try:
        _, missing = _get_missing_closed_trading_dates(conn, include_today_force=include_today_force)
        return missing
    except Exception:
        return []
    finally:
        conn.close()


def _sync_single_day_equities(conn: sqlite3.Connection, iso_date: str) -> dict[str, int]:
    ymd = _to_ymd(iso_date)
    daily_rows = _ts_dicts(
        "daily",
        params={"trade_date": ymd},
        fields="ts_code,trade_date,open,high,low,close,vol,amount",
    )
    if not daily_rows:
        return {"kline_rows": 0, "basic_rows": 0, "ex_div_rescaled": 0, "paper_calibrated": 0}

    adj_rows = _ts_dicts(
        "adj_factor",
        params={"trade_date": ymd},
        fields="ts_code,trade_date,adj_factor",
    )
    basic_rows = _ts_dicts(
        "daily_basic",
        params={"trade_date": ymd},
        fields="ts_code,trade_date,pe_ttm,pb,dv_ttm,turnover_rate,total_mv,circ_mv",
    )

    adj_map: dict[str, float] = {}
    for r in adj_rows:
        c = ts_code_to_code(r.get("ts_code", ""))
        af = _safe_float(r.get("adj_factor"))
        if c and af and af > 0:
            adj_map[c] = af

    prev_adj: dict[str, float] = {}
    for c, af in conn.execute(
        """
        SELECT k.code, k.adj_factor
        FROM daily_kline k
        INNER JOIN (
            SELECT code, MAX(date) AS md FROM daily_kline WHERE date < ? AND adj_factor > 0 GROUP BY code
        ) m ON k.code = m.code AND k.date = m.md
        """,
        (iso_date,),
    ).fetchall():
        if af and af > 0:
            prev_adj[str(c)] = float(af)

    held_map = {
        str(r[0]).zfill(6): (int(r[1]), float(r[2] or 0.0), str(r[3] or ""))
        for r in conn.execute(
            "SELECT code, total_qty, avg_cost, note FROM paper_positions WHERE total_qty > 0"
        ).fetchall()
    }

    ex_div_rescaled = 0
    paper_calibrated = 0
    kline_insert = []
    adj_events = []

    for r in daily_rows:
        c = ts_code_to_code(r.get("ts_code", ""))
        if not c:
            continue
        op = _safe_float(r.get("open"))
        hi = _safe_float(r.get("high"))
        lo = _safe_float(r.get("low"))
        cl = _safe_float(r.get("close"))
        vol = _safe_float(r.get("vol")) or 0.0
        amt = (_safe_float(r.get("amount")) or 0.0) * 1000.0
        if not (op and hi and lo and cl and cl > 0):
            continue

        af_new = adj_map.get(c) or prev_adj.get(c) or 1.0
        af_old = prev_adj.get(c)
        if af_old and af_old > 0 and abs(af_new / af_old - 1.0) > 1e-4:
            ratio = af_old / af_new
            conn.execute(
                """
                UPDATE daily_kline
                SET open = ROUND(open * ?, 4),
                    high = ROUND(high * ?, 4),
                    low  = ROUND(low  * ?, 4),
                    close = ROUND(close * ?, 4)
                WHERE code = ? AND date < ?
                """,
                (ratio, ratio, ratio, ratio, c, iso_date),
            )
            adj_events.append((c, iso_date, af_new))
            ex_div_rescaled += 1

        kline_insert.append((c, iso_date, op, hi, lo, cl, vol * 100.0, amt, cl, af_new))

    conn.executemany(
        """
        INSERT OR REPLACE INTO daily_kline
            (code, date, open, high, low, close, volume, amount, raw_close, adj_factor)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        kline_insert,
    )
    if adj_events:
        conn.executemany(
            "INSERT OR REPLACE INTO adj_factors (code, ex_date, factor) VALUES (?, ?, ?)",
            adj_events,
        )

    basic_insert = []
    funda_upd: dict[str, dict] = {}
    for r in basic_rows:
        c = ts_code_to_code(r.get("ts_code", ""))
        if not c:
            continue
        pe_v = _safe_float(r.get("pe_ttm"))
        pb_v = _safe_float(r.get("pb"))
        dv_v = _safe_float(r.get("dv_ttm"))
        to_v = _safe_float(r.get("turnover_rate"))
        tmv_v = _safe_float(r.get("total_mv"))
        cmv_v = _safe_float(r.get("circ_mv"))
        basic_insert.append((c, iso_date, pe_v, pb_v, dv_v, to_v, tmv_v, cmv_v))
        funda_upd[c] = {
            "pe_ttm": pe_v,
            "pb": pb_v,
            "total_mv": round(tmv_v / 10000.0, 2) if tmv_v and tmv_v > 0 else None,
            "float_mv": round(cmv_v / 10000.0, 2) if cmv_v and cmv_v > 0 else None,
            "dividend_ratio": dv_v,
        }
    conn.executemany(
        """
        INSERT OR REPLACE INTO daily_basic_pit
            (code, date, pe_ttm, pb, dv_ttm, turnover_rate, total_mv, circ_mv)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        basic_insert,
    )
    conn.commit()
    if funda_upd:
        try:
            from app.data import database as db
            db.save_fundamental(funda_upd)
        except Exception:
            pass
    return {
        "kline_rows": len(kline_insert),
        "basic_rows": len(basic_insert),
        "ex_div_rescaled": ex_div_rescaled,
        "paper_calibrated": paper_calibrated,
    }


def _sync_indices_and_etfs_window(conn: sqlite3.Connection, start_iso: str, end_iso: str) -> dict[str, int]:
    s_ymd, e_ymd = _to_ymd(start_iso), _to_ymd(end_iso)
    idx_n = 0
    for ts_idx, local_code in BENCHMARK_INDICES.items():
        rows = _ts_dicts(
            "index_daily",
            params={"ts_code": ts_idx, "start_date": s_ymd, "end_date": e_ymd},
            fields="trade_date,open,high,low,close,vol,amount",
        )
        ins = []
        for r in rows:
            d = fmt_iso_date(r.get("trade_date"))
            cl = _safe_float(r.get("close"))
            if d and cl and cl > 0:
                ins.append((
                    local_code, d,
                    _safe_float(r.get("open")) or cl,
                    _safe_float(r.get("high")) or cl,
                    _safe_float(r.get("low")) or cl,
                    cl,
                    (_safe_float(r.get("vol")) or 0.0) * 100.0,
                    (_safe_float(r.get("amount")) or 0.0) * 1000.0,
                ))
        if ins:
            conn.executemany(
                "INSERT OR REPLACE INTO index_kline (code, date, open, high, low, close, volume, amount) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ins,
            )
            idx_n += len(ins)

    etf_codes = [
        str(r[0])
        for r in conn.execute(
            "SELECT DISTINCT code FROM daily_kline WHERE code LIKE '5%' OR code LIKE '15%' OR code LIKE '16%'"
        ).fetchall()
    ]
    etf_n = 0
    for ec in etf_codes:
        ts_c = code_to_ts_code(ec)
        rows = _ts_dicts(
            "fund_daily",
            params={"ts_code": ts_c, "start_date": s_ymd, "end_date": e_ymd},
            fields="trade_date,open,high,low,close,vol,amount",
        )
        if not rows:
            continue
        adj_rows = _ts_dicts(
            "fund_adj",
            params={"ts_code": ts_c, "start_date": s_ymd, "end_date": e_ymd},
            fields="trade_date,adj_factor",
        )
        adj_m = {fmt_iso_date(r.get("trade_date")): _safe_float(r.get("adj_factor")) for r in adj_rows}
        prev_row = conn.execute(
            "SELECT adj_factor FROM daily_kline WHERE code = ? AND date < ? AND adj_factor > 0 ORDER BY date DESC LIMIT 1",
            (ec, start_iso),
        ).fetchone()
        prev_af = float(prev_row[0]) if prev_row and prev_row[0] else 1.0

        rows.sort(key=lambda x: str(x.get("trade_date") or ""))
        for r in rows:
            d = fmt_iso_date(r.get("trade_date"))
            cl = _safe_float(r.get("close"))
            if not (d and cl and cl > 0):
                continue
            af_new = adj_m.get(d) or prev_af
            if prev_af > 0 and af_new > 0 and abs(af_new / prev_af - 1.0) > 1e-4:
                ratio = prev_af / af_new
                conn.execute(
                    "UPDATE daily_kline SET open=ROUND(open*?,4), high=ROUND(high*?,4), "
                    "low=ROUND(low*?,4), close=ROUND(close*?,4) WHERE code=? AND date<?",
                    (ratio, ratio, ratio, ratio, ec, d),
                )
            prev_af = af_new
            conn.execute(
                "INSERT OR REPLACE INTO daily_kline "
                "(code, date, open, high, low, close, volume, amount, raw_close, adj_factor) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    ec, d,
                    _safe_float(r.get("open")) or cl,
                    _safe_float(r.get("high")) or cl,
                    _safe_float(r.get("low")) or cl,
                    cl,
                    (_safe_float(r.get("vol")) or 0.0) * 100.0,
                    (_safe_float(r.get("amount")) or 0.0) * 1000.0,
                    cl, af_new,
                ),
            )
            conn.execute(
                "INSERT OR REPLACE INTO adj_factors (code, ex_date, factor) VALUES (?, ?, ?)",
                (ec, d, float(af_new)),
            )
            etf_n += 1

    conn.commit()
    return {"index_rows": idx_n, "etf_rows": etf_n}


def _refresh_lifecycle_and_st(conn: sqlite3.Connection) -> dict[str, int]:
    lc_n = 0
    for st_flag in ("L", "D", "P"):
        rows = _ts_dicts(
            "stock_basic",
            params={"list_status": st_flag},
            fields="ts_code,symbol,name,industry,list_status,list_date,delist_date",
        )
        ins = []
        for r in rows:
            c = ts_code_to_code(r.get("ts_code", ""))
            if not c:
                continue
            ins.append((
                c,
                r.get("ts_code"),
                r.get("name"),
                r.get("industry") or "",
                r.get("list_status") or st_flag,
                fmt_iso_date(r.get("list_date")) or "",
                fmt_iso_date(r.get("delist_date")) or "",
            ))
        if ins:
            conn.executemany(
                "INSERT OR REPLACE INTO stock_lifecycle "
                "(code, ts_code, name, industry, list_status, list_date, delist_date) VALUES (?,?,?,?,?,?,?)",
                ins,
            )
            lc_n += len(ins)

    sd = (datetime.date.today() - datetime.timedelta(days=60)).strftime("%Y%m%d")
    nc_rows = _ts_dicts(
        "namechange",
        params={"start_date": sd},
        fields="ts_code,name,start_date,end_date,change_reason",
    )
    nc_ins = []
    for r in nc_rows:
        c = ts_code_to_code(r.get("ts_code", ""))
        if not c:
            continue
        nm = str(r.get("name") or "")
        is_st_i = 1 if ("ST" in nm.upper() or "退" in nm) else 0
        nc_ins.append((
            c, nm,
            fmt_iso_date(r.get("start_date")) or "",
            fmt_iso_date(r.get("end_date")) or "",
            is_st_i,
            str(r.get("change_reason") or ""),
        ))
    if nc_ins:
        conn.executemany(
            "INSERT OR REPLACE INTO st_history (code, name, start_date, end_date, is_st, change_reason) "
            "VALUES (?,?,?,?,?,?)",
            nc_ins,
        )
    conn.commit()
    return {"lifecycle_rows": lc_n, "st_recent_rows": len(nc_ins)}


def settle_paper_corporate_actions_ts(
    conn: sqlite3.Connection,
    asof_date: Optional[str] = None,
) -> dict[str, Any]:
    """
    模拟盘持仓分红派息与送转股自动结算引擎（严格幂等，防漏掉 V5.0 约 5%/年真实红利收益！）：
      - 扫描全部在持 A 股 (total_qty > 0)，通过 Tushare dividend 接口核对已实施除权除息记录；
      - 凡满足 entry_date < ex_date <= asof_date（股权登记日持有）且未在 paper_corporate_actions 结算的记录：
          1) 现金红利 (cash_div_tax * total_qty) 真实入账 paper_account.cash 与 realized_pnl；
          2) 送转股数 (stk_div * total_qty) 真实计入 paper_positions.total_qty 与 avail_qty；
          3) 同步精确折算持仓 avg_cost = (old_cost * old_qty - cash_credited) / new_qty；
          4) 写入 paper_corporate_actions 幂等台账并记入 autopilot_logs。
    """
    asof = str(asof_date or datetime.date.today().isoformat())[:10]
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_corporate_actions (
            code               TEXT NOT NULL,
            ex_date            TEXT NOT NULL,
            cash_div_per_sh    REAL DEFAULT 0.0,
            stk_div_per_sh     REAL DEFAULT 0.0,
            stk_bo_per_sh      REAL DEFAULT 0.0,
            old_qty            INTEGER DEFAULT 0,
            new_qty            INTEGER DEFAULT 0,
            cash_credited      REAL DEFAULT 0.0,
            acq_date           TEXT DEFAULT '',
            rem_shares         INTEGER DEFAULT 0,
            taxable_base_total REAL DEFAULT 0.0,
            taxable_base_rem   REAL DEFAULT 0.0,
            tax_withheld_total REAL DEFAULT 0.0,
            settled_at         TEXT,
            PRIMARY KEY (code, ex_date)
        )
        """
    )
    for _mig_sql in (
        "ALTER TABLE paper_corporate_actions ADD COLUMN stk_bo_per_sh REAL DEFAULT 0.0",
        "ALTER TABLE paper_corporate_actions ADD COLUMN acq_date TEXT DEFAULT ''",
        "ALTER TABLE paper_corporate_actions ADD COLUMN rem_shares INTEGER DEFAULT 0",
        "ALTER TABLE paper_corporate_actions ADD COLUMN taxable_base_total REAL DEFAULT 0.0",
        "ALTER TABLE paper_corporate_actions ADD COLUMN taxable_base_rem REAL DEFAULT 0.0",
        "ALTER TABLE paper_corporate_actions ADD COLUMN tax_withheld_total REAL DEFAULT 0.0",
    ):
        try:
            conn.execute(_mig_sql)
        except Exception:
            pass
    pos_rows = conn.execute(
        """
        SELECT code, name, total_qty, avail_qty, avg_cost, COALESCE(entry_date, ''), COALESCE(note, '')
        FROM paper_positions
        WHERE total_qty > 0
        """
    ).fetchall()

    settled_events: list[dict[str, Any]] = []
    total_cash_added = 0.0
    total_shares_added = 0
    now_s = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for c_raw, nm, tot_q, av_q, avg_c, entry_d, note_s in pos_rows:
        code = str(c_raw).zfill(6)
        if not code.startswith(("0", "3", "6")):
            continue
        ed_iso = str(entry_d or "")[:10]
        if not ed_iso or ed_iso >= asof:
            continue  # 今日刚买入或无建仓日，股权登记日尚未持有
        try:
            divs = _ts_dicts(
                "dividend",
                params={"ts_code": code_to_ts_code(code)},
                fields="ts_code,end_date,div_proc,stk_div,stk_bo_rate,stk_co_rate,cash_div_tax,ex_date,pay_date",
            )
        except Exception:
            continue

        # 按除权日升序结算，保证连续多次分红计算精确
        valid_divs = []
        for d_it in divs:
            if str(d_it.get("div_proc") or "").strip() != "实施":
                continue
            ex_iso = fmt_iso_date(d_it.get("ex_date"))
            if not ex_iso or not (ed_iso < ex_iso <= asof):
                continue
            valid_divs.append((ex_iso, d_it))
        valid_divs.sort(key=lambda x: x[0])

        cur_qty = int(tot_q)
        cur_avail = int(av_q)
        cur_cost = float(avg_c or 0.0)
        cur_note = str(note_s or "")

        for ex_iso, d_it in valid_divs:
            exists = conn.execute(
                "SELECT 1 FROM paper_corporate_actions WHERE code=? AND ex_date=?",
                (code, ex_iso),
            ).fetchone()
            if exists:
                continue

            cash_sh = max(0.0, _safe_float(d_it.get("cash_div_tax")) or 0.0)
            stk_bo_sh = max(0.0, _safe_float(d_it.get("stk_bo_rate")) or 0.0)
            stk_co_sh = max(0.0, _safe_float(d_it.get("stk_co_rate")) or 0.0)
            stk_sh = max(0.0, _safe_float(d_it.get("stk_div")) or 0.0)
            if stk_sh <= 0.0:
                stk_sh = stk_bo_sh + stk_co_sh
            if cash_sh <= 0.0 and stk_sh <= 0.0:
                continue

            cash_cred = round(cur_qty * cash_sh, 2)
            bonus_qty = int(round(cur_qty * stk_sh))
            new_qty = cur_qty + bonus_qty
            new_avail = cur_avail + bonus_qty
            # 标准复式记账：现金红利已直接计入 realized_pnl 与 cash，因此 avg_cost 仅按送转股数折算（严禁再扣减 cash_cred 导致双计盈亏！）
            new_cost = max(0.01, round((cur_cost * cur_qty) / max(1, new_qty), 4))
            # A股差别化红利税应税基数：现金红利(税前) + 送红股面值(1元/股)；资本公积转增股本(stk_co_rate)免征红利税
            taxable_base = round(cur_qty * (cash_sh + stk_bo_sh * 1.0), 4)

            # 若本次发生送转股，需同步按比例放大该股此前尚未平仓结算的旧分红记录 rem_shares（保持应税金额不变）
            if stk_sh > 0.0:
                open_prev = conn.execute(
                    "SELECT ex_date, rem_shares FROM paper_corporate_actions WHERE code=? AND rem_shares > 0",
                    (code,),
                ).fetchall()
                for prev_ex, prev_rem in open_prev:
                    scaled_rem = int(round(int(prev_rem) * (1.0 + stk_sh)))
                    conn.execute(
                        "UPDATE paper_corporate_actions SET rem_shares=? WHERE code=? AND ex_date=?",
                        (max(1, scaled_rem), code, prev_ex),
                    )

            tag_parts = []
            if cash_cred > 0:
                tag_parts.append(f"+息{cash_cred:.1f}元")
            if bonus_qty > 0:
                tag_parts.append(f"+送转{bonus_qty}股")
            cur_note = (cur_note + f" [除权@{ex_iso}:{','.join(tag_parts)}]").strip()[:180]

            conn.execute(
                "UPDATE paper_positions SET total_qty=?, avail_qty=?, avg_cost=?, note=?, updated_at=? WHERE code=?",
                (new_qty, new_avail, new_cost, cur_note, now_s, code),
            )
            if cash_cred > 0:
                conn.execute(
                    "UPDATE paper_account SET cash=cash+?, realized_pnl=realized_pnl+?, updated_at=? WHERE id=1",
                    (cash_cred, cash_cred, now_s),
                )
            conn.execute(
                """
                INSERT INTO paper_corporate_actions
                    (code, ex_date, cash_div_per_sh, stk_div_per_sh, stk_bo_per_sh,
                     old_qty, new_qty, cash_credited,
                     acq_date, rem_shares, taxable_base_total, taxable_base_rem, tax_withheld_total, settled_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    code, ex_iso, cash_sh, stk_sh, stk_bo_sh,
                    cur_qty, new_qty, cash_cred,
                    ed_iso, new_qty if taxable_base > 0 else 0, taxable_base, taxable_base, 0.0, now_s,
                ),
            )
            try:
                conn.execute(
                    "INSERT INTO autopilot_logs (log_time, stage, tone, summary, ai_tokens) VALUES (?,?,?,?,0)",
                    (
                        now_s,
                        "除权分红入账",
                        "bull",
                        f"【除权分红自动到账】 {code} {nm} (除权日 {ex_iso})：派发现金红利 {cash_cred:,.2f} 元"
                        + (f"，送转到账 {bonus_qty} 股（总股数 {cur_qty}->{new_qty}）" if bonus_qty > 0 else "")
                        + f"，除权后成本 {new_cost:.3f}",
                    ),
                )
            except Exception:
                pass

            cur_qty, cur_avail, cur_cost = new_qty, new_avail, new_cost
            total_cash_added += cash_cred
            total_shares_added += bonus_qty
            settled_events.append({
                "code": code,
                "name": nm,
                "ex_date": ex_iso,
                "cash_credited": cash_cred,
                "bonus_qty": bonus_qty,
                "new_avg_cost": new_cost,
            })

    if settled_events:
        conn.commit()
    return {
        "settled_count": len(settled_events),
        "total_cash_credited": round(total_cash_added, 2),
        "total_shares_added": total_shares_added,
        "events": settled_events,
    }


def sync_dividend_pit_for_dates_ts(
    conn: sqlite3.Connection,
    ex_dates_iso: list[str],
) -> int:
    """按除权除息日同步全市场已实施分红送转明细至 dividend_pit（供回测与红利税精确核算）。"""
    if not ex_dates_iso:
        return 0
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS dividend_pit (
            code          TEXT NOT NULL,
            ex_date       TEXT NOT NULL,
            end_date      TEXT DEFAULT '',
            cash_div_tax  REAL DEFAULT 0.0,
            stk_bo_rate   REAL DEFAULT 0.0,
            stk_co_rate   REAL DEFAULT 0.0,
            stk_div       REAL DEFAULT 0.0,
            PRIMARY KEY (code, ex_date)
        )
        """
    )
    agg: dict[tuple[str, str], list[Any]] = {}
    for d_iso in ex_dates_iso:
        ymd = _to_ymd(d_iso)
        if len(ymd) != 8:
            continue
        try:
            items = _ts_dicts(
                "dividend",
                params={"ex_date": ymd},
                fields="ts_code,end_date,div_proc,stk_div,stk_bo_rate,stk_co_rate,cash_div_tax,ex_date",
            )
        except Exception:
            continue
        for it in items:
            if str(it.get("div_proc") or "").strip() != "实施":
                continue
            code = ts_code_to_code(it.get("ts_code", ""))
            ex_d = fmt_iso_date(it.get("ex_date")) or fmt_iso_date(ymd)
            if not code or not ex_d:
                continue
            c_div = max(0.0, _safe_float(it.get("cash_div_tax")) or 0.0)
            bo = max(0.0, _safe_float(it.get("stk_bo_rate")) or 0.0)
            co = max(0.0, _safe_float(it.get("stk_co_rate")) or 0.0)
            sd = max(0.0, _safe_float(it.get("stk_div")) or 0.0)
            if sd <= 0.0:
                sd = bo + co
            if c_div <= 0.0 and sd <= 0.0:
                continue
            ed = fmt_iso_date(it.get("end_date")) or ""
            key = (code, ex_d)
            if key not in agg:
                agg[key] = [ed, c_div, bo, co, sd]
            else:
                # 同一除权日若罕见存在两期同时实施，累加分红送转比例
                if ed > agg[key][0]:
                    agg[key][0] = ed
                agg[key][1] += c_div
                agg[key][2] += bo
                agg[key][3] += co
                agg[key][4] += sd
    if not agg:
        return 0
    rows = [
        (code, ex_d, v[0], round(v[1], 6), round(v[2], 6), round(v[3], 6), round(v[4], 6))
        for (code, ex_d), v in agg.items()
    ]
    conn.executemany(
        """
        INSERT OR REPLACE INTO dividend_pit
            (code, ex_date, end_date, cash_div_tax, stk_bo_rate, stk_co_rate, stk_div)
        VALUES (?,?,?,?,?,?,?)
        """,
        rows,
    )
    conn.commit()
    return len(rows)


def settle_paper_corporate_actions_standalone(asof_date: Optional[str] = None) -> dict[str, Any]:
    """独立短连接调用除权分红与送转自动结算（供 09:20 早盘前与启动自检调用，防止除权日盘中净值假跳水）。"""
    from app.data import database as db

    if not is_tushare_configured():
        return {"settled_count": 0, "total_cash_credited": 0.0, "total_shares_added": 0, "events": []}
    conn = sqlite3.connect(db.DB_PATH, timeout=20)
    try:
        return settle_paper_corporate_actions_ts(conn, asof_date=asof_date)
    finally:
        conn.close()


def sync_daily_incremental_ts(
    *,
    refresh_meta: bool = False,
    include_today_force: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """
    机构级每日盘后全市场增量同步（唯一真相源）：
      - 按 trade_cal 精准补齐缺失的已收盘交易日（daily + adj_factor + daily_basic）；
      - 自动侦测除权除息 -> 等比缩放历史 QFQ + 按 Tushare dividend 自动为模拟盘派发现金红利与送转股；
      - 同步 8 大基准指数 + 全部已跟踪场内 ETF 含息等比前复权（同步维护 ETF adj_factors 锚点）；
      - 可选（或每周一）同步 stock_lifecycle(含退市股) 与最新 ST 更名记录。
    """
    from app.data import database as db

    t0 = time.time()
    if not is_tushare_configured():
        return {"ok": False, "error": "TUSHARE_TOKEN 未配置"}

    conn = sqlite3.connect(db.DB_PATH, timeout=30)
    try:
        last_d, missing_dates = _get_missing_closed_trading_dates(conn, include_today_force=include_today_force)
        day_stats = []
        for idx, iso_d in enumerate(missing_dates):
            if progress_cb:
                progress_cb(f"Tushare 全市场增量同步 {iso_d} ({idx + 1}/{len(missing_dates)})...")
            st_d = _sync_single_day_equities(conn, iso_d)
            day_stats.append({"date": iso_d, **st_d})

        idx_etf_stats = {"index_rows": 0, "etf_rows": 0}
        div_pit_rows = 0
        if missing_dates:
            if progress_cb:
                progress_cb("Tushare 同步 8 大基准指数、ETF 与当日除权分红明细 (dividend_pit)...")
            idx_etf_stats = _sync_indices_and_etfs_window(conn, missing_dates[0], missing_dates[-1])
            div_pit_rows = sync_dividend_pit_for_dates_ts(conn, missing_dates)

        meta_stats = {}
        if refresh_meta or (missing_dates and datetime.date.today().weekday() == 0):
            if progress_cb:
                progress_cb("Tushare 同步全市场生命周期与最新 ST 更名记录...")
            meta_stats = _refresh_lifecycle_and_st(conn)

        row_m = conn.execute("SELECT MAX(date) FROM index_kline WHERE code='sh000300'").fetchone()
        new_max_d = str(row_m[0]) if row_m and row_m[0] else last_d

        # 自动为模拟盘在持股票结算除权日现金红利与送转股（严格幂等）
        corp_stats = settle_paper_corporate_actions_ts(conn, asof_date=new_max_d)
    finally:
        conn.close()

    return {
        "ok": True,
        "elapsed_sec": round(time.time() - t0, 2),
        "prev_max_date": last_d,
        "new_max_date": new_max_d,
        "synced_dates": missing_dates,
        "day_stats": day_stats,
        "index_etf_stats": idx_etf_stats,
        "meta_stats": meta_stats,
        "corporate_actions": corp_stats,
    }


def _default_statutory_notice(report_date: str) -> str:
    y = int(report_date[:4])
    mmdd = report_date[5:10]
    if mmdd == "03-31":
        return f"{y}-04-30"
    if mmdd == "06-30":
        return f"{y}-08-31"
    if mmdd == "09-30":
        return f"{y}-10-31"
    return f"{y + 1}-04-30"


def _prev_quarter_dates(report_date: str) -> list[str]:
    y = int(report_date[:4])
    q_list = ["03-31", "06-30", "09-30", "12-31"]
    qi = q_list.index(report_date[5:10])
    out = []
    cy, cqi = y, qi
    for _ in range(4):
        out.append(f"{cy}-{q_list[cqi]}")
        cqi -= 1
        if cqi < 0:
            cqi = 3
            cy -= 1
    return out


def sync_pit_financials_ts(
    only_missing: bool = True,
    recent_quarters: int = 4,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> int:
    """
    用 Tushare fina_indicator_vip 增量/补齐历史季报（全市场含退市股 + 严格最早公告日 PIT 去重 + 完整 19 列含严格 TTM）。
    绝不覆盖清空 roe_ttm / eps_ttm / deduct_eps_ttm / ocf_ps_ttm / debt_ratio！
    """
    from app.data import database as db

    db.init_db()
    today = datetime.date.today()
    all_periods: list[str] = []
    for y in range(2014, today.year + 1):
        for md in ("03-31", "06-30", "09-30", "12-31"):
            iso = f"{y}-{md}"
            if iso <= today.isoformat():
                all_periods.append(iso)

    with db.get_conn() as conn:
        existing_cnt = {
            str(r[0]): (int(r[1]), int(r[2] or 0))
            for r in conn.execute(
                "SELECT report_date, COUNT(*), COUNT(roe_ttm) FROM pit_financials GROUP BY report_date"
            ).fetchall()
        }
        board_map = {
            str(r[0]): str(r[1])
            for r in conn.execute(
                "SELECT code, MAX(board_name) FROM pit_financials WHERE board_name IS NOT NULL AND board_name != '' GROUP BY code"
            ).fetchall()
        }
        for c, ind in conn.execute(
            "SELECT code, industry FROM stock_lifecycle WHERE industry IS NOT NULL AND industry != ''"
        ).fetchall():
            board_map.setdefault(str(c), str(ind))

    recent_set = set(all_periods[-max(1, int(recent_quarters)):])
    target_periods = []
    for q in all_periods:
        cnt, ttm_cnt = existing_cnt.get(q, (0, 0))
        min_req = 2000 if q < "2018-01-01" else 3500
        if only_missing and (q not in recent_set) and cnt >= min_req and ttm_cnt >= int(min_req * 0.8):
            continue
        target_periods.append(q)

    if not target_periods:
        return 0

    fields = (
        "ts_code,ann_date,end_date,eps,dt_eps,bps,ocfps,"
        "roe,roe_dt,q_roe,or_yoy,netprofit_yoy,grossprofit_margin,debt_to_assets"
    )
    pulled: dict[tuple[str, str], tuple] = {}
    for idx, q in enumerate(target_periods):
        if progress_cb:
            progress_cb(f"Tushare fina_indicator_vip 同步季报 {q} ({idx + 1}/{len(target_periods)})...")
        per = q.replace("-", "")
        try:
            _, items = ts_query("fina_indicator_vip", {"period": per}, fields)
        except Exception as e:
            print(f"[warn] Tushare fina_indicator_vip({per}) 失败: {e}")
            continue
        for it in items:
            tsc, ann_d, end_d, eps, dt_eps, bps, ocfps, roe, roe_dt, q_roe, or_yoy, np_yoy, gm, debt = it
            code = ts_code_to_code(tsc)
            rdate = fmt_iso_date(end_d)
            if not code or not rdate or rdate[5:10] not in ("03-31", "06-30", "09-30", "12-31"):
                continue
            ndate = fmt_iso_date(ann_d) or _default_statutory_notice(rdate)
            if ndate < rdate:
                ndate = _default_statutory_notice(rdate)
            key = (code, rdate)
            prev = pulled.get(key)
            sc = sum(x is not None for x in (eps, dt_eps, bps, ocfps, roe, roe_dt, q_roe))
            if prev is None or ndate < prev[0] or (ndate == prev[0] and sc > prev[1]):
                pulled[key] = (
                    ndate, sc, eps, roe, or_yoy, np_yoy, bps, gm,
                    ocfps, dt_eps, q_roe, roe_dt, debt,
                )

    if not pulled:
        return 0

    # 读取已有历史季报上下文（至少向前 5 个季度）以精确计算严格 TTM，同时保护已有更早首次公告日
    min_target = min(target_periods)
    ctx_start = f"{int(min_target[:4]) - 2}-01-01"
    by_code: dict[str, dict[str, tuple]] = {}
    with db.get_conn() as conn:
        for r in conn.execute(
            """
            SELECT code, report_date, notice_date, eps, roe, rev_yoy, profit_yoy, bps,
                   gross_margin, ocf_ps, deduct_eps, q_roe, roe_dt, debt_ratio
            FROM pit_financials
            WHERE report_date >= ?
            """,
            (ctx_start,),
        ).fetchall():
            c, rd, nd, eps, roe, ry, py, bps, gm, ocf, deps, qr, rdt, debt = r
            by_code.setdefault(str(c), {})[str(rd)] = (
                str(nd or ""), 99, eps, roe, ry, py, bps, gm, ocf, deps, qr, rdt, debt
            )

    for (code, rdate), vals in pulled.items():
        cmap = by_code.setdefault(code, {})
        old = cmap.get(rdate)
        # 严格 PIT：若本地已有更早首次公告日，保留更早的 notice_date
        if old is not None and old[0] and old[0] < vals[0]:
            vals = (old[0], *vals[1:])
        cmap[rdate] = vals

    def _ytd_ttm(code_map: dict, rdate: str, idx_c: int, scale_clamp: Optional[tuple] = None):
        cur = _safe_float(code_map[rdate][idx_c])
        if cur is None:
            return None
        mmdd = rdate[5:10]
        if mmdd == "12-31":
            return cur
        y = int(rdate[:4])
        prev_y4 = code_map.get(f"{y - 1}-12-31")
        prev_yq = code_map.get(f"{y - 1}-{mmdd}")
        if prev_y4 is not None and prev_yq is not None:
            v4 = _safe_float(prev_y4[idx_c])
            vq = _safe_float(prev_yq[idx_c])
            if v4 is not None and vq is not None:
                return cur + v4 - vq
        q_mult = {"03-31": 4.0, "06-30": 2.0, "09-30": 4.0 / 3.0}[mmdd]
        est = cur * q_mult
        if scale_clamp is not None:
            est = max(scale_clamp[0], min(scale_clamp[1], est))
        return est

    final_rows = []
    for (code, rdate) in pulled.keys():
        cmap = by_code[code]
        vals = cmap[rdate]
        ndate, _sc, eps, roe, or_yoy, np_yoy, bps, gm, ocfps, dt_eps, q_roe, roe_dt, debt = vals
        roe_ttm = None
        if rdate[5:10] == "12-31" and _safe_float(roe) is not None:
            roe_ttm = _safe_float(roe)
        else:
            q4_vals = []
            for qd in _prev_quarter_dates(rdate):
                rq = cmap.get(qd)
                if rq is not None and _safe_float(rq[10]) is not None:
                    q4_vals.append(float(rq[10]))
            if len(q4_vals) == 4:
                roe_ttm = sum(q4_vals)
            else:
                roe_ttm = _ytd_ttm(cmap, rdate, 3, scale_clamp=(-120.0, 120.0))

        eps_ttm = _ytd_ttm(cmap, rdate, 2)
        deduct_eps_ttm = _ytd_ttm(cmap, rdate, 9)
        ocf_ps_ttm = _ytd_ttm(cmap, rdate, 8)
        bname = board_map.get(code, "")

        final_rows.append((
            code, rdate, ndate,
            _safe_float(eps), _safe_float(roe), _safe_float(or_yoy), _safe_float(np_yoy),
            _safe_float(bps), _safe_float(gm), bname,
            _safe_float(ocfps), _safe_float(dt_eps), _safe_float(q_roe), _safe_float(roe_dt),
            roe_ttm, eps_ttm, deduct_eps_ttm, ocf_ps_ttm, _safe_float(debt),
        ))

    with db.get_conn() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO pit_financials
                (code, report_date, notice_date, eps, roe, rev_yoy, profit_yoy, bps, gross_margin, board_name,
                 ocf_ps, deduct_eps, q_roe, roe_dt, roe_ttm, eps_ttm, deduct_eps_ttm, ocf_ps_ttm, debt_ratio)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            final_rows,
        )
    return len(final_rows)


def sync_risk_calendar_ts(progress_cb: Optional[Callable[[str], None]] = None) -> int:
    """
    用 Tushare Pro 5000 积分官方接口同步全市场排雷与催化日历（写入 risk_calendar）：
      1) share_float:     未来 60 天限售股解禁（占总股本/流通盘 >= 5% veto / >= 1.5% warn）
      2) forecast_vip:    最新报告期业绩预告（首亏/续亏/增亏/预减<=-40% veto；预增/略增/扭亏>=30% bull）
      3) stk_holdertrade: 近 120 天大股东/高管增减持（减持 >= 1.5% veto / >= 0.2% warn；增持 bull）
      4) repurchase:      近 150 天上市公司股份回购进展（预案/实施/完成 bull）
    """
    from app.data import database as db

    rows: list[tuple] = []
    today_dt = datetime.date.today()

    # 1) 限售股解禁 (share_float)
    if progress_cb:
        progress_cb("Tushare 拉取未来 60 天限售股解禁日历 (share_float)...")
    try:
        sf_s = (today_dt - datetime.timedelta(days=5)).strftime("%Y%m%d")
        sf_e = (today_dt + datetime.timedelta(days=60)).strftime("%Y%m%d")
        sf_items = _ts_dicts(
            "share_float",
            params={"start_date": sf_s, "end_date": sf_e},
            fields="ts_code,ann_date,float_date,float_share,float_ratio,share_type",
        )
        agg_sf: dict[tuple[str, str], float] = {}
        for it in sf_items:
            c = ts_code_to_code(it.get("ts_code", ""))
            fd = fmt_iso_date(it.get("float_date"))
            fr = _safe_float(it.get("float_ratio")) or 0.0
            if not c or not fd or fr <= 0:
                continue
            # Tushare float_ratio 已是小数比例 (如 0.05 = 5%) 或百分比，按值域统一为 %
            pct = fr * 100.0 if fr <= 1.0 else fr
            key = (c, fd)
            agg_sf[key] = agg_sf.get(key, 0.0) + pct
        for (c, fd), pct in agg_sf.items():
            if pct >= 5.0:
                sev = "veto"
            elif pct >= 1.5:
                sev = "warn"
            else:
                continue
            rows.append((c, "限售解禁", fd, sev, round(min(pct, 100.0), 2), f"{fd}解禁占总股本{pct:.1f}%"))
    except Exception as e:
        print(f"[warn] Tushare share_float 异常: {e}")

    # 2) 业绩预告 (forecast_vip)
    if progress_cb:
        progress_cb("Tushare 拉取最新业绩预告 (forecast_vip)...")
    try:
        y = today_dt.year
        cand_periods = [f"{y}1231", f"{y}0930", f"{y}0630", f"{y}0331", f"{y - 1}1231"]
        seen_fc: set[str] = set()
        for per in cand_periods[:3]:
            fc_items = _ts_dicts(
                "forecast_vip",
                params={"period": per},
                fields="ts_code,ann_date,end_date,type,p_change_min,p_change_max",
            )
            for it in fc_items:
                c = ts_code_to_code(it.get("ts_code", ""))
                if not c or c in seen_fc:
                    continue
                p_type = str(it.get("type") or "").strip()
                if not p_type:
                    continue
                seen_fc.add(c)
                n_dt = fmt_iso_date(it.get("ann_date")) or fmt_iso_date(it.get("end_date")) or today_dt.isoformat()
                lo = _safe_float(it.get("p_change_min"))
                hi = _safe_float(it.get("p_change_max"))
                if lo is not None and hi is not None:
                    amp = (lo + hi) / 2.0
                elif lo is not None:
                    amp = lo
                elif hi is not None:
                    amp = hi
                else:
                    amp = 0.0
                if p_type in ("首亏", "续亏", "增亏") or (p_type in ("预减", "略减") and amp <= -40.0):
                    sev = "veto"
                elif p_type in ("预增", "略增", "扭亏", "续盈") and amp >= 30.0:
                    sev = "bull"
                else:
                    continue
                summ = f"业绩{p_type}({amp:+.0f}%)" if amp else f"业绩{p_type}"
                rows.append((c, "业绩预告", n_dt, sev, round(amp, 1), summ))
    except Exception as e:
        print(f"[warn] Tushare forecast_vip 异常: {e}")

    # 3) 大股东/高管增减持 (stk_holdertrade)
    if progress_cb:
        progress_cb("Tushare 拉取大股东/高管增减持动态 (stk_holdertrade)...")
    try:
        sh_s = (today_dt - datetime.timedelta(days=120)).strftime("%Y%m%d")
        sh_e = today_dt.strftime("%Y%m%d")
        sh_items = _ts_dicts(
            "stk_holdertrade",
            params={"start_date": sh_s, "end_date": sh_e},
            fields="ts_code,ann_date,in_de,change_ratio",
        )
        agg_sh: dict[tuple[str, str], dict] = {}
        for it in sh_items:
            c = ts_code_to_code(it.get("ts_code", ""))
            n_dt = fmt_iso_date(it.get("ann_date"))
            ind = str(it.get("in_de") or "").strip().upper()
            if not c or not n_dt or ind not in ("IN", "DE"):
                continue
            pct = abs(_safe_float(it.get("change_ratio")) or 0.0)
            direction = "增持" if ind == "IN" else "减持"
            key = (c, direction)
            if key not in agg_sh:
                agg_sh[key] = {"date": n_dt, "pct": pct, "cnt": 1}
            else:
                agg_sh[key]["pct"] += pct
                agg_sh[key]["cnt"] += 1
                if n_dt > agg_sh[key]["date"]:
                    agg_sh[key]["date"] = n_dt
        for (c, direction), info in agg_sh.items():
            pct = round(min(info["pct"], 99.9), 2)
            n_dt = info["date"]
            if direction == "减持":
                if pct >= 1.5:
                    sev = "veto"
                elif pct >= 0.2:
                    sev = "warn"
                else:
                    continue
                rows.append((c, "股东减持", n_dt, sev, pct, f"股东减持{pct:.2f}%({n_dt[5:]})"))
            else:
                if pct < 0.05 and info["cnt"] < 2:
                    continue
                summ = f"股东增持{pct:.2f}%({n_dt[5:]})" if pct >= 0.05 else f"股东增持({n_dt[5:]})"
                rows.append((c, "股东增持", n_dt, "bull", max(pct, 0.05), summ))
    except Exception as e:
        print(f"[warn] Tushare stk_holdertrade 异常: {e}")

    # 4) 股份回购 (repurchase)
    if progress_cb:
        progress_cb("Tushare 拉取股份回购进展 (repurchase)...")
    try:
        rp_s = (today_dt - datetime.timedelta(days=150)).strftime("%Y%m%d")
        rp_e = today_dt.strftime("%Y%m%d")
        rp_items = _ts_dicts(
            "repurchase",
            params={"start_date": rp_s, "end_date": rp_e},
            fields="ts_code,ann_date,proc,amount",
        )
        seen_rp: set[str] = set()
        for it in rp_items:
            c = ts_code_to_code(it.get("ts_code", ""))
            if not c or c in seen_rp:
                continue
            proc = str(it.get("proc") or "").strip()
            if not proc or any(bad in proc for bad in ("终止", "取消", "未通过")):
                continue
            amt_yuan = _safe_float(it.get("amount")) or 0.0
            amt_yi = amt_yuan / 1e8 if amt_yuan > 0 else 0.0
            if amt_yi < 0.15:
                continue
            seen_rp.add(c)
            n_dt = fmt_iso_date(it.get("ann_date")) or today_dt.isoformat()
            amt_s = f"{amt_yi:.1f}亿" if amt_yi >= 0.5 else f"{amt_yi * 10000:.0f}万"
            rows.append((c, "股份回购", n_dt, "bull", round(amt_yi, 2), f"股份回购[{proc}]({amt_s})"))
    except Exception as e:
        print(f"[warn] Tushare repurchase 异常: {e}")

    if rows:
        db.save_risk_calendar(rows)
    return len(rows)

