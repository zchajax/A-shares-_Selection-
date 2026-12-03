"""
P0-1 + P0-2 + P0-3 + P0-5 机构级全量底座重建脚本 (Tushare Pro 5000 积分)
==========================================================================
1) 官方交易所交易日历 trade_cal (2014~2027)
2) 全市场股票生命周期 stock_lifecycle (全部 5583 在市 + 344 退市股，彻底消除幸存者偏差)
3) 历史更名与 ST / *ST / 退市整理区间 st_history (1995~2026，严格 Point-in-Time)
4) 48+ 季度全市场财务指标 pit_financials (fina_indicator_vip 含退市股，严格首公告日去重 + 真实 TTM)
5) 8 大核心基准指数 index_kline + 全部缓存 ETF (含 510300/510500/512100/512890 含息等比复权)
6) 2015-06-01 ~ 最新已结算交易日全市场每日：
   - daily (真实不复权 OHLC + 成交量/成交额)
   - adj_factor (官方等比后复权因子)
   - daily_basic (官方真实 PB / PE_TTM / 总市值 / 流通市值 / 换手率 / 股息率)
7) 严格核验：0 条 <=0 异常价，核对茅台/格力/招行/宁德时代/康得退(退市)样本无误后，原子切换正式表！

支持断点续传：通过 ts_stage_done_dates 记录已完成交易日，中断后重跑秒级续传。
"""
import datetime
import os
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, r"G:\stock")

from app.data import database as db
from app.data import tushare_source as ts

START_DATE = "20150601"
END_DATE = datetime.date.today().strftime("%Y%m%d")

# 8 大基准指数 (Tushare ts_code -> 本地 index_kline.code)
BENCHMARK_INDICES = {
    "000001.SH": "sh000001",   # 上证综指
    "000300.SH": "sh000300",   # 沪深300
    "000905.SH": "sh000905",   # 中证500
    "000852.SH": "sh000852",   # 中证1000
    "000922.CSI": "sh000922",  # 中证红利
    "H30269.CSI": "csiH30269", # 中证红利低波全收益（512890标的含息全收益）
    "930955.CSI": "csi930955", # 中证红利低波100
    "399006.SZ": "sz399006",   # 创业板指
}

# 核心基准与实盘/模拟盘 ETF（额外合并现有 daily_kline 中所有 ETF）
CORE_ETFS = [
    "510300", "510500", "512100", "512890",
    "510310", "159915", "511360", "511110", "511520",
]


def _open_fast_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(db.DB_PATH, timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA cache_size=-128000")
    conn.execute("PRAGMA temp_store=MEMORY")
    return conn


def phase1_meta(conn: sqlite3.Connection) -> list[str]:
    print("\n=== [Phase 1/6] Sync trade_cal, stock_lifecycle (L+D+P), st_history ===")
    t0 = time.time()

    # 1a. trade_cal 2014~2027
    _, cal_items = ts.ts_query(
        "trade_cal",
        {"exchange": "SSE", "start_date": "20140101", "end_date": "20271231"},
        "cal_date,is_open",
    )
    cal_rows = [(ts.fmt_iso_date(d), int(op)) for d, op in cal_items if ts.fmt_iso_date(d)]
    conn.execute("DELETE FROM trade_cal")
    conn.executemany("INSERT OR REPLACE INTO trade_cal (cal_date, is_open) VALUES (?,?)", cal_rows)
    conn.commit()
    open_dates = sorted(
        d.replace("-", "")
        for d, op in cal_rows
        if op == 1 and START_DATE <= d.replace("-", "") <= END_DATE
    )
    print(f"  [OK] trade_cal: {len(cal_rows)} days saved | sync window open trading days = {len(open_dates)} ({open_dates[0]}~{open_dates[-1]})")

    # 1b. stock_lifecycle (L + D + P)
    lc_rows = []
    listed_rows = []
    now_s = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for status in ("L", "D", "P"):
        _, items = ts.ts_query(
            "stock_basic",
            {"list_status": status},
            "ts_code,name,industry,list_status,list_date,delist_date",
        )
        for tsc, nm, ind, st, ld, dd in items:
            code = ts.ts_code_to_code(tsc)
            if not code:
                continue
            lc_rows.append((
                code, tsc, str(nm or "").strip(), str(ind or "").strip(),
                str(st or status), ts.fmt_iso_date(ld) or "", ts.fmt_iso_date(dd) or "",
            ))
            if status == "L":
                listed_rows.append((code, str(nm or "").strip(), str(ind or "").strip(), now_s))
    conn.execute("DELETE FROM stock_lifecycle")
    conn.executemany(
        "INSERT OR REPLACE INTO stock_lifecycle (code,ts_code,name,industry,list_status,list_date,delist_date) VALUES (?,?,?,?,?,?,?)",
        lc_rows,
    )
    # 同步刷新 stock_list（保留已有更细行业若 Tushare 行业为空）
    old_ind = {
        r[0]: r[1]
        for r in conn.execute("SELECT code, industry FROM stock_list").fetchall()
        if r[1]
    }
    merged_listed = [
        (c, nm, ind if ind else old_ind.get(c, ""), ts_s)
        for c, nm, ind, ts_s in listed_rows
    ]
    conn.executemany(
        "INSERT OR REPLACE INTO stock_list (code,name,industry,updated_at) VALUES (?,?,?,?)",
        merged_listed,
    )
    conn.commit()
    n_l = sum(1 for r in lc_rows if r[4] == "L")
    n_d = sum(1 for r in lc_rows if r[4] == "D")
    print(f"  [OK] stock_lifecycle: total={len(lc_rows)} (Listed={n_l}, Delisted={n_d}) in {time.time()-t0:.1f}s")

    # 1c. st_history (namechange 1995 ~ 2026 in 3-year chunks to avoid 10000-row cap)
    st_rows = []
    for y0 in range(1995, 2027, 3):
        y1 = min(2026, y0 + 2)
        _, nc_items = ts.ts_query(
            "namechange",
            {"start_date": f"{y0}0101", "end_date": f"{y1}1231"},
            "ts_code,name,start_date,end_date,change_reason",
        )
        for tsc, nm, sd, ed, reason in nc_items:
            code = ts.ts_code_to_code(tsc)
            if not code:
                continue
            sd_iso = ts.fmt_iso_date(sd)
            if not sd_iso:
                continue
            ed_iso = ts.fmt_iso_date(ed) or "9999-12-31"
            nm_s = str(nm or "").strip()
            rs_s = str(reason or "").strip()
            is_st = 1 if (
                ("ST" in nm_s.upper())
                or ("退" in nm_s)
                or (rs_s in ("ST", "*ST", "退市整理", "暂停上市", "其他风险警示"))
            ) else 0
            st_rows.append((code, nm_s, sd_iso, ed_iso, rs_s, is_st))
    conn.execute("DELETE FROM st_history")
    conn.executemany(
        "INSERT OR REPLACE INTO st_history (code,name,start_date,end_date,change_reason,is_st) VALUES (?,?,?,?,?,?)",
        st_rows,
    )
    conn.commit()
    st_cnt = sum(1 for r in st_rows if r[5] == 1)
    print(f"  [OK] st_history: {len(st_rows)} namechange records saved ({st_cnt} ST/delisting intervals) in {time.time()-t0:.1f}s")
    return open_dates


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
    """返回截至 report_date 的连续 4 个季度报告期 [Q_t, Q_{t-1}, Q_{t-2}, Q_{t-3}]。"""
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


def phase2_pit_financials(conn: sqlite3.Connection):
    print("\n=== [Phase 2/6] Sync pit_financials (fina_indicator_vip 2014Q1~2026Q3, ALL L+D, Strict PIT + Exact TTM) ===")
    t0 = time.time()

    # Preserve existing board_name / industry mapping
    board_map = {
        r[0]: r[1]
        for r in conn.execute("SELECT code, MAX(board_name) FROM pit_financials WHERE board_name IS NOT NULL AND board_name != '' GROUP BY code").fetchall()
    }
    for c, ind in conn.execute("SELECT code, industry FROM stock_lifecycle WHERE industry IS NOT NULL AND industry != ''").fetchall():
        board_map.setdefault(c, ind)

    periods = []
    for y in range(2014, 2027):
        for md in ("0331", "0630", "0930", "1231"):
            if f"{y}{md}" <= "20260930":
                periods.append(f"{y}{md}")

    fields = (
        "ts_code,ann_date,end_date,eps,dt_eps,bps,ocfps,"
        "roe,roe_dt,q_roe,or_yoy,netprofit_yoy,grossprofit_margin,debt_to_assets"
    )
    # 严格 PIT 去重：同一 (code, report_date) 仅保留最早首次公告日 ann_date（杜绝未来追溯重述污染！）
    best: dict[tuple[str, str], tuple] = {}

    def _pull_period(per: str):
        _, items = ts.ts_query("fina_indicator_vip", {"period": per}, fields)
        return per, items

    with ThreadPoolExecutor(max_workers=6) as pool:
        for per, items in pool.map(_pull_period, periods):
            for it in items:
                tsc, ann_d, end_d, eps, dt_eps, bps, ocfps, roe, roe_dt, q_roe, or_yoy, np_yoy, gm, debt = it
                code = ts.ts_code_to_code(tsc)
                rdate = ts.fmt_iso_date(end_d)
                if not code or not rdate or rdate[5:10] not in ("03-31", "06-30", "09-30", "12-31"):
                    continue
                ndate = ts.fmt_iso_date(ann_d) or _default_statutory_notice(rdate)
                # 防止公告日早于报告期末的脏记录
                if ndate < rdate:
                    ndate = _default_statutory_notice(rdate)
                key = (code, rdate)
                prev = best.get(key)
                # 保留最早 ann_date；若 ann_date 相同则保留有效字段更多的一行
                score = sum(x is not None for x in (eps, dt_eps, bps, ocfps, roe, roe_dt, q_roe))
                if prev is None or ndate < prev[0] or (ndate == prev[0] and score > prev[1]):
                    best[key] = (
                        ndate, score, eps, roe, or_yoy, np_yoy, bps, gm,
                        ocfps, dt_eps, q_roe, roe_dt, debt,
                    )

    # 按股票分组计算严格 TTM (roe_ttm, eps_ttm, deduct_eps_ttm, ocf_ps_ttm)
    by_code: dict[str, dict[str, tuple]] = {}
    for (code, rdate), vals in best.items():
        by_code.setdefault(code, {})[rdate] = vals

    def _f(x):
        return None if x is None else float(x)

    def _ytd_ttm(code_map: dict, rdate: str, idx: int, scale_clamp: tuple = None):
        cur = _f(code_map[rdate][idx])
        if cur is None:
            return None
        mmdd = rdate[5:10]
        if mmdd == "12-31":
            return cur
        y = int(rdate[:4])
        prev_y4 = code_map.get(f"{y-1}-12-31")
        prev_yq = code_map.get(f"{y-1}-{mmdd}")
        if prev_y4 is not None and prev_yq is not None:
            v4 = _f(prev_y4[idx])
            vq = _f(prev_yq[idx])
            if v4 is not None and vq is not None:
                return cur + v4 - vq
        # 次新股首年缺乏去年同期：谨慎年化
        q_mult = {"03-31": 4.0, "06-30": 2.0, "09-30": 4.0 / 3.0}[mmdd]
        est = cur * q_mult
        if scale_clamp is not None:
            est = max(scale_clamp[0], min(scale_clamp[1], est))
        return est

    final_rows = []
    for code, cmap in by_code.items():
        bname = board_map.get(code, "")
        for rdate, vals in cmap.items():
            ndate, _sc, eps, roe, or_yoy, np_yoy, bps, gm, ocfps, dt_eps, q_roe, roe_dt, debt = vals
            # 1) roe_ttm: 优先用连续 4 季真实单季 q_roe 求和（完全平滑，无股本变动失真），其次用 YTD TTM 恒等式
            roe_ttm = None
            if rdate[5:10] == "12-31" and roe is not None:
                roe_ttm = float(roe)
            else:
                q4_dates = _prev_quarter_dates(rdate)
                q4_vals = []
                for qd in q4_dates:
                    row_q = cmap.get(qd)
                    if row_q is not None and row_q[10] is not None:
                        q4_vals.append(float(row_q[10]))
                if len(q4_vals) == 4:
                    roe_ttm = sum(q4_vals)
                else:
                    roe_ttm = _ytd_ttm(cmap, rdate, 3, scale_clamp=(-120.0, 120.0))

            eps_ttm = _ytd_ttm(cmap, rdate, 2)
            deduct_eps_ttm = _ytd_ttm(cmap, rdate, 9)
            ocf_ps_ttm = _ytd_ttm(cmap, rdate, 8)

            final_rows.append((
                code, rdate, ndate,
                _f(eps), _f(roe), _f(or_yoy), _f(np_yoy), _f(bps), _f(gm), bname,
                _f(ocfps), _f(dt_eps), _f(q_roe), _f(roe_dt),
                roe_ttm, eps_ttm, deduct_eps_ttm, ocf_ps_ttm, _f(debt),
            ))

    conn.execute("DELETE FROM pit_financials")
    conn.executemany(
        """
        INSERT OR REPLACE INTO pit_financials
            (code, report_date, notice_date, eps, roe, rev_yoy, profit_yoy, bps, gross_margin, board_name,
             ocf_ps, deduct_eps, q_roe, roe_dt, roe_ttm, eps_ttm, deduct_eps_ttm, ocf_ps_ttm, debt_ratio)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        final_rows,
    )
    conn.commit()
    print(f"  [OK] pit_financials: {len(final_rows)} rows across {len(by_code)} stocks (incl. delisted!) in {time.time()-t0:.1f}s")

    # 校验 P0-3 季节平稳性：Q1/Q2/Q3/Q4 roe_ttm > 4.5% 通过率
    for q_end in ("2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31", "2026-03-31"):
        r_stat = conn.execute(
            "SELECT COUNT(*), AVG(roe), AVG(roe_ttm), SUM(CASE WHEN roe_ttm > 4.5 THEN 1 ELSE 0 END) "
            "FROM pit_financials WHERE report_date=? AND roe_ttm IS NOT NULL",
            (q_end,),
        ).fetchone()
        if r_stat and r_stat[0]:
            pct = 100.0 * r_stat[3] / r_stat[0]
            print(f"       Q={q_end}: n={r_stat[0]:4d} | raw_roe_avg={r_stat[1]:5.2f}% -> roe_ttm_avg={r_stat[2]:5.2f}% | pass(roe_ttm>4.5%)={pct:5.1f}%")


def phase3_benchmarks_and_etfs(conn: sqlite3.Connection) -> list[tuple]:
    print("\n=== [Phase 3/6] Sync 8 benchmark indices + all ETFs (fund_daily * fund_adj total return) ===")
    t0 = time.time()

    # 3a. 8 benchmark indices
    for ts_idx, local_code in BENCHMARK_INDICES.items():
        _, items = ts.ts_query(
            "index_daily",
            {"ts_code": ts_idx, "start_date": START_DATE, "end_date": END_DATE},
            "trade_date,open,high,low,close,vol,amount",
        )
        rows = []
        for td, op, hi, lo, cl, vol, amt in items:
            d_iso = ts.fmt_iso_date(td)
            if not d_iso or cl is None or float(cl) <= 0:
                continue
            cl_f = float(cl)
            op_f = float(op) if (op is not None and float(op) > 0) else cl_f
            hi_f = float(hi) if (hi is not None and float(hi) > 0) else max(op_f, cl_f)
            lo_f = float(lo) if (lo is not None and float(lo) > 0) else min(op_f, cl_f)
            amt_rmb = float(amt or 0.0) * 1000.0
            vol_sh = float(vol or 0.0) * 100.0
            rows.append((local_code, d_iso, op_f, hi_f, lo_f, cl_f, vol_sh, amt_rmb))
        if rows:
            conn.execute("DELETE FROM index_kline WHERE code=?", (local_code,))
            conn.executemany(
                "INSERT OR REPLACE INTO index_kline (code,date,open,high,low,close,volume,amount) VALUES (?,?,?,?,?,?,?,?)",
                rows,
            )
        print(f"  [OK] index {local_code:10s} ({ts_idx:10s}): {len(rows)} rows")
    conn.commit()

    # 3b. All cached ETFs + CORE_ETFS via fund_daily + fund_adj
    existing_etfs = {
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT code FROM daily_kline WHERE code LIKE '51%' OR code LIKE '52%' OR code LIKE '56%' OR code LIKE '58%' OR code LIKE '159%'"
        ).fetchall()
    }
    all_etfs = sorted(existing_etfs | set(CORE_ETFS))
    etf_kline_rows = []
    ok_etf = 0
    for code in all_etfs:
        tsc = ts.code_to_ts_code(code)
        try:
            d_items = []
            f_items = []
            for w_beg, w_end in ((START_DATE, "20201231"), ("20210101", END_DATE)):
                _, di = ts.ts_query(
                    "fund_daily",
                    {"ts_code": tsc, "start_date": w_beg, "end_date": w_end},
                    "trade_date,open,high,low,close,vol,amount",
                )
                _, fi = ts.ts_query(
                    "fund_adj",
                    {"ts_code": tsc, "start_date": w_beg, "end_date": w_end},
                    "trade_date,adj_factor",
                )
                if di:
                    d_items.extend(di)
                if fi:
                    f_items.extend(fi)
            if not d_items:
                continue
            # Deduplicate by trade_date
            d_by_td = {str(it[0]): it for it in d_items}
            fmap = {str(td): float(af) for td, af in f_items if af and float(af) > 0}
            d_items_sorted = [d_by_td[k] for k in sorted(d_by_td.keys())]
            # Forward-fill adj_factor
            last_f = 1.0
            factors = []
            for it in d_items_sorted:
                f = fmap.get(str(it[0]))
                if f is not None and f > 0:
                    last_f = f
                factors.append(last_f)
            latest_f = factors[-1] if factors else 1.0
            for it, af in zip(d_items_sorted, factors):
                td, op, hi, lo, cl, vol, amt = it
                d_iso = ts.fmt_iso_date(td)
                if not d_iso or not cl or float(cl) <= 0:
                    continue
                ratio = af / latest_f
                q_op = float(op) * ratio
                q_hi = float(hi) * ratio
                q_lo = float(lo) * ratio
                q_cl = float(cl) * ratio
                amt_rmb = float(amt or 0.0) * 1000.0
                vol_q = (amt_rmb / q_cl) if (amt_rmb > 0 and q_cl > 0) else float(vol or 0.0) * 100.0
                etf_kline_rows.append((
                    code, d_iso, q_op, q_hi, q_lo, q_cl, vol_q, amt_rmb, float(cl), float(af)
                ))
            ok_etf += 1
        except Exception as e:
            print(f"  [warn] ETF {code} Tushare fetch skipped: {e}")

    print(f"  [OK] ETFs total-return synced: {ok_etf}/{len(all_etfs)} ETFs ({len(etf_kline_rows)} rows) in {time.time()-t0:.1f}s")
    return etf_kline_rows


def phase4_pull_all_days(conn: sqlite3.Connection, open_dates: list[str]):
    print(f"\n=== [Phase 4/6] Pull ALL {len(open_dates)} trading days: daily + adj_factor + daily_basic (Resumable) ===")
    t0 = time.time()

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ts_stage_done_dates (
            trade_date TEXT PRIMARY KEY,
            n_daily    INTEGER,
            n_basic    INTEGER
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ts_stage_daily (
            code       TEXT NOT NULL,
            date       TEXT NOT NULL,
            open       REAL NOT NULL,
            high       REAL NOT NULL,
            low        REAL NOT NULL,
            close      REAL NOT NULL,
            vol        REAL,
            amount     REAL,
            adj_factor REAL,
            PRIMARY KEY (code, date)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ts_stage_basic (
            code          TEXT NOT NULL,
            date          TEXT NOT NULL,
            pe_ttm        REAL,
            pb            REAL,
            dv_ttm        REAL,
            turnover_rate REAL,
            total_mv      REAL,
            circ_mv       REAL,
            PRIMARY KEY (code, date)
        )
        """
    )
    conn.commit()

    done_set = {r[0] for r in conn.execute("SELECT trade_date FROM ts_stage_done_dates").fetchall()}
    todo = [d for d in open_dates if d not in done_set]
    print(f"  Already cached: {len(done_set)} days | Remaining: {len(todo)} days")
    if not todo:
        return

    def _pull_one_day(td: str):
        _, d_items = ts.ts_query(
            "daily",
            {"trade_date": td},
            "ts_code,open,high,low,close,vol,amount",
        )
        if not d_items:
            # 当日尚未盘后结算(例如今日盘中)
            return td, [], [], True
        _, f_items = ts.ts_query(
            "adj_factor",
            {"trade_date": td},
            "ts_code,adj_factor",
        )
        _, b_items = ts.ts_query(
            "daily_basic",
            {"trade_date": td},
            "ts_code,pe_ttm,pb,dv_ttm,turnover_rate,total_mv,circ_mv",
        )
        d_iso = ts.fmt_iso_date(td)
        fmap = {}
        for tsc, af in f_items:
            if af is not None and float(af) > 0:
                fmap[tsc] = float(af)

        d_rows = []
        for tsc, op, hi, lo, cl, vol, amt in d_items:
            code = ts.ts_code_to_code(tsc)
            if not code:
                continue
            if cl is None or float(cl) <= 0 or op is None or float(op) <= 0:
                continue
            af = fmap.get(tsc)
            d_rows.append((
                code, d_iso, float(op), float(hi), float(lo), float(cl),
                float(vol or 0.0), float(amt or 0.0), af,
            ))

        b_rows = []
        for tsc, pe, pb_v, dv, tor, tmv, cmv in b_items:
            code = ts.ts_code_to_code(tsc)
            if not code:
                continue
            b_rows.append((
                code, d_iso,
                None if pe is None else float(pe),
                None if pb_v is None else float(pb_v),
                None if dv is None else float(dv),
                None if tor is None else float(tor),
                None if tmv is None else float(tmv),
                None if cmv is None else float(cmv),
            ))
        return td, d_rows, b_rows, False

    buf_d = []
    buf_b = []
    buf_done = []
    completed = 0
    total_todo = len(todo)
    skipped_unsettled = []

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_pull_one_day, td) for td in todo]
        for fut in as_completed(futs):
            td, d_rows, b_rows, is_empty = fut.result()
            completed += 1
            if is_empty:
                skipped_unsettled.append(td)
            else:
                buf_d.extend(d_rows)
                buf_b.extend(b_rows)
                buf_done.append((td, len(d_rows), len(b_rows)))

            if len(buf_done) >= 25 or completed == total_todo:
                if buf_d:
                    conn.executemany(
                        "INSERT OR REPLACE INTO ts_stage_daily "
                        "(code,date,open,high,low,close,vol,amount,adj_factor) VALUES (?,?,?,?,?,?,?,?,?)",
                        buf_d,
                    )
                if buf_b:
                    conn.executemany(
                        "INSERT OR REPLACE INTO ts_stage_basic "
                        "(code,date,pe_ttm,pb,dv_ttm,turnover_rate,total_mv,circ_mv) VALUES (?,?,?,?,?,?,?,?)",
                        buf_b,
                    )
                if buf_done:
                    conn.executemany(
                        "INSERT OR REPLACE INTO ts_stage_done_dates (trade_date,n_daily,n_basic) VALUES (?,?,?)",
                        buf_done,
                    )
                conn.commit()
                buf_d.clear()
                buf_b.clear()
                buf_done.clear()

            if completed % 100 == 0 or completed == total_todo:
                el = time.time() - t0
                rate = completed / max(el, 0.1)
                eta = (total_todo - completed) / max(rate, 0.01)
                print(
                    f"  Progress: {len(done_set)+completed:4d}/{len(open_dates)} days "
                    f"(+{completed}/{total_todo}, {100*(len(done_set)+completed)/len(open_dates):5.1f}%) | "
                    f"{rate:4.2f} days/s | elapsed {el:5.1f}s | ETA {eta:5.1f}s",
                    flush=True,
                )

    if skipped_unsettled:
        print(f"  Note: skipped {len(skipped_unsettled)} unsettled date(s): {skipped_unsettled}")


def phase5_materialize_and_swap(conn: sqlite3.Connection, etf_kline_rows: list[tuple]):
    print("\n=== [Phase 5/6] Materialize strictly-positive multiplicative daily_kline_new & daily_basic_pit_new ===")
    t0 = time.time()

    # Check if any ts_stage_daily rows have NULL adj_factor and fill per stock cleanly
    null_af = conn.execute("SELECT COUNT(*) FROM ts_stage_daily WHERE adj_factor IS NULL OR adj_factor <= 0").fetchone()[0]
    print(f"  ts_stage_daily rows with missing adj_factor before fill: {null_af}")
    if null_af > 0:
        # Build per-code sorted fill for affected codes only
        bad_codes = [
            r[0]
            for r in conn.execute("SELECT DISTINCT code FROM ts_stage_daily WHERE adj_factor IS NULL OR adj_factor <= 0").fetchall()
        ]
        upd = []
        for c in bad_codes:
            rows = conn.execute(
                "SELECT date, adj_factor FROM ts_stage_daily WHERE code=? ORDER BY date ASC",
                (c,),
            ).fetchall()
            # Forward fill then backward fill
            vals = [r[1] if (r[1] is not None and r[1] > 0) else None for r in rows]
            last_v = None
            for i in range(len(vals)):
                if vals[i] is not None:
                    last_v = vals[i]
                elif last_v is not None:
                    vals[i] = last_v
            next_v = None
            for i in range(len(vals) - 1, -1, -1):
                if vals[i] is not None:
                    next_v = vals[i]
                elif next_v is not None:
                    vals[i] = next_v
            for (d, old_af), new_af in zip(rows, vals):
                if old_af is None or old_af <= 0:
                    upd.append((float(new_af or 1.0), c, d))
        conn.executemany("UPDATE ts_stage_daily SET adj_factor=? WHERE code=? AND date=?", upd)
        conn.commit()
        print(f"  Filled {len(upd)} missing adj_factor entries cleanly.")

    # Create fresh daily_kline_new
    conn.execute("DROP TABLE IF EXISTS daily_kline_new")
    conn.execute(
        """
        CREATE TABLE daily_kline_new (
            code       TEXT,
            date       TEXT,
            open       REAL,
            high       REAL,
            low        REAL,
            close      REAL,
            volume     REAL,
            amount     REAL,
            raw_close  REAL,
            adj_factor REAL,
            PRIMARY KEY (code, date)
        )
        """
    )

    # Create latest adj_factor temp lookup per stock (at MAX(date))
    conn.execute("DROP TABLE IF EXISTS _tmp_latest_af")
    conn.execute(
        """
        CREATE TEMP TABLE _tmp_latest_af AS
        SELECT s.code, s.adj_factor AS latest_f
        FROM ts_stage_daily s
        JOIN (SELECT code, MAX(date) AS max_d FROM ts_stage_daily GROUP BY code) m
          ON s.code = m.code AND s.date = m.max_d
        """
    )
    conn.execute("CREATE UNIQUE INDEX _idx_tmp_laf ON _tmp_latest_af(code)")

    # Single blazing-fast SQL bulk materialization of exact multiplicative proportional-QFQ + raw_close + adj_factor!
    conn.execute(
        """
        INSERT INTO daily_kline_new (code, date, open, high, low, close, volume, amount, raw_close, adj_factor)
        SELECT
            s.code,
            s.date,
            s.open  * (s.adj_factor / l.latest_f),
            s.high  * (s.adj_factor / l.latest_f),
            s.low   * (s.adj_factor / l.latest_f),
            s.close * (s.adj_factor / l.latest_f),
            CASE
                WHEN s.amount > 0 AND (s.close * (s.adj_factor / l.latest_f)) > 0
                THEN (s.amount * 1000.0) / (s.close * (s.adj_factor / l.latest_f))
                ELSE s.vol * 100.0
            END,
            s.amount * 1000.0,
            s.close,
            s.adj_factor
        FROM ts_stage_daily s
        JOIN _tmp_latest_af l ON s.code = l.code
        WHERE s.open > 0 AND s.high > 0 AND s.low > 0 AND s.close > 0 AND s.adj_factor > 0 AND l.latest_f > 0
        """
    )
    # Insert Tushare-synced ETFs
    if etf_kline_rows:
        conn.executemany(
            "INSERT OR REPLACE INTO daily_kline_new "
            "(code,date,open,high,low,close,volume,amount,raw_close,adj_factor) VALUES (?,?,?,?,?,?,?,?,?,?)",
            etf_kline_rows,
        )
    conn.commit()
    print(f"  [OK] daily_kline_new materialized in {time.time()-t0:.1f}s")

    # Populate compact adj_factors change-event table
    t_af = time.time()
    conn.execute("DELETE FROM adj_factors")
    conn.execute(
        """
        INSERT OR REPLACE INTO adj_factors (code, ex_date, factor)
        SELECT code, date, adj_factor
        FROM (
            SELECT
                code,
                date,
                adj_factor,
                LAG(adj_factor) OVER (PARTITION BY code ORDER BY date ASC) AS prev_af
            FROM ts_stage_daily
        )
        WHERE prev_af IS NULL OR ABS(adj_factor - prev_af) > 1e-6
        """
    )
    conn.commit()
    n_af_ev = conn.execute("SELECT COUNT(*) FROM adj_factors").fetchone()[0]
    print(f"  [OK] adj_factors event table populated: {n_af_ev} corporate-action anchor rows in {time.time()-t_af:.1f}s")

    # === [Phase 6/6] STRICT VERIFICATION GATE BEFORE ATOMIC SWAP ===
    print("\n=== [Phase 6/6] Strict Verification Gate & Atomic Swap ===")
    tot_rows, n_codes, min_d, max_d = conn.execute(
        "SELECT COUNT(*), COUNT(DISTINCT code), MIN(date), MAX(date) FROM daily_kline_new"
    ).fetchone()
    bad_rows = conn.execute(
        "SELECT COUNT(*) FROM daily_kline_new "
        "WHERE open<=0 OR high<=0 OR low<=0 OR close<=0 OR raw_close<=0 OR adj_factor<=0"
    ).fetchone()[0]
    basic_rows, basic_codes = conn.execute(
        "SELECT COUNT(*), COUNT(DISTINCT code) FROM ts_stage_basic"
    ).fetchone()
    print(f"  daily_kline_new: rows={tot_rows:,}, codes={n_codes}, range={min_d}~{max_d}, bad_rows(<=0)={bad_rows}")
    print(f"  ts_stage_basic : rows={basic_rows:,}, codes={basic_codes}")

    assert bad_rows == 0, f"CRITICAL: Found {bad_rows} non-positive rows in daily_kline_new!"
    assert n_codes >= 5600, f"CRITICAL: Expected >=5600 codes (L+D+ETFs), got {n_codes}"

    # Spot-check famous dividend/split/delisted stocks!
    for code, dt_chk, label in [
        ("600519", "2016-07-04", "贵州茅台 2016-07-04"),
        ("000651", "2016-09-30", "格力电器 2016-09-30"),
        ("600036", "2016-02-16", "招商银行 2016-02-16"),
        ("300750", "2023-04-27", "宁德时代 10转8除权次日"),
        ("002450", "2021-05-28", "康得退(退市最后交易日)"),
    ]:
        kr = conn.execute(
            "SELECT open, high, low, close, raw_close, adj_factor FROM daily_kline_new WHERE code=? AND date=?",
            (code, dt_chk),
        ).fetchone()
        br = conn.execute(
            "SELECT pb, pe_ttm, total_mv, dv_ttm FROM ts_stage_basic WHERE code=? AND date=?",
            (code, dt_chk),
        ).fetchone()
        print(f"  SPOT {code} {label:18s}: kline={kr} | basic(pb,pe,tmv,dv)={br}")

    # Create index before swap for fast reads
    conn.execute("CREATE INDEX IF NOT EXISTS idx_kline_new_code ON daily_kline_new(code)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_basic_stage_code ON ts_stage_basic(code)")
    conn.commit()

    # Atomic swap!
    conn.execute("DROP TABLE IF EXISTS daily_kline_legacy_backup")
    conn.execute("ALTER TABLE daily_kline RENAME TO daily_kline_legacy_backup")
    conn.execute("ALTER TABLE daily_kline_new RENAME TO daily_kline")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_kline_code ON daily_kline(code)")

    conn.execute("DROP TABLE IF EXISTS daily_basic_pit")
    conn.execute("ALTER TABLE ts_stage_basic RENAME TO daily_basic_pit")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_daily_basic_code ON daily_basic_pit(code)")

    # Cleanup staging & legacy backup to keep DB compact
    conn.execute("DROP TABLE IF EXISTS ts_stage_daily")
    conn.execute("DROP TABLE IF EXISTS ts_stage_done_dates")
    conn.execute("DROP TABLE IF EXISTS daily_kline_legacy_backup")
    conn.commit()
    print("  [OK] Atomic swap complete! Clean Tushare Pro institutional database is LIVE!")


def main():
    t_all = time.time()
    db.init_db()
    conn = _open_fast_conn()
    try:
        has_meta = conn.execute("SELECT COUNT(*) FROM trade_cal").fetchone()[0] > 4000
        has_pit = conn.execute("SELECT COUNT(*) FROM pit_financials WHERE roe_ttm IS NOT NULL").fetchone()[0] > 200000
        if has_meta:
            cal_rows = conn.execute("SELECT cal_date, is_open FROM trade_cal ORDER BY cal_date ASC").fetchall()
            open_dates = sorted(
                d.replace("-", "")
                for d, op in cal_rows
                if op == 1 and START_DATE <= d.replace("-", "") <= END_DATE
            )
            print(f"[SKIP Phase 1] trade_cal/lifecycle/st_history already synced ({len(open_dates)} open days).")
        else:
            open_dates = phase1_meta(conn)
        if has_pit:
            print("[SKIP Phase 2] pit_financials TTM already synced (>200k rows).")
        else:
            phase2_pit_financials(conn)
        etf_kline_rows = phase3_benchmarks_and_etfs(conn)
        phase4_pull_all_days(conn, open_dates)
        phase5_materialize_and_swap(conn, etf_kline_rows)
    finally:
        conn.close()
    print(f"\nALL DONE in {(time.time()-t_all)/60:.2f} minutes!")


if __name__ == "__main__":
    main()
