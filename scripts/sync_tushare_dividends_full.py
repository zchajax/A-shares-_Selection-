"""
全市场历史除权分红明细表 (dividend_pit) 断点续传全量同步脚本 (2016-01-01 ~ 今日)
================================================================================
基于 adj_factors 提取全部真实除权除息日期 (~2,033 天)，按 ex_date 调用 Tushare
dividend 接口落库 dividend_pit（严格区分 cash_div_tax 现金红利、stk_bo_rate 送红股
与 stk_co_rate 转增股本），为回测与模拟盘提供 100% 精确的 A 股差别化红利税底座。
"""
from __future__ import annotations

import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.data import database as db
from app.data import tushare_source as ts


def main():
    t0 = time.time()
    db.init_db()
    conn = sqlite3.connect(db.DB_PATH, timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ts_div_done_dates (
            ex_date TEXT PRIMARY KEY,
            n_rows  INTEGER DEFAULT 0
        )
        """
    )
    conn.commit()

    # 提取全部 2016-01-01 以来的真实除权除息日期（排除每只股票首次上市锚点 rn=1）
    all_ex_dates = [
        str(r[0])
        for r in conn.execute(
            """
            SELECT DISTINCT ex_date FROM (
                SELECT code, ex_date, ROW_NUMBER() OVER (PARTITION BY code ORDER BY ex_date ASC) AS rn
                FROM adj_factors
            )
            WHERE rn > 1 AND ex_date >= '2016-01-01'
            ORDER BY ex_date ASC
            """
        ).fetchall()
    ]
    done = {str(r[0]) for r in conn.execute("SELECT ex_date FROM ts_div_done_dates").fetchall()}
    todo = [d for d in all_ex_dates if d not in done]
    print(
        f"[Dividend Backfill] total real ex_dates={len(all_ex_dates)}, done={len(done)}, todo={len(todo)}",
        flush=True,
    )
    if not todo:
        tot = conn.execute("SELECT COUNT(*), COUNT(DISTINCT code) FROM dividend_pit").fetchone()
        print(f"[Dividend Backfill] Already complete! dividend_pit rows={tot[0]:,}, codes={tot[1]:,}", flush=True)
        conn.close()
        return

    def _pull_day(d_iso: str):
        ymd = d_iso.replace("-", "")
        items = ts._ts_dicts(
            "dividend",
            params={"ex_date": ymd},
            fields="ts_code,end_date,div_proc,stk_div,stk_bo_rate,stk_co_rate,cash_div_tax,ex_date",
        )
        agg = {}
        for it in items:
            if str(it.get("div_proc") or "").strip() != "实施":
                continue
            code = ts.ts_code_to_code(it.get("ts_code", ""))
            ex_d = ts.fmt_iso_date(it.get("ex_date")) or d_iso
            if not code or not ex_d:
                continue
            c_div = max(0.0, ts._safe_float(it.get("cash_div_tax")) or 0.0)
            bo = max(0.0, ts._safe_float(it.get("stk_bo_rate")) or 0.0)
            co = max(0.0, ts._safe_float(it.get("stk_co_rate")) or 0.0)
            sd = max(0.0, ts._safe_float(it.get("stk_div")) or 0.0)
            if sd <= 0.0:
                sd = bo + co
            if c_div <= 0.0 and sd <= 0.0:
                continue
            ed = ts.fmt_iso_date(it.get("end_date")) or ""
            key = (code, ex_d)
            if key not in agg:
                agg[key] = [ed, c_div, bo, co, sd]
            else:
                if ed > agg[key][0]:
                    agg[key][0] = ed
                agg[key][1] += c_div
                agg[key][2] += bo
                agg[key][3] += co
                agg[key][4] += sd
        rows = [
            (code, ex_d, v[0], round(v[1], 6), round(v[2], 6), round(v[3], 6), round(v[4], 6))
            for (code, ex_d), v in agg.items()
        ]
        return d_iso, rows

    buf_rows = []
    buf_done = []
    completed = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_pull_day, d_iso) for d_iso in todo]
        for fut in as_completed(futs):
            d_iso, rows = fut.result()
            completed += 1
            buf_rows.extend(rows)
            buf_done.append((d_iso, len(rows)))

            if len(buf_done) >= 40 or completed == len(todo):
                if buf_rows:
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO dividend_pit
                            (code, ex_date, end_date, cash_div_tax, stk_bo_rate, stk_co_rate, stk_div)
                        VALUES (?,?,?,?,?,?,?)
                        """,
                        buf_rows,
                    )
                conn.executemany(
                    "INSERT OR REPLACE INTO ts_div_done_dates (ex_date, n_rows) VALUES (?,?)",
                    buf_done,
                )
                conn.commit()
                buf_rows.clear()
                buf_done.clear()

            if completed % 200 == 0 or completed == len(todo):
                el = time.time() - t0
                rate = completed / max(el, 0.1)
                eta = (len(todo) - completed) / max(rate, 0.01)
                print(
                    f"  Progress: {len(done)+completed:4d}/{len(all_ex_dates)} "
                    f"({100*(len(done)+completed)/len(all_ex_dates):5.1f}%) | "
                    f"{rate:4.2f} days/s | elapsed {el:5.1f}s | ETA {eta:5.1f}s",
                    flush=True,
                )

    conn.execute("DROP TABLE IF EXISTS ts_div_done_dates")
    conn.commit()
    tot = conn.execute(
        "SELECT COUNT(*), COUNT(DISTINCT code), MIN(ex_date), MAX(ex_date), "
        "SUM(CASE WHEN stk_bo_rate > 0 THEN 1 ELSE 0 END), SUM(CASE WHEN cash_div_tax > 0 THEN 1 ELSE 0 END) "
        "FROM dividend_pit"
    ).fetchone()
    conn.close()
    print(
        f"[DONE] dividend_pit synced in {(time.time()-t0)/60:.2f} min: "
        f"rows={tot[0]:,}, codes={tot[1]:,}, range={tot[2]}~{tot[3]}, cash_events={tot[5]:,}, bonus_share_events={tot[4]:,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
