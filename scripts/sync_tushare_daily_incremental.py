r"""
Tushare Pro 5000-pt Daily Post-Close Incremental Sync & Ex-Dividend Calibration
===============================================================================
Usage:
    G:\stock\venv\Scripts\python.exe G:\stock\scripts\sync_tushare_daily_incremental.py
    G:\stock\venv\Scripts\python.exe G:\stock\scripts\sync_tushare_daily_incremental.py --refresh-meta

Delegated to `app.data.tushare_source.sync_daily_incremental_ts` (single source of truth
shared across Desktop UI, fetcher, autopilot, and MCP server), followed by live V5.0
health & hard-exit audit against current `paper_positions`.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.data import tushare_source as ts
from app.strategy import v5_core
from app.trade import paper_broker as pb


def run_daily_incremental_sync(
    *,
    refresh_meta: bool = False,
    include_today_force: bool = False,
    refresh_risk_calendar: bool = False,
) -> dict[str, Any]:
    sync_res = ts.sync_daily_incremental_ts(
        refresh_meta=refresh_meta,
        include_today_force=include_today_force,
    )
    if not sync_res.get("ok"):
        return sync_res

    rc_n = 0
    if refresh_risk_calendar or refresh_meta:
        try:
            rc_n = ts.sync_risk_calendar_ts()
        except Exception:
            rc_n = 0

    pos_list = pb.get_positions()
    held_stocks = [
        str(p["code"]).zfill(6)
        for p in pos_list
        if int(p.get("total_qty") or 0) > 0 and str(p["code"]).zfill(6).startswith(("00", "30", "60", "68"))
    ]
    v5_plan = v5_core.compute_v5_rebalance_plan(held_stocks, config=v5_core.DEFAULT_V5_MONTHLY)
    v5_cs = v5_core.score_v5_cross_section(config=v5_core.DEFAULT_V5_MONTHLY)

    st_json = v5_core.load_v5_state() or {}
    st_json["asof"] = v5_cs["asof"]
    st_json["last_daily_sync"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st_json["live_eligible_count"] = v5_cs["eligible_count"]
    st_json["live_target_top30"] = v5_cs["target_portfolio"]
    st_json["current_paper_audit"] = v5_plan["summary"]
    st_json["hard_exit_alerts"] = v5_plan["sell_hard"]
    v5_core.save_v5_state(st_json)

    sync_res["risk_calendar_rows"] = rc_n
    sync_res["v5_asof"] = v5_cs["asof"]
    sync_res["v5_held_stocks"] = len(held_stocks)
    sync_res["v5_hard_exit_alerts"] = v5_plan["sell_hard"]
    sync_res["v5_paper_summary"] = v5_plan["summary"]
    return sync_res


def main():
    parser = argparse.ArgumentParser(description="Tushare Pro Daily Post-Close Incremental Sync")
    parser.add_argument("--refresh-meta", action="store_true", help="Also refresh stock_lifecycle, ST history & risk_calendar")
    parser.add_argument("--include-today", action="store_true", help="Attempt to fetch today's bar even before 15:35")
    args = parser.parse_args()
    res = run_daily_incremental_sync(
        refresh_meta=args.refresh_meta,
        include_today_force=args.include_today,
        refresh_risk_calendar=args.refresh_meta,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
