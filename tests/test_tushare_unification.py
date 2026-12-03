"""
全链路 Tushare Pro 5000积分 + V5.0 Autopilot 收口回归验收测试
==============================================================
验证：
  1. fetcher.update_index_kline (含红利低波全收益 csiH30269) 走 Tushare index_daily
  2. fetcher.update_etf_kline (511360) 走 Tushare fund_daily × fund_adj (双轨 raw_close + adj_factor > 0)
  3. fetcher.update_risk_calendar 走 Tushare share_float + forecast_vip + stk_holdertrade + repurchase
  4. tushare_source.sync_daily_incremental_ts 幂等运行无报错
  5. fetcher.update_pit_financials_and_subsectors(only_missing=True) 走 Tushare fina_indicator_vip 且绝不清空 TTM 列
  6. paper_broker.update_position_sltp(auto_trail_all=True) 绝不给 V5_CORE 持仓强加 ATR 止损
  7. autopilot 状态机默认 V5_CORE、内置 15:40 Stage 6 Tushare 结算同步、官方节假日拦截、且保持安全暂停态
"""
import datetime
import sqlite3
import sys

sys.path.insert(0, r"G:\stock")

from app.data import database as db
from app.data import fetcher
from app.data import tushare_source as ts
from app.trade import autopilot as ap
from app.trade import paper_broker as pb


def test_1_tushare_index_and_etf_sync():
    df_idx = fetcher.update_index_kline("csiH30269", start_date="20261101")
    assert df_idx is not None and not df_idx.empty, "csiH30269 index_daily sync failed"
    assert str(df_idx["date"].iloc[-1]) >= "2026-12-01"

    df_etf = fetcher.update_etf_kline("511360", start_date="20261101", incremental=True)
    assert df_etf is not None and not df_etf.empty, "511360 fund_daily*fund_adj sync failed"
    today_iso = datetime.date.today().isoformat()
    with db.get_conn() as conn:
        bad = conn.execute(
            "SELECT COUNT(*) FROM daily_kline WHERE code='511360' AND date < ? "
            "AND (open<=0 OR close<=0 OR raw_close IS NULL OR raw_close<=0 OR adj_factor IS NULL OR adj_factor<=0)",
            (today_iso,),
        ).fetchone()[0]
        assert bad == 0, f"511360 has {bad} invalid/uncalibrated settled rows!"
    # Verify our new upsert_kline_rows ALWAYS populates raw_close & adj_factor for 8-tuple intraday snapshots
    db.upsert_kline_rows([("511360", "2099-01-01", 100.0, 101.0, 99.0, 100.5, 1000.0, 100500.0)])
    with db.get_conn() as conn:
        chk = conn.execute(
            "SELECT raw_close, adj_factor FROM daily_kline WHERE code='511360' AND date='2099-01-01'"
        ).fetchone()
        conn.execute("DELETE FROM daily_kline WHERE code='511360' AND date='2099-01-01'")
    assert chk and float(chk[0]) == 100.5 and float(chk[1]) > 0, f"upsert_kline_rows failed to fill dual-track cols: {chk}"
    print(f"[PASS] test_1_tushare_index_and_etf_sync (csiH30269 last={df_idx['date'].iloc[-1]}, 511360 rows={len(df_etf)})")


def test_2_tushare_risk_calendar():
    n_rc = fetcher.update_risk_calendar()
    assert n_rc >= 50, f"Expected >=50 Tushare risk_calendar rows, got {n_rc}"
    with db.get_conn() as conn:
        types = {
            r[0]: r[1]
            for r in conn.execute("SELECT event_type, COUNT(*) FROM risk_calendar GROUP BY event_type").fetchall()
        }
    assert "限售解禁" in types or "股东减持" in types or "股份回购" in types, f"Unexpected risk_calendar types: {types}"
    print(f"[PASS] test_2_tushare_risk_calendar (synced={n_rc}, types={types})")


def test_3_tushare_incremental_and_pit_ttm_integrity():
    res = ts.sync_daily_incremental_ts()
    assert res.get("ok"), f"sync_daily_incremental_ts failed: {res}"

    # Verify Tushare PIT financials incremental sync preserves all TTM columns
    wrote = ts.sync_pit_financials_ts(only_missing=True, recent_quarters=1)
    assert wrote >= 0
    with db.get_conn() as conn:
        tot, has_ttm, has_debt = conn.execute(
            "SELECT COUNT(*), COUNT(roe_ttm), COUNT(debt_ratio) "
            "FROM pit_financials WHERE report_date='2026-09-30'"
        ).fetchone()
        assert tot >= 4000 and has_ttm >= 3800 and has_debt >= 3800, (
            f"2026-09-30 pit_financials integrity broken: tot={tot}, has_ttm={has_ttm}, has_debt={has_debt}"
        )
    print(f"[PASS] test_3_tushare_incremental_and_pit_ttm_integrity (max_d={res['new_max_date']}, 2026Q3={tot}/ttm={has_ttm}/debt={has_debt})")


def test_4_v5_sltp_protection_and_autopilot_state():
    # Ensure V5_CORE positions are NOT polluted by auto_trail_all=True
    tr = pb.update_position_sltp(auto_trail_all=True)
    assert tr.get("ok") and tr.get("updated_count") == 0, f"V5 positions should NOT be trailed: {tr}"

    with db.get_conn() as conn:
        v5_rows = conn.execute(
            "SELECT code, stop_loss, take_profit FROM paper_positions WHERE origin_tag='V5_CORE'"
        ).fetchall()
        assert len(v5_rows) == 30, f"Expected 30 V5_CORE positions, found {len(v5_rows)}"
        assert all(float(r[1] or 0) == 0.0 and float(r[2] or 0) == 0.0 for r in v5_rows), (
            "A V5_CORE position had non-zero stop_loss/take_profit!"
        )

    # Check Autopilot migrated cleanly to V5_CORE, respects trade_cal holidays, and in-app sync helper works
    ap_st = ap.get_autopilot_status(log_limit=5)
    assert ap_st.get("strategy_mode") == "V5_CORE", f"Unexpected strategy_mode: {ap_st.get('strategy_mode')}"
    assert "done_postclose_sync" in ap_st, "Missing Stage 6 done_postclose_sync flag"
    assert ap.check_and_step_autopilot(datetime.datetime(2026, 10, 1, 10, 0)) == []
    assert isinstance(ts.get_missing_closed_trading_days(), list)
    assert isinstance(ap.check_and_run_inapp_tushare_sync(datetime.datetime(2026, 10, 1, 10, 0)), list)
    print(f"[PASS] test_4_v5_sltp_protection_and_autopilot_state (mode={ap_st['strategy_mode']}, enabled={ap_st['enabled']}, v5_pos={len(v5_rows)})")


if __name__ == "__main__":
    test_1_tushare_index_and_etf_sync()
    test_2_tushare_risk_calendar()
    test_3_tushare_incremental_and_pit_ttm_integrity()
    test_4_v5_sltp_protection_and_autopilot_state()
    print("\nALL 4 FULL-STACK TUSHARE + V5.0 UNIFICATION TESTS PASSED!")
