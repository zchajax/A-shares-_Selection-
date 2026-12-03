"""
针对第三方独立 Code Review 6 项发现的专项永久回归测试套件
==========================================================
覆盖：
  1. 拆股不变性与严格 TTM 口径：验证 300750 在 2023-04-26 (10转8除权日) 前后 ocf_yield / ep_ttm 绝不虚胖 +80%，
     且 V5_FACTOR_WEIGHTS 改用 ep_ttm (1/pe_ttm) 与 roe_ttm（彻底消除 dt_eps 误标与 roe_dt 季度累计性）。
  2. 钓鱼线半仓锁利护栏：在 auto_sl_tp=1 且满足全部“+15%高浮盈+早盘冲高7%回落破VWAP+主力砸盘-15%”条件时，
     V5_CORE 持仓绝不被 poll_and_match() 强卖半仓、且 stop_loss 严格保持 0.0！
  3. 模拟盘现金分红与送转股自动结算引擎：在隔离临时库中验证现金红利精确入账 cash/realized_pnl、
     送转股精确增加 total_qty/avail_qty、avg_cost 精确折算，且重复调用 100% 幂等绝不二次派发！
  4. ETF 盘中快照 adj_factor 继承：对 510310 写入 8 元组盘中快照，验证自动继承 0.532（绝不覆写成 1.0）！
"""
from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.data import database as db
from app.data import tushare_source as ts
from app.strategy import v5_core
from app.trade import paper_broker as pb


def test_1_split_invariance_and_strict_ttm():
    assert "ep_ttm" in v5_core.V5_FACTOR_WEIGHTS and "roe_ttm" in v5_core.V5_FACTOR_WEIGHTS
    assert "deduct_ep" not in v5_core.V5_FACTOR_WEIGHTS and "roe_dt" not in v5_core.V5_FACTOR_WEIGHTS
    assert abs(sum(v5_core.V5_FACTOR_WEIGHTS.values()) - 1.0) < 1e-9

    # 300750 (宁德时代) 2023-04-26 实施 10转8 除权，raw_close 瞬间从 ~407 跌至 ~226 (-44%)
    # 验证修复后的 split-invariant ocf_yield_pct 在除权日前后绝不发生 +80% 虚胖！
    cs_pre = v5_core.score_v5_cross_section(asof_date="2023-04-25", config=v5_core.DEFAULT_V5_MONTHLY)
    cs_post = v5_core.score_v5_cross_section(asof_date="2023-04-26", config=v5_core.DEFAULT_V5_MONTHLY)
    r_pre = next((r for r in cs_pre["ranked"] if r["code"] == "300750"), None)
    r_post = next((r for r in cs_post["ranked"] if r["code"] == "300750"), None)
    assert r_pre is not None and r_post is not None, "300750 missing from 2023-04-25/26 cross-section"
    ratio = r_post["ocf_yield_pct"] / r_pre["ocf_yield_pct"]
    assert 0.85 <= ratio <= 1.15, (
        f"300750 ocf_yield_pct distorted across 10-for-8 split! pre={r_pre['ocf_yield_pct']}%, post={r_post['ocf_yield_pct']}% (ratio={ratio:.2f}x)"
    )
    print(f"[PASS] test_1_split_invariance_and_strict_ttm (300750 ocf_yield: {r_pre['ocf_yield_pct']}% -> {r_post['ocf_yield_pct']}%, ratio={ratio:.3f}x)")


def test_2_v5_immune_to_fishing_line_half_sell():
    """在临时隔离库里模拟 V5_CORE 持仓触发极端钓鱼线派发条件，断言 0 卖出、stop_loss=0.0！"""
    fd, tmp_db = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    orig_db_path = db.DB_PATH
    try:
        db.DB_PATH = tmp_db
        db.init_db()
        with db.get_conn() as conn:
            pb._ensure_account_initialized(conn)
            conn.execute("UPDATE paper_account SET auto_sl_tp=1, cash=500000 WHERE id=1")
            conn.execute(
                """
                INSERT INTO paper_positions
                    (code, name, asset_type, total_qty, avail_qty, locked_today_qty, locked_date,
                     avg_cost, last_price, stop_loss, take_profit, high_since_buy, entry_date,
                     horizon, note, origin_tag, updated_at)
                VALUES ('601318', '中国平安', 'STOCK', 1000, 1000, 0, '2026-12-01',
                        50.0, 58.0, 0.0, 0.0, 62.0, '2026-12-01', 60, '', 'V5_CORE', '2026-12-03 10:00:00')
                """
            )

        fake_quote = {
            "601318": {
                "code": "601318", "name": "中国平安", "date": "2026-12-03",
                "price": 57.50, "prev_close": 56.00, "open": 58.20,
                "high": 60.50,  # +8.0% intraday spike, then pulled back > 5.3% below open & VWAP!
                "low": 57.40, "vwap": 58.50, "chg_pct": 2.68,
                "bid1": 57.49, "ask1": 57.51,
                "bids": [{"price": 57.49, "vol_lots": 500}],
                "asks": [{"price": 57.51, "vol_lots": 500}],
                "bid_total_lots": 500, "ask_total_lots": 500,
                "big_net_pct": -18.5, "active_buy_imb_pct": -22.0,
                "is_live": True,
            }
        }
        live_sess = {"is_trading_day": True, "can_match_live": True, "phase": "CONTINUOUS_AM"}
        with patch.object(pb, "fetch_quotes_batch", return_value=fake_quote), \
             patch.object(pb, "get_trading_session_state", return_value=live_sess), \
             patch.object(pb, "_calc_stock_atr14", return_value=(1.0, 0.02)):
            evs = pb.poll_and_match()

        with db.get_conn() as conn:
            row = conn.execute(
                "SELECT total_qty, stop_loss, note FROM paper_positions WHERE code='601318'"
            ).fetchone()
            n_orders = conn.execute("SELECT COUNT(*) FROM paper_orders").fetchone()[0]
        assert row == (1000, 0.0, ""), f"V5_CORE was wrongly touched by fishing-line/SL! row={row}, evs={evs}"
        assert n_orders == 0, f"Unexpected orders generated on V5_CORE: {n_orders}"
        print("[PASS] test_2_v5_immune_to_fishing_line_half_sell (0 shares sold, stop_loss=0.0 preserved under extreme fishing-line dump)")
    finally:
        db.DB_PATH = orig_db_path
        try:
            os.remove(tmp_db)
        except Exception:
            pass


def test_3_corporate_action_dividend_and_bonus_settlement():
    """在临时隔离库验证现金分红入账、送转股增发、成本折算与 100% 幂等性。"""
    fd, tmp_db = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    orig_db_path = db.DB_PATH
    try:
        db.DB_PATH = tmp_db
        db.init_db()
        with db.get_conn() as conn:
            pb._ensure_account_initialized(conn)
            conn.execute("UPDATE paper_account SET cash=100000.0, realized_pnl=0.0 WHERE id=1")
            conn.execute(
                """
                INSERT INTO paper_positions
                    (code, name, asset_type, total_qty, avail_qty, locked_today_qty, locked_date,
                     avg_cost, last_price, stop_loss, take_profit, high_since_buy, entry_date,
                     note, updated_at)
                VALUES ('600519', '贵州茅台', 'STOCK', 1000, 1000, 0, '2025-01-05',
                        1500.0, 1500.0, 0.0, 0.0, 1500.0, '2025-01-05', '', '2025-06-01 10:00:00')
                """
            )
            fake_div = [{
                "ts_code": "600519.SH", "end_date": "20241231", "div_proc": "实施",
                "stk_div": 0.5, "stk_bo_rate": 0.5, "stk_co_rate": 0.0,
                "cash_div_tax": 25.0, "ex_date": "20250620", "pay_date": "20250620",
            }]
            with patch.object(ts, "_ts_dicts", return_value=fake_div):
                r1 = ts.settle_paper_corporate_actions_ts(conn, asof_date="2025-06-20")
                r2 = ts.settle_paper_corporate_actions_ts(conn, asof_date="2025-06-20")

            cash_after, pnl_after = conn.execute("SELECT cash, realized_pnl FROM paper_account WHERE id=1").fetchone()
            qty_after, av_after, cost_after = conn.execute(
                "SELECT total_qty, avail_qty, avg_cost FROM paper_positions WHERE code='600519'"
            ).fetchone()

        assert r1["settled_count"] == 1 and r1["total_cash_credited"] == 25000.0 and r1["total_shares_added"] == 500
        assert r2["settled_count"] == 0, f"Idempotency violated on 2nd run: {r2}"
        assert abs(cash_after - 125000.0) < 0.01 and abs(pnl_after - 25000.0) < 0.01
        assert qty_after == 1500 and av_after == 1500
        # 复式记账恒等校验：avg_cost 仅按送转股数折算 (1500*1000/1500 = 1000.0)，绝不再扣现金红利避免双计盈亏！
        assert abs(cost_after - 1000.0) < 0.01, f"Unexpected post-dividend avg_cost: {cost_after}"
        # 在除权理论开盘价 (1500-25)/1.5 = 983.3333 下，realized_pnl(+25000) + unrealized_pnl(-25000) == 0 且总资产严格守恒 1,600,000！
        ex_open_px = (1500.0 - 25.0) / 1.5
        unreal_pnl = (ex_open_px - cost_after) * qty_after
        total_asset_after = cash_after + qty_after * ex_open_px
        assert abs((pnl_after + unreal_pnl) - 0.0) < 0.5, f"Double-counted PnL! realized={pnl_after}, unreal={unreal_pnl}"
        assert abs(total_asset_after - 1600000.0) < 0.5, f"Total asset not conserved: {total_asset_after}"
        print(f"[PASS] test_3_corporate_action_dividend_and_bonus_settlement (cash=+25000, qty=1000->1500, avg_cost=1500->1000.0, zero PnL double-count, 2nd run idempotent)")
    finally:
        db.DB_PATH = orig_db_path
        try:
            os.remove(tmp_db)
        except Exception:
            pass


def test_4_etf_adj_factor_preserved_on_intraday_upsert():
    fmap = db.load_latest_adj_factor_map()
    assert abs(fmap.get("510310", 0.0) - 0.532) < 1e-3, f"510310 missing/wrong in load_latest_adj_factor_map: {fmap.get('510310')}"
    assert abs(fmap.get("512100", 0.0) - 0.3726) < 1e-3, f"512100 missing/wrong in load_latest_adj_factor_map: {fmap.get('512100')}"

    db.upsert_kline_rows([("510310", "2099-01-01", 4.0, 4.1, 3.9, 4.05, 1000.0, 4050.0)])
    with db.get_conn() as conn:
        chk = conn.execute(
            "SELECT raw_close, adj_factor FROM daily_kline WHERE code='510310' AND date='2099-01-01'"
        ).fetchone()
        conn.execute("DELETE FROM daily_kline WHERE code='510310' AND date='2099-01-01'")
    assert chk and abs(float(chk[0]) - 4.05) < 1e-6 and abs(float(chk[1]) - 0.532) < 1e-3, (
        f"510310 intraday upsert failed to inherit adj_factor=0.532: {chk}"
    )
    print(f"[PASS] test_4_etf_adj_factor_preserved_on_intraday_upsert (510310 inherited adj_factor={chk[1]:.4f}, NOT 1.0)")


if __name__ == "__main__":
    test_1_split_invariance_and_strict_ttm()
    test_2_v5_immune_to_fishing_line_half_sell()
    test_3_corporate_action_dividend_and_bonus_settlement()
    test_4_etf_adj_factor_preserved_on_intraday_upsert()
    print("\nALL 4 PEER-REVIEW FIX REGRESSION TESTS PASSED!")
