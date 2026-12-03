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


def test_5_differential_dividend_tax_paper_broker():
    """在临时隔离库验证 A 股股息红利差别化个税 (<=1M 20% / <=1Y 10% / >1Y 0%)、转增免税、分批 FIFO 与复式记账守恒。"""
    # 1. Statutory calendar-month / year boundary checks
    assert pb.calc_cn_dividend_tax_rate("2025-05-10", "2025-06-10") == 0.20
    assert pb.calc_cn_dividend_tax_rate("2025-05-10", "2025-06-11") == 0.10
    assert pb.calc_cn_dividend_tax_rate("2025-05-10", "2026-05-10") == 0.10
    assert pb.calc_cn_dividend_tax_rate("2025-05-10", "2026-05-11") == 0.00
    assert pb.calc_cn_dividend_tax_rate("2025-01-31", "2025-02-28") == 0.20
    assert pb.calc_cn_dividend_tax_rate("2025-01-31", "2025-03-01") == 0.10
    assert pb.calc_cn_dividend_tax_rate("2024-02-29", "2025-02-28") == 0.10
    assert pb.calc_cn_dividend_tax_rate("2024-02-29", "2025-03-01") == 0.00

    fd, tmp_db = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    orig_db_path = db.DB_PATH
    try:
        db.DB_PATH = tmp_db
        db.init_db()
        with db.get_conn() as conn:
            pb._ensure_account_initialized(conn)
            conn.execute(
                "UPDATE paper_account SET init_capital=1000000.0, cash=900000.0, frozen_cash=0.0, realized_pnl=0.0, total_fee=0.0 WHERE id=1"
            )
            conn.execute(
                """
                INSERT INTO paper_positions
                    (code, name, asset_type, total_qty, avail_qty, locked_today_qty, locked_date,
                     avg_cost, last_price, stop_loss, take_profit, high_since_buy, entry_date,
                     horizon, note, origin_tag, updated_at)
                VALUES ('600519', '贵州茅台', 'STOCK', 1000, 1000, 0, '2025-06-01',
                        100.0, 100.0, 0.0, 0.0, 100.0, '2025-06-01', 60, '', 'V5_CORE', '2025-06-01 10:00:00')
                """
            )
            # Cash div 5.0/sh + Bonus 0.2/sh (taxable at 1 RMB par) + Capital transfer 0.3/sh (tax-exempt!)
            fake_div = [{
                "ts_code": "600519.SH", "end_date": "20241231", "div_proc": "实施",
                "stk_div": 0.5, "stk_bo_rate": 0.2, "stk_co_rate": 0.3,
                "cash_div_tax": 5.0, "ex_date": "20250620", "pay_date": "20250620",
            }]
            with patch.object(ts, "_ts_dicts", return_value=fake_div):
                r_ca = ts.settle_paper_corporate_actions_ts(conn, asof_date="2025-06-20")
            assert r_ca["settled_count"] == 1 and r_ca["total_cash_credited"] == 5000.0 and r_ca["total_shares_added"] == 500
            ca_row = conn.execute(
                "SELECT acq_date, rem_shares, taxable_base_total, taxable_base_rem FROM paper_corporate_actions WHERE code='600519' AND ex_date='2025-06-20'"
            ).fetchone()
            # Taxable base MUST be 1000 * (5.0 + 0.2*1.0) = 5200.0 (excluding 0.3 capital reserve transfer!)
            assert ca_row[0] == "2025-06-01" and ca_row[1] == 1500
            assert abs(float(ca_row[2]) - 5200.0) < 0.01 and abs(float(ca_row[3]) - 5200.0) < 0.01

        def _do_sell(sell_date: str, qty: int, px: float, code: str = "600519", name: str = "贵州茅台", asset_type: str = "STOCK"):
            with patch.object(pb, "_today_str", return_value=sell_date), \
                 patch.object(pb, "_now_str", return_value=f"{sell_date} 14:30:00"):
                with db.get_conn() as conn:
                    cur = conn.cursor()
                    cur.execute(
                        """
                        INSERT INTO paper_orders
                            (code, name, asset_type, direction, order_type, order_price, order_qty,
                             filled_price, filled_qty, fee, status, reason, order_time, trade_date)
                        VALUES (?, ?, ?, 'SELL', 'MARKET', ?, ?, 0.0, 0, 0.0, 'PENDING', 'test_sell', ?, ?)
                        """,
                        (code, name, asset_type, px, qty, f"{sell_date} 14:30:00", sell_date),
                    )
                    oid = cur.lastrowid
                    fee_out, rpnl_out = pb._execute_fill_in_tx(
                        conn, oid, code, name, asset_type, "SELL", px, qty,
                        0.0, 0.0, 0.0, "test_sell", 60, "LIVE_FORWARD",
                    )
                    return {"fee": fee_out, "realized_pnl": rpnl_out}

        # Sell #1: 600/1500 shares on 2025-06-25 (<=1M -> 20%): taxable=2080.0, div_tax=416.00
        tr1 = _do_sell("2025-06-25", 600, 65.0)
        std_fee1 = pb.calc_trade_fee("600519", "SELL", 65.0, 600)
        assert abs(tr1["fee"] - round(std_fee1 + 416.0, 2)) < 0.01, f"Unexpected Sell#1 fee: {tr1}"

        with db.get_conn() as conn:
            ca1 = conn.execute(
                "SELECT rem_shares, taxable_base_rem, tax_withheld_total FROM paper_corporate_actions WHERE code='600519' AND ex_date='2025-06-20'"
            ).fetchone()
            cash1, rpnl1 = conn.execute("SELECT cash, realized_pnl FROM paper_account WHERE id=1").fetchone()
            qty1, cost1 = conn.execute("SELECT total_qty, avg_cost FROM paper_positions WHERE code='600519'").fetchone()
            tr1_reason = conn.execute("SELECT reason FROM paper_trades ORDER BY trade_id DESC LIMIT 1").fetchone()[0]
        assert ca1[0] == 900 and abs(ca1[1] - 3120.0) < 0.01 and abs(ca1[2] - 416.0) < 0.01
        assert "[红利税-416.00元]" in tr1_reason
        # Double-entry conservation check at price 65.0!
        tot_asset1 = cash1 + qty1 * 65.0
        unreal1 = (65.0 - cost1) * qty1
        assert abs((tot_asset1 - 1000000.0) - (rpnl1 + unreal1)) < 0.15, (
            f"Double-entry mismatch after Sell#1: dAsset={tot_asset1-1000000.0:.2f}, r+u={rpnl1+unreal1:.2f}"
        )

        # Sell #2: 450/900 shares on 2025-08-01 (>1M, <=1Y -> 10%): taxable=1560.0, div_tax=156.00
        tr2 = _do_sell("2025-08-01", 450, 65.0)
        std_fee2 = pb.calc_trade_fee("600519", "SELL", 65.0, 450)
        assert abs(tr2["fee"] - round(std_fee2 + 156.0, 2)) < 0.01, f"Unexpected Sell#2 fee: {tr2}"

        # Sell #3: final 450 shares on 2026-06-05 (>1Y -> 0% exempt!): div_tax=0.00
        tr3 = _do_sell("2026-06-05", 450, 65.0)
        std_fee3 = pb.calc_trade_fee("600519", "SELL", 65.0, 450)
        assert abs(tr3["fee"] - std_fee3) < 0.01, f"Unexpected Sell#3 (>1Y exempt) fee: {tr3}"

        with db.get_conn() as conn:
            # Verify _ensure_account_initialized reconciliation preserves corporate-action cash_credited in realized_pnl!
            pb._ensure_account_initialized(conn)
            ca3 = conn.execute(
                "SELECT rem_shares, taxable_base_rem, tax_withheld_total FROM paper_corporate_actions WHERE code='600519' AND ex_date='2025-06-20'"
            ).fetchone()
            cash3, rpnl3 = conn.execute("SELECT cash, realized_pnl FROM paper_account WHERE id=1").fetchone()
            # Also verify ETFs are strictly exempt from dividend tax even if a corporate_action row existed
            conn.execute(
                """
                INSERT INTO paper_positions
                    (code, name, asset_type, total_qty, avail_qty, locked_today_qty, locked_date,
                     avg_cost, last_price, stop_loss, take_profit, high_since_buy, entry_date,
                     horizon, note, origin_tag, updated_at)
                VALUES ('512890', '红利低波ETF', 'ETF', 1000, 1000, 0, '2025-06-01',
                        1.2, 1.2, 0.0, 0.0, 1.2, '2025-06-01', 60, '', 'LIVE_FORWARD', '2025-06-01 10:00:00')
                """
            )
        assert ca3[0] == 0 and abs(ca3[1]) < 1e-6 and abs(ca3[2] - 572.0) < 0.01
        assert abs((cash3 - 1000000.0) - rpnl3) < 0.15, f"Final cash!=realized_pnl: cash_d={cash3-1000000.0:.2f}, rpnl={rpnl3:.2f}"
        tr_etf = _do_sell("2025-06-10", 1000, 1.25, code="512890", name="红利低波ETF", asset_type="ETF")
        assert abs(tr_etf["fee"] - pb.calc_trade_fee("512890", "SELL", 1.25, 1000)) < 0.01
        print("[PASS] test_5_differential_dividend_tax_paper_broker (20%/10%/0% exact, stk_co & ETF exempt, FIFO partial sells & double-entry conserved)")
    finally:
        db.DB_PATH = orig_db_path
        try:
            os.remove(tmp_db)
        except Exception:
            pass


def test_6_backtest_fifo_dividend_tax_and_state():
    """验证回测引擎 FifoDividendTaxLedger 多批次先进先出核算、dividend_pit 数据覆盖率及 v5_core_state.json 税后字段。"""
    import json
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from research_p1_factors import FifoDividendTaxLedger

    # Synthetic 2-lot FIFO test:
    # Lot 1 bought 2025-05-01 (100 sh), Lot 2 bought 2025-06-15 (100 sh)
    # Ex-div on t=50 (2025-06-20), prev_px=10.0, ratio=0.05 -> each lot accrues 50.0 RMB taxable base
    ledger = FifoDividendTaxLedger({(50, 0): 0.05}, enabled=True)
    ledger.add_lot(0, "2025-05-01", 100.0)
    ledger.add_lot(0, "2025-06-15", 100.0)
    ledger.accrue_day(50, "2025-06-20", {0: 10.0})

    # Partial sell 150 sh on 2025-07-01:
    #   - 100 sh from Lot 1 (2M -> 10%): 50.0 * 0.10 = 5.0
    #   -  50 sh from Lot 2 (16d -> 20%): 25.0 * 0.20 = 5.0
    t1 = ledger.sell_fifo(0, 150.0, "2025-07-01", full_close=False)
    assert abs(t1 - 10.0) < 1e-9, f"Expected 10.0 FIFO tax, got {t1}"
    # Remaining 50 sh from Lot 2 sold on 2026-07-01 (>1Y -> 0% exempt!)
    t2 = ledger.sell_fifo(0, 50.0, "2026-07-01", full_close=True)
    assert abs(t2 - 0.0) < 1e-9, f"Expected 0.0 (>1Y exempt) tax, got {t2}"
    assert abs(ledger.base_20_total - 25.0) < 1e-9 and abs(ledger.base_10_total - 50.0) < 1e-9 and abs(ledger.base_0_total - 25.0) < 1e-9

    # Verify dividend_pit coverage in stock.db
    with db.get_conn() as conn:
        cnt, n_codes = conn.execute("SELECT COUNT(*), COUNT(DISTINCT code) FROM dividend_pit").fetchone()
    assert cnt >= 30000 and n_codes >= 5000, f"dividend_pit incomplete: rows={cnt}, codes={n_codes}"

    # Verify v5_core_state.json carries after-tax dividend tax metadata & realistic annual drag
    with open(os.path.join(ROOT, "v5_core_state.json"), "r", encoding="utf-8") as fp:
        st = json.load(fp)
    assert st.get("dividend_tax_model", {}).get("enabled") is True
    assert st.get("dividend_tax_model", {}).get("strategy_decision_altered") is False
    q_dt = float(st.get("quarterly_div_tax_pct", -1.0))
    m_dt = float(st.get("monthly_div_tax_pct", -1.0))
    assert 0.05 <= q_dt <= 1.50 and 0.05 <= m_dt <= 1.50, f"Unexpected div_tax_pct: Q={q_dt}, M={m_dt}"
    print(f"[PASS] test_6_backtest_fifo_dividend_tax_and_state (dividend_pit={cnt:,} rows/{n_codes:,} stocks, Q_div_tax={q_dt:.2f}%/yr, M_div_tax={m_dt:.2f}%/yr)")


if __name__ == "__main__":
    test_1_split_invariance_and_strict_ttm()
    test_2_v5_immune_to_fishing_line_half_sell()
    test_3_corporate_action_dividend_and_bonus_settlement()
    test_4_etf_adj_factor_preserved_on_intraday_upsert()
    test_5_differential_dividend_tax_paper_broker()
    test_6_backtest_fifo_dividend_tax_and_state()
    print("\nALL 6 PEER-REVIEW & DIVIDEND-TAX REGRESSION TESTS PASSED!")
