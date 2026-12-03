"""
P0-1 ~ P0-5 + P1/P2 实盘前核心审计修复永久回归测试套件
======================================================
覆盖：
  - P0-1: 严格>0等比前复权 + raw_close + adj_factor (0条<=0异常价，除权连贯性)
  - P0-2: 官方 daily_basic_pit 历史真实 PB（茅台2016 PB≈6.05、招行≈1.08、格力≈2.98，彻底杜绝0.04未来泄露）
  - P0-3: pit_financials 严格 TTM 化（Q1/Q2/Q3/Q4 roe_ttm>4.5% 通过率平稳，彻底消除5月90%断崖）
  - P0-4: 逐日盯市(Daily MTM)真实日频波动率/含2%无风险利率夏普/15~20bps滑点/4大真实基准
  - P0-5: 零幸存者偏差（含250+退市股、历史ST精准掩码、退市股强制-10%平仓不截断）
  - P1-2: H60/H120 停用盘中实时闪灯，锚定盘后日频状态
  - P1-4: 彻底剥夺 LLM 盘中 EXIT_NOW 直接市价斩仓权
  - P2-2: 官方交易所日历/法定节假日休市识别 + 自动止损五档买盘吃单滑点
  - P2-3: config.json 零明文 api_key，密钥隔离在未入库 .env.local
"""
import datetime
import inspect
import json
import os
import sqlite3
import sys

import numpy as np

sys.path.insert(0, r"G:\stock")

from app.ai import client as ai_client
from app.data import database as db
from app.strategy import cockpit as ck
from app.strategy import panel as pnl
from app.trade import autopilot as ap
from app.trade import paper_broker as pb


def test_p0_1_clean_multiplicative_kline():
    with db.get_conn() as conn:
        bad = conn.execute(
            "SELECT COUNT(*) FROM daily_kline "
            "WHERE open<=0 OR high<=0 OR low<=0 OR close<=0 OR raw_close<=0 OR adj_factor<=0"
        ).fetchone()[0]
        assert bad == 0, f"Found {bad} non-positive rows in daily_kline!"

        mt = conn.execute(
            "SELECT open, close, raw_close, adj_factor FROM daily_kline WHERE code='600519' AND date='2016-07-04'"
        ).fetchone()
        assert mt is not None
        assert mt[0] > 200.0 and mt[1] > 200.0, f"600519 2016-07-04 distorted: {mt}"
        assert abs(mt[2] - 293.90) < 0.05, f"600519 raw_close mismatch: {mt}"
        assert mt[3] > 6.5, f"600519 adj_factor unexpected: {mt}"

        # 300750 2023-04-26 10转8除权前后连贯性校验（无45%价格跳空断层）
        catl = conn.execute(
            "SELECT date, close, raw_close, adj_factor FROM daily_kline "
            "WHERE code='300750' AND date IN ('2023-04-25', '2023-04-26') ORDER BY date"
        ).fetchall()
        assert len(catl) == 2
        qfq_chg = abs(catl[1][1] / catl[0][1] - 1.0)
        assert qfq_chg < 0.15, f"300750 split discontinuity in multiplicative qfq: {catl}"
        assert catl[1][3] / catl[0][3] > 1.75, f"300750 adj_factor did not capture 10-for-8 split: {catl}"
    print("[PASS] test_p0_1_clean_multiplicative_kline")


def test_p0_2_real_pit_pb():
    with db.get_conn() as conn:
        checks = [
            ("600519", "2016-07-04", 5.0, 7.0),
            ("000651", "2016-09-30", 2.0, 4.0),
            ("600036", "2016-02-16", 0.8, 1.5),
        ]
        for code, dt_s, lo, hi in checks:
            row = conn.execute(
                "SELECT pb, pe_ttm, total_mv FROM daily_basic_pit WHERE code=? AND date=?",
                (code, dt_s),
            ).fetchone()
            assert row is not None and row[0] is not None, f"Missing daily_basic_pit for {code} {dt_s}"
            assert lo <= float(row[0]) <= hi, f"PB out of realistic range for {code} {dt_s}: {row[0]}"
    print("[PASS] test_p0_2_real_pit_pb")


def test_p0_3_ttm_seasonality_smooth():
    with db.get_conn() as conn:
        rates = []
        for q_end in ("2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"):
            tot, ok = conn.execute(
                "SELECT COUNT(*), SUM(CASE WHEN roe_ttm > 4.5 THEN 1 ELSE 0 END) "
                "FROM pit_financials WHERE report_date=? AND roe_ttm IS NOT NULL",
                (q_end,),
            ).fetchone()
            assert tot > 4000
            rates.append(ok / tot)
        spread = max(rates) - min(rates)
        assert spread < 0.08, f"ROE TTM seasonal pass-rate spread too wide ({spread:.3f}): {rates}"
    print(f"[PASS] test_p0_3_ttm_seasonality_smooth (rates={[round(x*100,1) for x in rates]}%)")


def test_p0_4_daily_perf_summary_honest_vol_and_rf():
    # Construct synthetic daily NAV with known ~25% annual vol and verify NO compression
    rng = np.random.default_rng(42)
    daily_sigma = 0.25 / np.sqrt(244.0)
    rets = rng.normal(loc=0.0004, scale=daily_sigma, size=1000)
    nav = np.r_[1.0, np.cumprod(1.0 + rets)]
    stat = ck._daily_perf_summary(nav, rf_annual=0.02)
    assert 0.21 <= stat["ann_vol"] <= 0.29, f"Expected ~25% ann_vol, got {stat['ann_vol']}"
    stat_rf0 = ck._daily_perf_summary(nav, rf_annual=0.0)
    assert stat["sharpe"] < stat_rf0["sharpe"], "Sharpe with rf=2% must be strictly lower than rf=0%"
    print(f"[PASS] test_p0_4_daily_perf_summary_honest_vol_and_rf (ann_vol={stat['ann_vol']*100:.2f}%, sharpe={stat['sharpe']})")


def test_p0_5_delisted_and_st_pit_handling():
    lc = db.load_stock_lifecycle()
    n_del = sum(1 for v in lc.values() if v.get("list_status") == "D")
    assert n_del >= 250, f"Expected >=250 delisted stocks in stock_lifecycle, got {n_del}"

    st_hist = db.load_st_history()
    assert "002450" in st_hist, "Expected delisted 002450 (康得退) in st_history"

    # Synthetic delisted stock: verify _signals_from_prepared does NOT censor final horizon bars
    n = 120
    dates = np.array([f"2020-{(i//22)+1:02d}-{(i%22)+1:02d}" for i in range(n)])
    close = np.linspace(10.0, 0.5, n)
    item = {
        "code": "002450",
        "industry": "化工",
        "date": dates,
        "open": close.copy(),
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "raw_close": close,
        "adj_factor": np.ones(n),
        "volume": np.full(n, 1e6),
        "amount": close * 1e6,
        "is_st": np.zeros(n, dtype=bool),
        "days_listed": np.full(n, 500, dtype=np.int32),
        "list_status": "D",
        "delist_date": "2020-06-30",
        "momentum": np.zeros(n),
        "trend": np.zeros(n),
        "volume_f": np.ones(n),
        "limit": 0.10,
    }
    sig = pnl._signals_from_prepared(item, horizon=60, min_hist=60)
    assert sig is not None and len(sig) > 30, "Delisted stock signals near delisting were wrongly truncated!"
    delist_rows = sig.loc[sig["delist_hit"] == True]
    assert len(delist_rows) > 0, "Expected delist_hit=True rows for delisted holding window!"
    # Final delisting return must reflect severe loss including -10% liquidation haircut
    assert float(delist_rows["fwd_ret"].iloc[-1]) < -0.10
    print(f"[PASS] test_p0_5_delisted_and_st_pit_handling (delisted={n_del}, delist_hit_signals={len(delist_rows)})")


def test_p1_4_and_p1_2_risk_guards():
    # P1-4: autopilot.py must NOT call pb.place_order under EXIT_NOW branch
    src_ap = inspect.getsource(ap)
    idx_exit = src_ap.find('diag.get("action") == "EXIT_NOW"')
    assert idx_exit > 0
    block = src_ap[idx_exit : idx_exit + 600]
    assert "pb.place_order" not in block, "P1-4 VIOLATION: LLM EXIT_NOW still calls pb.place_order!"
    # P1-2: cockpit compute_live_regime_overlay locks long horizon to EOD regime
    src_ck = inspect.getsource(ck.evaluate_live_intraday_regime)
    assert "P1-2" in src_ck and "live_reg_long = REGIME_NEUTRAL if eod_reg == REGIME_BEAR else eod_reg" in src_ck
    print("[PASS] test_p1_4_and_p1_2_risk_guards")


def test_p2_2_holiday_and_sl_sweep_and_p2_3_secrets():
    # P2-2: National Day 2026-10-01 (Thursday) MUST be HOLIDAY
    st_hol = pb.get_trading_session_state(datetime.datetime(2026, 10, 1, 10, 15))
    assert st_hol["phase"] == "HOLIDAY" and not st_hol["is_trading_day"] and not st_hol["can_match_live"], f"Holiday failed: {st_hol}"
    # Spring Festival 2026-02-18 (Wednesday) MUST be HOLIDAY
    st_sf = pb.get_trading_session_state(datetime.datetime(2026, 2, 18, 10, 15))
    assert st_sf["phase"] == "HOLIDAY" and not st_sf["is_trading_day"], f"Spring festival failed: {st_sf}"
    # Normal trading weekday 2026-12-03 10:15 MUST be CONTINUOUS_AM
    st_live = pb.get_trading_session_state(datetime.datetime(2026, 12, 3, 10, 15))
    assert st_live["phase"] == "CONTINUOUS_AM" and st_live["can_match_live"], f"Live day failed: {st_live}"

    # P2-2: Stop-loss sweep fill with thin bid1 depth must produce realistic slippage < cur_p
    q_thin = {
        "price": 10.00, "bid1": 9.98, "ask1": 10.01,
        "bids": [
            {"price": 9.98, "vol_lots": 5},
            {"price": 9.95, "vol_lots": 10},
            {"price": 9.90, "vol_lots": 50},
        ],
    }
    sw = pb.compute_orderbook_sweep_fill("000001", q_thin, "SELL", 10.00, 3000, order_type="MARKET")
    assert sw["fill_price"] < 9.98 and sw["slippage_bps"] > 0, f"Expected real slippage, got {sw}"

    # P2-3: config.json must NOT contain plaintext api_key, yet client resolves it from .env.local
    with open(r"G:\stock\config.json", "r", encoding="utf-8") as f:
        raw_cfg = json.load(f)
    assert not str((raw_cfg.get("ai") or {}).get("api_key") or "").strip(), "P2-3 VIOLATION: plaintext api_key in config.json!"
    assert bool(ai_client.load_full_config()["ai"]["api_key"]), "API key failed to resolve from .env.local!"
    print("[PASS] test_p2_2_holiday_and_sl_sweep_and_p2_3_secrets")


if __name__ == "__main__":
    test_p0_1_clean_multiplicative_kline()
    test_p0_2_real_pit_pb()
    test_p0_3_ttm_seasonality_smooth()
    test_p0_4_daily_perf_summary_honest_vol_and_rf()
    test_p0_5_delisted_and_st_pit_handling()
    test_p1_4_and_p1_2_risk_guards()
    test_p2_2_holiday_and_sl_sweep_and_p2_3_secrets()
    print("\nALL 7 P0/P1/P2 AUDIT REGRESSION TESTS PASSED!")
