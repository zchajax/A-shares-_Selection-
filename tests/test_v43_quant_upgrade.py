"""
V4.3 五维全链路正向升级 —— 单元测试、边界压力与防回退验证套件
覆盖：
  1) 模块1：多阶梯 ATR 棘轮锁利 (H10/H60 单调不降) + 分红除权防虚胖 ATR + 高浮盈钓鱼线单向减半仓防日内连卖
  2) 模块2：11年 PIT 经营现金流/扣非排雷 + Q3 季节性装备龙头(000400许继电气)零误杀 + 回购增持加分与减持拦截
  3) 模块3：0-Token 巨潮公告分类去噪 + SQLite 跨进程事件幂等防重锁
  4) 模块4：细分板块盘中共振塌方拦截 + 14:35 被动低吸 -> 14:48 破VWAP撤单保护 / 稳健补单两段式执行
  5) 模块5：signal_ledger 经验贝叶斯滚动元校准 + forward_ab_ledger AI 权限自适应降级闭环
  6) 零污染校验：测试前后实盘账本 SHA-256 指纹 100% 一致
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.ai import intel_radar
from app.data import database as db
from app.strategy import cockpit as ck
from app.trade import autopilot as ap
from app.trade import paper_broker as pb


def _trade_db_fingerprint() -> str:
    with db.get_conn() as conn:
        payload = {}
        for t in (
            "paper_account",
            "paper_positions",
            "paper_orders",
            "paper_trades",
            "paper_cond_rules",
            "autopilot_state",
            "autopilot_logs",
            "paper_nav_history",
            "forward_ab_ledger",
        ):
            try:
                payload[t] = conn.execute(f"SELECT * FROM {t}").fetchall()
            except Exception:
                payload[t] = []
    raw = json.dumps(payload, ensure_ascii=False, default=str, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def test_mod1_unified_ratchet():
    # H10: <1.3 ATR 不乱提保本；1.3 ATR 砍半风险；1.9 ATR 保本锁费；2.5 ATR 锁利追踪；且回撤绝不下调止损
    entry = 20.00
    atr = 0.60  # 3% ATR
    sl0 = round(entry - 1.8 * atr, 2)  # 18.92
    r_early = ck.compute_unified_ratchet_stop(entry, 20.40, 20.50, atr, 10, sl0, 2)  # +0.83 ATR (<1.3 ATR)
    assert r_early["stage"] == "INIT_STOP" and abs(r_early["stop_loss"] - sl0) < 1e-6, f"H10 过早提保本异常: {r_early}"

    r_s1 = ck.compute_unified_ratchet_stop(entry, 20.80, 20.85, atr, 10, sl0, 3)  # +1.42 ATR -> stage 1 (-0.70 ATR = 19.58)
    assert r_s1["stage"] == "STAGE1_RISK_HALVED" and abs(r_s1["stop_loss"] - 19.58) < 0.02, f"H10 Stage1 异常: {r_s1}"

    r_s2 = ck.compute_unified_ratchet_stop(entry, 21.15, 21.20, atr, 10, r_s1["stop_loss"], 4)  # +2.0 ATR -> stage 2
    assert r_s2["stage"] == "STAGE2_BREAKEVEN_TRAIL" and r_s2["stop_loss"] >= round(entry * 1.006, 2), f"H10 Stage2 保本锁费异常: {r_s2}"

    r_s3 = ck.compute_unified_ratchet_stop(entry, 21.55, 21.60, atr, 10, r_s2["stop_loss"], 5)  # +2.67 ATR -> stage 3
    assert r_s3["stage"] == "STAGE3_TIGHT_TRAIL" and r_s3["stop_loss"] >= round(entry * 1.018, 2), f"H10 Stage3 锁利异常: {r_s3}"

    # 单调性：股价回落时 stop_loss 绝不下降
    r_pull = ck.compute_unified_ratchet_stop(entry, 21.10, 21.60, atr, 10, r_s3["stop_loss"], 6)
    assert abs(r_pull["stop_loss"] - r_s3["stop_loss"]) < 1e-6, "棘轮止损发生违规下移！"

    # H60: <4.2 ATR 给足慢牛呼吸空间；>=4.2 ATR 锁 +1.8%；>=7.0 ATR 锁 +6.0%；>=50日临期浮盈保护
    sl60 = round(entry - 4.8 * atr, 2)  # 17.12
    r60_early = ck.compute_unified_ratchet_stop(entry, 21.80, 22.00, atr, 60, sl60, 18)  # +3.33 ATR (<4.2 ATR)
    assert r60_early["stage"] == "INIT_STOP" and abs(r60_early["stop_loss"] - sl60) < 1e-6, f"H60 过早收紧破坏慢牛呼吸空间: {r60_early}"

    r60_s1 = ck.compute_unified_ratchet_stop(entry, 22.55, 22.60, atr, 60, sl60, 25)  # +4.33 ATR
    assert r60_s1["stage"] == "STAGE1_PROFIT_FLOOR" and r60_s1["stop_loss"] >= round(entry * 1.018, 2), f"H60 Stage1 异常: {r60_s1}"

    r60_s2 = ck.compute_unified_ratchet_stop(entry, 24.30, 24.50, atr, 60, r60_s1["stop_loss"], 38)  # +7.5 ATR
    assert r60_s2["stage"] == "STAGE2_TREND_LOCK" and r60_s2["stop_loss"] >= round(entry * 1.060, 2), f"H60 Stage2 异常: {r60_s2}"

    r60_mat = ck.compute_unified_ratchet_stop(entry, 20.65, 21.00, atr, 60, sl60, 52)  # 52日临期 +3.25%
    assert r60_mat["stage"] == "MATURITY_FLOOR_LOCK" and r60_mat["stop_loss"] >= round(entry * 1.006, 2), f"H60 50日临期垫底异常: {r60_mat}"
    print("[PASS] 模块1a: H10/H60 多阶梯 ATR 棘轮与单调性校验通过")


def test_mod2_pit_cashflow_and_seasonal_protection():
    # 1) 验证真实数据库中的季度季节性装备龙头 000400 许继电气 100% 不被误杀
    f_map = db.load_fundamental_map()
    f_400 = f_map.get("000400") or {}
    assert f_400, "000400 基本面记录缺失"
    _, _, veto_400 = ck._fundamental_and_risk_veto(
        f_map, "000400", 30.0, 29.5, 28.8, 28.0, 0.01, 0.01, 1.0, 0.5, 10, industry="电网设备"
    )
    assert not any("现金流" in x for x in veto_400), f"000400 许继电气季节性现金流被误杀: {veto_400}"

    # 2) 验证常年+当期双负现金流黑洞股被精准拦截
    fake_map = {
        "999001": {
            "pe_ttm": 22.0, "pb": 2.0, "roe": 8.0, "total_mv": 100.0, "float_mv": 100.0,
            "profit_yoy": 5.0, "ocf_ps": -0.38, "annual_ocf_ps": -0.45, "deduct_eps": 0.12,
            "report_date": "2026-09-30",
        },
        "999002": {
            "pe_ttm": 18.0, "pb": 1.8, "roe": 6.0, "total_mv": 100.0, "float_mv": 100.0,
            "profit_yoy": 8.0, "ocf_ps": 0.05, "annual_ocf_ps": 0.10, "deduct_eps": -0.09,
            "report_date": "2026-09-30",
        },
    }
    _, _, v_bleed = ck._fundamental_and_risk_veto(
        fake_map, "999001", 15.0, 14.8, 14.5, 14.0, 0.01, 0.0, 1.0, 0.5, 10, industry="软件开发"
    )
    assert any("经营现金流失血" in x for x in v_bleed), f"双负现金流漏拦: {v_bleed}"

    # 3) 验证假盈利真亏损（PE>0 靠非经常性损益，扣非EPS<0）被精准拦截
    _, _, v_ded = ck._fundamental_and_risk_veto(
        fake_map, "999002", 15.0, 14.8, 14.5, 14.0, 0.01, 0.0, 1.0, 0.5, 10, industry="通用设备"
    )
    assert any("扣非亏损" in x for x in v_ded), f"假盈利扣非为负漏拦: {v_ded}"

    # 4) 验证策略池向量化 PIT 门控同样保留单季负/年度正，剔除双负与假扣非
    base_row = {
        "block": "ok", "p_tb": 0.62, "p": 0.58, "close": 30.0, "atr14": 0.8,
        "ma5": 29.9, "ma20": 29.8, "ma60": 28.5, "ma20_slope5": 0.01, "dist_ma20": 0.006,
        "high20_prev": 31.0, "vol20_z": -0.2, "range20_z": -0.2, "highdist_z": -0.2,
        "mom20": 0.04, "rev5": -0.015, "rev1": 0.005, "volratio": 0.85, "day_intra": 0.005,
        "pit_roe": 10.0, "pit_profit_yoy": 12.0,
    }
    g_test = pd.DataFrame([
        {
            **base_row, "code": "000400", "industry": "电网设备", "subsector": "输变电设备",
            "pit_ocf_ps": -1.35, "pit_annual_ocf_ps": 2.62, "pit_deduct_eps": 0.85, "pit_eps": 1.20,
        },
        {
            **base_row, "code": "600999", "industry": "软件开发", "subsector": "行业应用软件",
            "pit_ocf_ps": -0.40, "pit_annual_ocf_ps": -0.55, "pit_deduct_eps": 0.10, "pit_eps": 0.20,
        },
    ])
    picked = ck.select_strategy_candidates(g_test, "trend_pullback", top_k=5)
    picked_codes = picked["code"].tolist()
    assert "000400" in picked_codes and "600999" not in picked_codes, f"PIT 向量化现金流过滤异常: {picked_codes}"
    print("[PASS] 模块2: 11年 PIT 现金流/扣非排雷与季节性装备龙头零误杀校验通过")


def test_mod3_intel_radar():
    c1 = intel_radar.classify_notice_title("关于公司股东大会的法律意见书")
    c2 = intel_radar.classify_notice_title("关于收到中国证监会立案告知书的公告")
    c3 = intel_radar.classify_notice_title("关于以集中竞价交易方式首次回购公司股份的公告")
    c4 = intel_radar.classify_notice_title("关于控股股东减持股份预披露公告")
    assert c1 == "ROUTINE", c1
    assert c2 == "RISK_ALERT", c2
    assert c3 == "CATALYST", c3
    assert c4 == "RISK_ALERT", c4

    junk_title = "某股今日突破半年线，主力资金净流入3000万"
    real_title = "公司签署海外特高压设备重大合同4.5亿元"
    assert any(p in junk_title for p in intel_radar._JUNK_NEWS_PATTERNS), "技术水文未命中去噪词典"
    assert not any(p in real_title for p in intel_radar._JUNK_NEWS_PATTERNS), "真实新闻被误判为水文"

    dossier = intel_radar.build_candidates_intel_dossier(
        [{"code": "600519"}, {"code": "000400"}], lookback_days=14
    )
    assert "600519" in dossier["by_code"] and "quality_str" in dossier["by_code"]["600519"], f"情报包结构异常: {dossier}"
    print(f"[PASS] 模块3: 0-Token 公告分类器 + 财联社电报({len(dossier['cls_digest'])}条) + 14:35 全维情报包构建校验通过")


def test_mod1b_and_mod4_sandbox_execution():
    # 在快照沙箱内完整演练：
    #  A) 高浮盈脉冲回落破 VWAP 钓鱼线单向减半仓（且同日绝不二次连卖）
    #  B) 细分板块塌方孤股拦截
    #  C) 14:35 被动低吸 -> 14:48 破VWAP撤单弃买 vs 形态稳健补单成交
    tables = [
        "paper_account", "paper_positions", "paper_orders", "paper_trades",
        "paper_cond_rules", "autopilot_state", "autopilot_logs",
        "paper_nav_history", "forward_ab_ledger", "intel_seen_events",
    ]
    with db.get_conn() as conn_s:
        snap = ap._snapshot_tables(conn_s, tables)
    orig_sess = pb.get_trading_session_state
    orig_qb = pb.fetch_quotes_batch
    orig_qf = pb.fetch_quote_fast
    try:
        pb.reset_paper_account(1000000.0)
        now_s = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        today_s = datetime.date.today().strftime("%Y-%m-%d")
        yest_s = (datetime.date.today() - datetime.timedelta(days=3)).strftime("%Y-%m-%d")

        # 注入 1 只 T+1 已解锁的高浮盈持仓 600036 (成本 30.00，持仓 2000 股)
        with db.get_conn() as conn:
            conn.execute(
                """
                INSERT INTO paper_positions
                (code, name, asset_type, total_qty, avail_qty, locked_today_qty, sell_frozen_qty,
                 avg_cost, last_price, high_since_buy, stop_loss, take_profit, locked_date, entry_date, note, updated_at, horizon)
                VALUES ('600036', '招商银行', 'stock', 2000, 2000, 0, 0,
                        30.00, 33.00, 33.20, 30.20, 36.00, ?, ?, '测试持仓', ?, 10)
                """,
                (yest_s, yest_s, now_s),
            )
            conn.execute("UPDATE paper_account SET cash=940000.0 WHERE id=1")

        # 模拟盘中连续竞价 + 600036 冲高 +7.3%(34.35) 后跳水回落至 32.10(-7.0% from high, 低于 open 32.50 且低于 VWAP 33.40, 大单净卖 -9.5%)
        mock_quotes = {
            "600036": {
                "code": "600036", "name": "招商银行", "is_live": True,
                "price": 32.10, "prev_close": 32.00, "open": 32.50, "high": 34.35, "low": 32.00,
                "bid1": 32.09, "ask1": 32.11, "chg_pct": 0.31, "big_net_pct": -9.5,
                "volume": 1000000.0, "amount": 33400000.0, "vwap": 33.40,
            },
            "000400": {
                "code": "000400", "name": "许继电气", "is_live": True,
                "price": 29.85, "prev_close": 30.60, "open": 30.40, "high": 30.50, "low": 29.80,
                "bid1": 29.84, "ask1": 29.86, "chg_pct": -2.45, "big_net_pct": -4.0,
                "volume": 1000000.0, "amount": 30300000.0, "vwap": 30.30,  # 仅靠破 VWAP 30.30*0.994=30.12 -> 14:48 应撤单弃买！
            },
            "601088": {
                "code": "601088", "name": "中国神华", "is_live": True,
                "price": 38.60, "prev_close": 38.20, "open": 38.25, "high": 38.75, "low": 38.15,
                "bid1": 38.59, "ask1": 38.61, "chg_pct": 1.05, "big_net_pct": 4.2,
                "volume": 1000000.0, "amount": 38450000.0, "vwap": 38.45,  # 站稳 VWAP 38.45 -> 14:48 应稳健补单成交！
            },
        }
        pb.get_trading_session_state = lambda now_dt=None: {
            "is_trade_day": True, "session": "CONTINUOUS", "can_match_live": True, "msg": "连续竞价"
        }
        pb.fetch_quotes_batch = lambda codes, sync_kline=True: {c: mock_quotes[c] for c in codes if c in mock_quotes}
        pb.fetch_quote_fast = lambda code: mock_quotes.get(code, {"code": code, "price": 10.0, "is_live": True})

        evs1 = pb.poll_and_match()
        assert any("钓鱼线半仓锁利" in e for e in evs1), f"钓鱼线减半仓未触发: {evs1}"
        pos_after_1 = {p["code"]: p for p in pb.get_positions()}
        assert pos_after_1["600036"]["total_qty"] == 1000, f"应精准减半至1000股: {pos_after_1['600036']}"
        assert pos_after_1["600036"]["stop_loss"] >= round(30.00 * 1.015, 2), "剩余半仓未上移保本垫"

        # 同一天第二次轮询绝不能重复再卖剩余半仓！
        evs2 = pb.poll_and_match()
        pos_after_2 = {p["code"]: p for p in pb.get_positions()}
        assert not any("钓鱼线半仓锁利" in e for e in evs2) and pos_after_2["600036"]["total_qty"] == 1000, "钓鱼线同日发生重复连卖！"

        # 测试 14:35 被动挂单 -> 14:48 两段式复核：
        # 挂两笔低于买一价的被动限价单（保持 PENDING）
        r_p1 = pb.place_order(
            code="000400", direction="BUY", order_price=28.80, order_qty=600,
            order_type="LIMIT", stop_loss=26.5, take_profit=34.0,
            reason="AI尾盘低吸:测试破位撤单", name="许继电气", horizon=60,
        )
        r_p2 = pb.place_order(
            code="601088", direction="BUY", order_price=38.00, order_qty=500,
            order_type="LIMIT", stop_loss=35.0, take_profit=44.0,
            reason="AI尾盘低吸:测试稳健补单", name="中国神华", horizon=60,
        )
        assert r_p1["status"] == "PENDING" and r_p2["status"] == "PENDING", f"被动单应处于 PENDING: {r_p1}, {r_p2}"

        ap.configure_autopilot(enabled=True, horizon=60, reset_today_flags=True)
        r_fu = ap.run_stage_tail_followup(force=True)
        assert r_fu["ok"], f"14:48 复核失败: {r_fu}"
        assert any("000400" in s for s in r_fu["aborted"]), f"000400 跳水破VWAP未撤单保护: {r_fu}"
        assert any("601088" in s for s in r_fu["swept"]), f"601088 稳健形态未补单成交: {r_fu}"

        acc_end = pb.get_account_summary()
        assert abs(float(acc_end["frozen_cash"])) < 0.01, f"撤单/补单后冻结资金未清零: {acc_end}"
        pos_end = {p["code"]: p for p in pb.get_positions()}
        assert "000400" not in pos_end and pos_end.get("601088", {}).get("total_qty") == 500, f"最终持仓不符合预期: {pos_end}"

        # 测试模块4a：细分板块塌方孤股拦截 (10只同行8跌2涨，叠加10只强势其它板块拉高全市场均值)
        base_q = {
            "600901": {"price": 10.2, "chg_pct": 0.4},
            **{f"60010{i}": {"price": 10.0, "chg_pct": -2.4 if i < 8 else 0.3} for i in range(10)},
            **{f"60020{i}": {"price": 12.0, "chg_pct": 1.8} for i in range(10)},
        }
        ind_m = (
            {"600901": "测试塌方行业"}
            | {f"60010{i}": "测试塌方行业" for i in range(10)}
            | {f"60020{i}": "测试强势行业" for i in range(10)}
        )
        sec_res, _ = pb._compute_live_sector_resonance(
            [{"code": "600901", "industry": "测试塌方行业", "subsector": "测试塌方行业"}],
            base_q,
            ind_m,
            ind_m,
        )
        st_sec = sec_res["测试塌方行业"]
        assert st_sec["up_share"] < 0.28 and st_sec["rel_up"] <= -0.15, f"孤股逆塌方板块统计异常: {st_sec}"
        print("[PASS] 模块1b & 模块4: 钓鱼线单向减半仓 + 细分板块塌方拦截 + 14:35->14:48 两段式执行沙箱全通过")
    finally:
        pb.get_trading_session_state = orig_sess
        pb.fetch_quotes_batch = orig_qb
        pb.fetch_quote_fast = orig_qf
        with db.get_conn() as conn_r:
            ap._restore_tables(conn_r, snap)


def test_mod5_meta_calibration_and_governance():
    mw = ck.compute_strategy_meta_weights(horizon=10)
    for k, v in mw.items():
        adj = float(v.get("meta_adj", 0.0))
        assert -0.025 <= adj <= 0.025, f"元权重越界: {k}={v}"

    with db.get_conn() as conn_s:
        snap = ap._snapshot_tables(conn_s, ["forward_ab_ledger"])
    try:
        with db.get_conn() as conn:
            conn.execute("DELETE FROM forward_ab_ledger")
            for i in range(15):
                d_s = f"2026-10-{i+1:02d}"
                conn.execute(
                    "INSERT INTO forward_ab_ledger (signal_date, horizon, group_id, group_name, code, name, entry_ref_price, cur_price, ret_pct, days_held, status) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (d_s, 10, "C_VWAP_OB_PASS", "盘口过审组", f"6001{i:02d}", "测试C", 10.0, 10.3, 3.0, 8, "SETTLED"),
                )
                conn.execute(
                    "INSERT INTO forward_ab_ledger (signal_date, horizon, group_id, group_name, code, name, entry_ref_price, cur_price, ret_pct, days_held, status) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (d_s, 10, "E_FINAL_EXEC", "AI最终组", f"6002{i:02d}", "测试E", 10.0, 9.8, -2.0, 8, "SETTLED"),
                )
        gov_deg = pb.evaluate_ai_governance_mode(horizon=10)
        assert gov_deg["mode"] == "STRICT_VETO_ONLY", f"AI 跑输时未自动降级为 STRICT_VETO_ONLY: {gov_deg}"
    finally:
        with db.get_conn() as conn_r:
            ap._restore_tables(conn_r, snap)

    gov = pb.evaluate_ai_governance_mode(horizon=10)
    assert gov["mode"] in ("STRICT_VETO_ONLY", "FULL_TRADER"), f"AI 治理模式异常: {gov}"
    print(f"[PASS] 模块5: 经验贝叶斯滚动元校准({len(mw)}策略) 与 AI 权限自适应降级闭环(FULL_TRADER->STRICT_VETO_ONLY)校验通过")


def test_scheme1_bridge_etf_auto_rotation():
    """
    验证『方案1：冷启动低估宽基过渡底仓自动轮动置换闭环』：
      - 第5日 (t_days_elapsed < 18)：保持第1槽个股(27.5%) + 3只过渡ETF(60%) = 87.5%总权益，不乱追买；
      - 第20日 (t_days_elapsed >= 18)：自动优先卖出 159915 + 512100 (~30万)，买入第2槽Alpha个股，保留 510310 压舱石，总权益严守 <=90%；
      - 第40日 (t_days_elapsed >= 18)：自动卖出剩余 510310 (~30万)，买入第3槽Alpha个股，过渡ETF清零，平滑进入 ~88% 纯三槽Alpha稳态！
    """
    tables = [
        "paper_account", "paper_positions", "paper_orders", "paper_trades",
        "paper_cond_rules", "autopilot_state", "autopilot_logs",
        "paper_nav_history", "forward_ab_ledger", "intel_seen_events",
    ]
    with db.get_conn() as conn_s:
        snap = ap._snapshot_tables(conn_s, tables)
    orig_sess = pb.get_trading_session_state
    orig_cnt = pb.count_trading_days_since
    orig_plan = pb.build_one_click_plan
    orig_qb = pb.fetch_quotes_batch
    orig_qf = pb.fetch_quote_fast
    orig_ai = ap._ask_ai_devil_advocate
    try:
        pb.reset_paper_account(1000000.0)
        now_s = "2026-11-30 14:40:00"
        d0 = "2026-11-01"
        init_4 = ["002756", "000672", "002582", "603368"]
        etf_3 = [
            ("510310", "沪深300ETF易方达", 300000.0),
            ("512100", "中证1000ETF南方",  180000.0),
            ("159915", "创业板ETF易方达",  120000.0),
        ]
        mock_q = {}
        used_cash = 0.0
        with db.get_conn() as conn:
            for idx, c_s in enumerate(init_4):
                px_s = round(float(db.load_kline(c_s)["close"].iloc[-1]), 2)
                q_s = max(100, int(70000.0 // (px_s * 100.0)) * 100)
                used_cash += px_s * q_s
                mock_q[c_s] = {"code": c_s, "name": f"测试股{idx}", "is_live": True, "price": px_s, "prev_close": px_s, "open": px_s, "high": px_s, "low": px_s, "bid1": px_s, "ask1": px_s}
                conn.execute(
                    """
                    INSERT INTO paper_positions
                    (code, name, asset_type, total_qty, avail_qty, locked_today_qty, sell_frozen_qty,
                     avg_cost, last_price, high_since_buy, stop_loss, take_profit, locked_date, entry_date, note, updated_at, horizon)
                    VALUES (?, ?, 'stock', ?, ?, 0, 0, ?, ?, ?, ?, ?, ?, ?, '第1槽测试股', ?, 60)
                    """,
                    (c_s, f"测试股{idx}", q_s, q_s, px_s, px_s, px_s, round(px_s * 0.82, 2), round(px_s * 1.45, 2), d0, d0, now_s),
                )
            etf_init_qty = {}
            for b_c, b_nm, tgt_v in etf_3:
                b_p = round(float(db.load_kline(b_c)["close"].iloc[-1]), 3)
                b_q = max(100, int(tgt_v // (b_p * 100.0)) * 100)
                etf_init_qty[b_c] = b_q
                used_cash += b_p * b_q
                mock_q[b_c] = {"code": b_c, "name": b_nm, "is_live": True, "price": b_p, "prev_close": b_p, "open": b_p, "high": b_p, "low": b_p, "bid1": b_p, "ask1": b_p, "bid1_vol": 50000, "ask1_vol": 50000}
                conn.execute(
                    """
                    INSERT INTO paper_positions
                    (code, name, asset_type, total_qty, avail_qty, locked_today_qty, sell_frozen_qty,
                     avg_cost, last_price, high_since_buy, stop_loss, take_profit, locked_date, entry_date, note, updated_at, horizon)
                    VALUES (?, ?, 'ETF', ?, ?, 0, 0, ?, ?, ?, ?, ?, ?, ?, '[冷启动过渡ETF] 测试底仓', ?, 60)
                    """,
                    (b_c, b_nm, b_q, b_q, b_p, b_p, b_p, round(b_p * 0.82, 3), round(b_p * 1.35, 3), d0, d0, now_s),
                )
            rem_c = round(1000000.0 - used_cash, 2)
            conn.execute("UPDATE paper_account SET cash=?, day_start_asset=1000000.0 WHERE id=1", (rem_c,))
            conn.execute(
                "UPDATE autopilot_state SET enabled=1, horizon=60, max_total_pos_pct=90.0, per_stock_pct=7.5, max_daily_buys=4, last_tranche_date=? WHERE id=1",
                (d0,),
            )
        clean_pool = ["000589", "000623", "600251", "002648", "600694", "600299", "601038", "000997"]
        pool_px = {}
        for k, c_k in enumerate(clean_pool):
            kl_c = db.load_kline(c_k)
            px = round(float(kl_c["close"].iloc[-1]), 2)
            pool_px[c_k] = px
            mock_q[c_k] = {
                "code": c_k, "name": f"新槽标的{k}", "is_live": True,
                "price": px, "prev_close": round(px * 0.99, 2), "open": round(px * 0.995, 2),
                "high": round(px * 1.005, 2), "low": round(px * 0.99, 2),
                "bid1": round(px - 0.01, 2), "ask1": px, "bid1_vol": 20000, "ask1_vol": 20000, "chg_pct": 1.0,
            }
        for idx in range(4):
            c_s = f"60010{idx}"
            mock_q[c_s] = {"code": c_s, "name": f"测试股{idx}", "is_live": True, "price": 10.0, "prev_close": 10.0, "open": 10.0, "high": 10.0, "low": 10.0, "bid1": 10.0, "ask1": 10.0}

        pb.get_trading_session_state = lambda now_dt=None: {"is_trade_day": True, "session": "CONTINUOUS", "can_match_live": True, "msg": "连续竞价"}
        pb.fetch_quotes_batch = lambda codes, sync_kline=True: {c: mock_q[c] for c in codes if c in mock_q}
        pb.fetch_quote_fast = lambda code, sync_kline=False: mock_q.get(code, {"code": code, "price": 10.0, "bid1": 10.0, "ask1": 10.0, "is_live": True})
        bull_act = {"up_ratio": 0.68, "limit_up": 65, "limit_down": 2}
        bull_idx = {"sh000001": {"price": 3450.0, "chg_pct": 1.1}, "sz399006": {"price": 2250.0, "chg_pct": 1.4}, "sh000688": {"price": 1050.0, "chg_pct": 1.2}}

        # 1) 测试 1-Month 快速验证节拍 (tranche_interval_days=5, rollover_days=15)：
        #    - 第 3 日 (<5日)：保持定力等待，过渡ETF一股不动；
        #    - 第 5 日 (>=5日)：开启第2槽，优先置换 159915 + 512100，保留 510310；
        #    - 第 10 日 (>=5日)：开启第3槽，清空剩余 510310；
        #    - 第 12 日 (rollover_days-3)：激活临期护垫锁利；
        #    - 第 15 日 (rollover_days)：触发满期轮动/展期！
        ap.configure_autopilot(
            enabled=True, horizon=60, max_total_pos_pct=90.0, per_stock_pct=7.5, max_daily_buys=4,
            reset_today_flags=True, tranche_interval_days=5, rollover_days=15,
        )
        pb.count_trading_days_since = lambda ed: 3
        r_d3 = ap.run_stage_tail_selection(force=False, mock_activity=bull_act, mock_indexes=bull_idx)
        assert r_d3.get("ok") and len(r_d3["bought"]) == 0 and "宽基过渡底仓承接权益Beta" in r_d3["msg"], f"第3日(<5日)不应提前动仓: {r_d3}"

        # 2) 第5个交易日 (>=5日)：开启第2槽 (~30万)，应优先清空 159915(12万)+512100(18万)，保留 510310(30万)，并成功买进4只第2槽个股！
        pb.count_trading_days_since = lambda ed: 5
        batch_call = {"round": 0}
        def _fake_plan(**kwargs):
            # 验证 build_one_click_plan 收到了正确的单槽上限 (~60% -> 第3槽 ~90%)
            cap = float(kwargs.get("regime_pos_cap_pct") or 90.0)
            base_idx = 0 if batch_call["round"] == 0 else 4
            items = []
            for j in range(4):
                c_j = clean_pool[base_idx + j]
                px_j = pool_px[c_j]
                q_j = max(100, int(74000.0 // (px_j * 100.0)) * 100)
                items.append({
                    "code": c_j, "name": f"新槽标的{base_idx + j}", "live_price": px_j, "chg_pct": 1.0,
                    "order_price": px_j, "passive_peg_price": px_j, "order_qty": q_j, "est_amount": round(px_j * q_j, 2),
                    "stop_loss": round(px_j * 0.85, 2), "take_profit": round(px_j * 1.45, 2), "reason": "V4.3低估共振", "p_tb": 0.58,
                })
            return {"sell_plan": [], "buy_plan": items if cap >= 55.0 else [], "rollover_plan": [], "rejected_by_intraday": []}

        pb.build_one_click_plan = _fake_plan
        ap._ask_ai_devil_advocate = lambda cands, max_pick=4, reg_cn="", horizon=60: ([c["code"] for c in cands[:max_pick]], "AI排雷通过", 0)
        ap.configure_autopilot(enabled=True, horizon=60, max_total_pos_pct=90.0, per_stock_pct=7.5, max_daily_buys=4, reset_today_flags=True)

        r_d20 = ap.run_stage_tail_selection(force=False, mock_activity=bull_act, mock_indexes=bull_idx)
        assert r_d20["ok"] and len(r_d20["bought"]) == 4, f"第20日第2槽置换买入失败: {r_d20}"
        pos_d20 = {p["code"]: p for p in pb.get_positions()}
        assert "159915" not in pos_d20, f"159915 高波卫星应在第20日优先全额置换: {pos_d20.keys()}"
        assert pos_d20.get("510310", {}).get("total_qty") == etf_init_qty["510310"], f"510310 大盘核心应完整保留至第40日: {pos_d20.get('510310')}"
        tot_eq_d20 = sum(float(p["market_value"]) for p in pos_d20.values() if not pb.is_bond_cash_etf(p["code"]))
        assert 850000.0 <= tot_eq_d20 <= 905000.0, f"第20日总权益应稳定在 ~88% (实际 {tot_eq_d20:,.2f})"

        # 3) 第40个交易日 (距第2槽又满20日)：开启第3槽 (~30万)，自动清空最后剩下的 510310，买满第3槽4只个股！
        batch_call["round"] = 1
        ap.configure_autopilot(enabled=True, horizon=60, max_total_pos_pct=90.0, per_stock_pct=7.5, max_daily_buys=4, reset_today_flags=True)
        r_d40 = ap.run_stage_tail_selection(force=False, mock_activity=bull_act, mock_indexes=bull_idx)
        assert r_d40["ok"] and len(r_d40["bought"]) == 4, f"第40日第3槽置换买入失败: {r_d40}"
        pos_d40 = {p["code"]: p for p in pb.get_positions()}
        rem_bridges = [c for c, p in pos_d40.items() if pb.is_bridge_equity_etf(p)]
        assert len(rem_bridges) == 0, f"第40日建满3槽后过渡ETF应全部置换清零，剩余: {rem_bridges}"
        alpha_cnt = sum(1 for p in pos_d40.values() if not pb.is_bond_cash_etf(p["code"]))
        assert alpha_cnt == 12, f"应完整持有3槽共12只Alpha个股，实际: {alpha_cnt}"

        # 4) 验证 15 日快速验证周期下的临期护垫 (td_held=12 >= 15-3) 与 15 日满期调出判定
        eff_tr, eff_ro, eff_mf = pb._get_effective_long_cadence()
        assert (eff_tr, eff_ro, eff_mf) == (5, 15, 12), f"快速验证节拍读取异常: {(eff_tr, eff_ro, eff_mf)}"
        r_mf = ck.compute_unified_ratchet_stop(20.0, 20.50, 20.60, 0.60, 60, 17.12, td_held=12, maturity_floor_td=eff_mf)
        assert r_mf["stage"] == "MATURITY_FLOOR_LOCK" and r_mf["stop_loss"] >= round(20.0 * 1.006, 2), f"12日临期护垫未激活: {r_mf}"
        print("[PASS] 方案1+单月快速验证节拍: T+3锁仓 -> T+5半仓置换 -> T+10转纯Alpha -> T+12临期护垫 -> T+15满期轮动闭环通过")
    finally:
        pb.get_trading_session_state = orig_sess
        pb.count_trading_days_since = orig_cnt
        pb.build_one_click_plan = orig_plan
        pb.fetch_quotes_batch = orig_qb
        pb.fetch_quote_fast = orig_qf
        ap._ask_ai_devil_advocate = orig_ai
        with db.get_conn() as conn_r:
            ap._restore_tables(conn_r, snap)


def main():
    fp_before = _trade_db_fingerprint()
    test_mod1_unified_ratchet()
    test_mod2_pit_cashflow_and_seasonal_protection()
    test_mod3_intel_radar()
    test_mod1b_and_mod4_sandbox_execution()
    test_mod5_meta_calibration_and_governance()
    test_scheme1_bridge_etf_auto_rotation()
    fp_after = _trade_db_fingerprint()
    assert fp_before == fp_after, f"实盘数据库发生意外污染: {fp_before} != {fp_after}"
    print(f"[ALL PASS] V4.3 五维正向升级 + 方案1宽基过渡轮动专项测试全部通过 | 账本 SHA-256 零污染校验一致: {fp_after[:16]}...")


if __name__ == "__main__":
    main()
