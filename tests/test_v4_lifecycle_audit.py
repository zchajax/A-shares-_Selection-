"""
A-Share Probability V4.1 全生命周期自动化仿真与不变量审计套件
====================================================================
无需依赖长达数月的模拟盘真实跑测，几秒内在 100% 物理隔离的临时 SQLite 数据库中完成：
  - Suite 1: 真实 cockpit_state.json 60日候选池纯度、ATR<=4.8%波动上限、-20%止损底、0排雷与行业分散不变量审计
  - Suite 2: build_one_click_plan 纯只读无副作用幂等性、单槽位预算上限 (regime_pos_cap_pct) 与波动率反比配重校验
  - Suite 3: 90 个交易日连续时间快进全生命周期仿真 (Day 0 -> Day 89)
      * Day 0 : 第 1 槽位建仓 (~30% 股票 + ~67% 511360 短融 ETF + ~3% 机动金，绝不一次性打光 90%)
      * Day 7 : 盘中破位止损平仓 + 14:40 慢轮动节拍定力校验 (绝不零星补买) + 14:54 释放资金回流短融 ETF
      * Day 12: 强势持仓涨超 +14% 自动上移保本/移动止损锁利校验
      * Day 20: 第 2 槽位如期开启 (按资金缺口精准赎回 T+0 短融 ETF，总股票仓位升至 ~58%)
      * Day 40~41: 红灯恐慌日 (上涨占比 14%) 拒买保护；Day 42 转绿灯后补开第 3 槽位 (~88% 总仓位)
      * Day 58: 【核心回归测试 L1b】第 1 槽位满 58 交易日到期（此时距第 3 槽位仅 16 天 < 18 天！且其中 2 只强势股同日展期 entry_date=Day 58），
                验证 09:35 卖出其余到期股并展期 2 只后，14:40 仍能凭借 open_mature_slot=1 立即补齐第 1 槽位，绝不发生 18 天死锁！
      * Day 78~79: 【跨日红灯记忆回归测试】第 2 槽位到期清退当日下午突遇红灯未买，验证 open_mature_slot=1 跨夜保留并在 Day 79 转绿灯当日补齐！
      * 全程 90 天逐日校验 7 大复式记账恒等式与状态机不变量（误差 < 0.05 元）
  - Suite 4: 多日关机离线累计涨跌超 15% 解冻与止损触发 vs 单笔脏数据闪崩拦截 (L3 回归测试)
  - Suite 5: 10送10 除权除息日实时快照防断层与全量前复权自动重拉校验 (L4 回归测试)
  - Suite 6: 60日盘中红绿灯 23.5%~28.5% 迟滞防抖与破均线真实归因文案校验 (O1 回归测试)
  - Suite 7: 手工/收紧止损线 (-15%) 与放宽止损线在盘中撮合及早盘计划中的双向严格尊重校验 (S2 回归测试)
  - Suite 8: 原生 7 场景 18 项混沌故障注入自检 + 生产库 stock.db 零污染指纹比对

运行方式：
    G:\\stock\\venv\\Scripts\\python.exe G:\\stock\\tests\\test_v4_lifecycle_audit.py
"""
from __future__ import annotations

import datetime
import hashlib
import math
import os
import sys
import tempfile
import time
from typing import Dict, List, Tuple

import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app.data import database as db
from app.data import fetcher, market as market_data
from app.strategy import cockpit as ck
from app.trade import autopilot as ap, paper_broker as pb


class AuditFailure(AssertionError):
    pass


def _assert(cond: bool, msg: str):
    if not cond:
        raise AuditFailure(msg)


def _live_db_fingerprint(db_path: str) -> dict:
    """读取真实生产库关键表统计指纹（只读 URI 模式），确保测试前后真实账户 100% 零改动。"""
    if not os.path.exists(db_path):
        return {"exists": False}
    import sqlite3

    uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10)
    try:
        acc = conn.execute("SELECT cash, frozen_cash, realized_pnl, total_fee FROM paper_account WHERE id=1").fetchone()
        pos = conn.execute(
            "SELECT code, total_qty, avail_qty, locked_today_qty, ROUND(avg_cost,4), ROUND(stop_loss,2) "
            "FROM paper_positions ORDER BY code"
        ).fetchall()
        n_ord = conn.execute("SELECT COUNT(*) FROM paper_orders").fetchone()[0]
        n_trd = conn.execute("SELECT COUNT(*) FROM paper_trades").fetchone()[0]
        ap_row = conn.execute("SELECT enabled, horizon, last_tranche_date, open_mature_slot FROM autopilot_state WHERE id=1").fetchone()
        raw_str = repr((acc, pos, n_ord, n_trd, ap_row))
        return {
            "exists": True,
            "sha256": hashlib.sha256(raw_str.encode("utf-8")).hexdigest(),
            "n_pos": len(pos),
            "n_ord": n_ord,
            "n_trd": n_trd,
            "acc": acc,
            "ap": ap_row,
        }
    finally:
        conn.close()


def _generate_trading_calendar(start_str: str = "2026-01-05", n_days: int = 160) -> List[str]:
    dates: List[str] = []
    cur = datetime.date.fromisoformat(start_str)
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur += datetime.timedelta(days=1)
    return dates


def _seed_synthetic_market_db(cal_dates: List[str]) -> Tuple[List[dict], Dict[str, Dict[str, float]]]:
    """
    在隔离临时库中灌入 160 个交易日的指数、511360 短融 ETF 与 42 只跨 16 个行业的低估低波标的日线及基本面。
    返回 (candidates_template, price_matrix[code][date])。
    """
    db.init_db()
    industries = [
        "银行", "煤炭开采", "交通运输", "电力", "出版传媒", "家用电器", "纺织服饰", "公用事业",
        "食品加工", "医药商业", "化工新材", "建筑装饰", "汽车零部件", "农林牧渔", "通信服务", "环保设备",
    ]
    stocks_meta = []
    for i in range(42):
        # 全部使用主板代码 600xxx / 000xxx，方便测试 10% 涨跌停物理栅栏
        code = f"60{1000 + i:04d}" if i % 2 == 0 else f"00{2000 + i:04d}"
        name = f"稳健价值{i + 1:02d}"
        ind = industries[i % len(industries)]
        stocks_meta.append((code, name, ind))

    price_matrix: Dict[str, Dict[str, float]] = {}

    with db.get_conn() as conn:
        now_s = "2026-01-05 09:00:00"
        conn.executemany(
            "INSERT OR REPLACE INTO stock_list (code, name, industry, updated_at) VALUES (?,?,?,?)",
            [(c, n, ind, now_s) for c, n, ind in stocks_meta] + [("511360", "短融ETF", "债券ETF", now_s)],
        )
        # 指数日线 sh000001 与 sh000300 (温和慢牛，收盘站上 MA20)
        idx_rows = []
        for di, d in enumerate(cal_dates):
            sh_c = round(3200.0 * (1.0 + 0.0004 * di), 2)
            hs_c = round(3800.0 * (1.0 + 0.00045 * di), 2)
            idx_rows.append(("sh000001", d, sh_c * 0.998, sh_c * 1.004, sh_c * 0.995, sh_c, 3.5e8, 4.2e11))
            idx_rows.append(("sh000300", d, hs_c * 0.998, hs_c * 1.004, hs_c * 0.995, hs_c, 1.8e8, 2.6e11))
        conn.executemany(
            "INSERT OR REPLACE INTO index_kline (code, date, open, high, low, close, volume, amount) VALUES (?,?,?,?,?,?,?,?)",
            idx_rows,
        )

        # 短融 ETF 日线：每天稳定微涨 ~0.008% (年化 ~2.0%)
        bond_rows = []
        price_matrix["511360"] = {}
        for di, d in enumerate(cal_dates):
            bc = round(114.00 + 0.009 * di, 3)
            price_matrix["511360"][d] = bc
            bond_rows.append(("511360", d, bc, bc + 0.01, bc - 0.01, bc, 5.0e6, 5.7e8))

        # 42 只股票日线 + 基本面快照
        kl_rows = []
        fund_rows = []
        for i, (code, name, ind) in enumerate(stocks_meta):
            base_p = 8.0 + (i % 12) * 1.35
            atr_ratio = 0.018 + (i % 6) * 0.0045  # 1.8% ~ 4.05%，全部满足 <= 4.8%
            price_matrix[code] = {}
            p_cur = base_p
            for di, d in enumerate(cal_dates):
                # 温和正漂移 + 确定性小幅正弦波动
                drift = 0.0006 + (0.0002 if i % 3 == 0 else 0.0)
                wave = 0.004 * math.sin((di + i * 3) * 0.35)
                p_cur = max(3.5, round(p_cur * (1.0 + drift + wave), 2))
                price_matrix[code][d] = p_cur
                hi = round(p_cur * (1.0 + atr_ratio * 0.55), 2)
                lo = round(p_cur * (1.0 - atr_ratio * 0.45), 2)
                op = round(p_cur * 0.997, 2)
                kl_rows.append((code, d, op, hi, lo, p_cur, 1.2e7, round(p_cur * 1.2e7, 2)))
            fund_rows.append((
                code, round(7.5 + (i % 10) * 1.1, 2), round(0.65 + (i % 8) * 0.12, 2),
                round(9.5 + (i % 7) * 1.4, 2), round(8.0 + (i % 9) * 2.5, 2), round(6.0 + (i % 6) * 2.0, 2),
                380.0, 350.0, "2026-01-05",
            ))

        for extra_c in ("603194", "601916", "601098", "000858", "600009", "600519"):
            fund_rows.append((extra_c, 12.5, 1.35, 11.2, 9.5, 7.8, 450.0, 420.0, "2026-01-05"))

        conn.executemany(
            "INSERT OR REPLACE INTO daily_kline (code, date, open, high, low, close, volume, amount) VALUES (?,?,?,?,?,?,?,?)",
            kl_rows + bond_rows,
        )
        conn.executemany(
            """
            INSERT OR REPLACE INTO fundamental
                (code, pe_ttm, pb, roe, profit_yoy, rev_yoy, total_mv, float_mv, updated_at)
            VALUES (?,?,?,?,?,?,?,?,?)
            """,
            fund_rows,
        )

    cands_template = []
    for i, (code, name, ind) in enumerate(stocks_meta):
        atr_p = round(0.018 + (i % 6) * 0.0045, 4)
        cands_template.append({
            "code": code,
            "name": name,
            "industry": ind,
            "atr_pct": atr_p,
            "p_tb": round(0.66 - i * 0.0025, 4),
            "p_tb_calibrated": round(0.64 - i * 0.002, 4),
            "ev_score": round(0.055 - i * 0.0005, 4),
            "regime_matched": True,
            "veto": "",
            "setups": ["V4.0·液态低估低波双因子核心", f"PE={7.5 + (i % 10) * 1.1:.1f}低估"],
        })
    return cands_template, price_matrix


def _verify_accounting_invariants(day_label: str, check_eod_clean: bool = True):
    """核验 7 大复式记账守恒定律与持仓状态机不变量。"""
    acc = pb.get_account_summary()
    positions = pb.get_positions()
    orders = pb.get_orders(limit=2000)
    trades = pb.get_trades(limit=5000)

    # 1) 总资产恒等式: cash + frozen_cash + market_value == total_asset
    lhs_tot = float(acc["cash"]) + float(acc["frozen_cash"]) + float(acc["market_value"])
    _assert(
        abs(lhs_tot - float(acc["total_asset"])) <= 0.05,
        f"[{day_label}] 总资产不守恒: cash+frozen+mv={lhs_tot:.2f} != total_asset={acc['total_asset']:.2f}",
    )

    # 2) 现金流双分录守恒: init_capital - BUY总额(含费) + SELL净额(扣费) == cash + frozen_cash
    buy_outflow = sum(round(float(t["price"]) * int(t["qty"]) + float(t["fee"]), 2) for t in trades if t["direction"] == "BUY")
    sell_inflow = sum(round(float(t["price"]) * int(t["qty"]) - float(t["fee"]), 2) for t in trades if t["direction"] == "SELL")
    expected_total_cash = round(float(acc["init_capital"]) - buy_outflow + sell_inflow, 2)
    actual_total_cash = round(float(acc["cash"]) + float(acc["frozen_cash"]), 2)
    _assert(
        abs(expected_total_cash - actual_total_cash) <= 0.15,
        f"[{day_label}] 现金流双分录不闭合: expected={expected_total_cash:.2f} != actual={actual_total_cash:.2f}",
    )

    # 3) 累计手续费守恒
    sum_fees = round(sum(float(t["fee"]) for t in trades), 2)
    _assert(
        abs(sum_fees - float(acc["total_fee"])) <= 0.08,
        f"[{day_label}] 手续费累计不一致: sum(trades.fee)={sum_fees:.2f} != account.total_fee={acc['total_fee']:.2f}",
    )

    # 4) 已实现盈亏守恒
    sum_rpnl = round(sum(float(t["realized_pnl"]) for t in trades if t["direction"] == "SELL"), 2)
    _assert(
        abs(sum_rpnl - float(acc["realized_pnl"])) <= 0.15,
        f"[{day_label}] 已实现盈亏不一致: sum(sell.realized_pnl)={sum_rpnl:.2f} != account.realized_pnl={acc['realized_pnl']:.2f}",
    )

    # 5) 持仓份额非负与冻结恒等式
    for p in positions:
        tot_q = int(p["total_qty"])
        av_q = int(p["avail_qty"])
        lk_q = int(p["locked_today_qty"])
        fz_q = int(p.get("sell_frozen_qty") or 0)
        _assert(tot_q > 0 and av_q >= 0 and lk_q >= 0 and fz_q >= 0, f"[{day_label}] 异常份额: {p}")
        _assert(av_q + lk_q + fz_q == tot_q, f"[{day_label}] 份额分项和 != total_qty: {p}")

    # 6) 收盘后 0 日内残留挂单、0 冻结现金
    if check_eod_clean:
        pend = [o for o in orders if o["status"] == "PENDING"]
        _assert(len(pend) == 0, f"[{day_label}] 收盘后残留未撤 PENDING 委托单: {pend}")
        _assert(float(acc["frozen_cash"]) <= 0.01, f"[{day_label}] 收盘后残留冻结资金: {acc['frozen_cash']}")

    # 7) 股票总仓位不突破硬上限 (90% + 波动缓冲 3.8%)
    stock_mv = sum(float(p["market_value"]) for p in positions if not pb.is_bond_cash_etf(p["code"]))
    stock_pct = stock_mv / max(1.0, float(acc["total_asset"])) * 100.0
    _assert(stock_pct <= 93.8, f"[{day_label}] 股票总仓位超限: {stock_pct:.2f}% > 93.8%")


# ==============================================================================
# Suite 1: 真实 cockpit_state.json V4.1 候选池纯度与风控不变量审计
# ==============================================================================
def run_suite_1_cockpit_purity() -> dict:
    st = ck.load_cockpit_state()
    _assert(bool(st and "horizons" in st), "cockpit_state.json 未生成或为空")
    h60 = (st.get("horizons") or {}).get("60") or {}
    picks = list(h60.get("today_picks") or [])
    _assert(len(picks) >= 25, f"60日候选池数量过少: {len(picks)} < 25")

    unrouted = [x["code"] for x in picks if not x.get("regime_matched")]
    _assert(len(unrouted) == 0, f"60日候选池混入未命中路由的杂牌票: {unrouted}")

    high_atr = [(x["code"], x.get("atr_pct")) for x in picks if float(x.get("atr_pct") or 0.0) > 0.04805]
    _assert(len(high_atr) == 0, f"60日候选池混入 ATR > 4.8% 的高波动飞刀票: {high_atr}")

    extreme_sl = []
    vetoed = []
    st_names = []
    ind_cnt: Dict[str, int] = {}
    for x in picks:
        c = float(x.get("close") or 0.0)
        sl = float(x.get("stop_loss") or 0.0)
        sl_pct = (sl - c) / c * 100.0 if c > 0 else -99.0
        if sl_pct < -20.2 or sl_pct > -1.5:
            extreme_sl.append((x["code"], round(sl_pct, 2)))
        if x.get("veto"):
            vetoed.append((x["code"], x["veto"]))
        if "ST" in str(x.get("name") or "").upper():
            st_names.append(x["code"])
        ind = str(x.get("industry") or "").strip()
        if ind:
            ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

    _assert(len(extreme_sl) == 0, f"60日候选池存在极端止损越界(<-20.2%): {extreme_sl}")
    _assert(len(vetoed) == 0, f"60日候选池混入排雷否决票: {vetoed}")
    _assert(len(st_names) == 0, f"60日候选池混入 ST 票: {st_names}")
    over_ind = {k: v for k, v in ind_cnt.items() if v > 3}
    _assert(len(over_ind) == 0, f"60日候选池单一行业超过 3 只上限: {over_ind}")

    # 【V4.2 新增不变量 1】：准债券低Beta行业簇合计不超过 4 只且单准债券子类不超过 1 只
    qb_list = [x["code"] for x in picks if ck.is_quasi_bond_sector(x.get("industry", ""), x.get("subsector", ""))]
    _assert(len(qb_list) <= 4, f"60日候选池准债券行业簇超限(>4只): count={len(qb_list)} codes={qb_list}")
    over_qb_ind = {k: v for k, v in ind_cnt.items() if ck.is_quasi_bond_sector(k) and v > 1}
    _assert(len(over_qb_ind) == 0, f"60日候选池单一准债券行业超过 1 只上限: {over_qb_ind}")

    # 【V4.2 新增不变量 2】：22维特征与双态(进攻/防守)生产权重经济学符号约束核验（严禁再出现高ROE或高成长负权重）
    feats_liq = list(h60.get("features_liq") or [])
    _assert(len(feats_liq) == len(ck.LIQUID_DUAL_FEATURES), f"features_liq 维度不符: {len(feats_liq)}")
    for w_key in ("beta_liq20_off", "beta_liq60_off", "beta_liq20_def", "beta_liq60_def"):
        w_vec = h60.get(w_key) or []
        _assert(len(w_vec) == 1 + len(feats_liq), f"{w_key} 未正确落盘或维度错误: len={len(w_vec)}")
        w_map = {fn: float(w_vec[idx + 1]) for idx, fn in enumerate(feats_liq)}
        _assert(w_map["pit_roe"] > 0.0, f"{w_key} 违反经济学先验: pit_roe={w_map['pit_roe']} <= 0")
        _assert(w_map["roe_pb_yield"] > 0.0, f"{w_key} 违反经济学先验: roe_pb_yield={w_map['roe_pb_yield']} <= 0")
        _assert(w_map["pit_profit_yoy"] > 0.0, f"{w_key} 违反经济学先验: pit_profit_yoy={w_map['pit_profit_yoy']} <= 0")
        _assert(w_map["pit_pb"] < 0.0, f"{w_key} 违反经济学先验: pit_pb={w_map['pit_pb']} >= 0")

    return {
        "n_picks": len(picks),
        "n_quasi_bond": len(qb_list),
        "style_mode": (h60.get("today_regime") or {}).get("style_mode", ""),
        "max_atr_pct": round(max(float(x.get("atr_pct") or 0.0) for x in picks) * 100.0, 2),
        "worst_sl_pct": round(min((float(x["stop_loss"]) - float(x["close"])) / float(x["close"]) * 100.0 for x in picks), 2),
        "n_industries": len(ind_cnt),
    }


# ==============================================================================
# Suite 2~7: 在 100% 物理隔离的临时 SQLite 中执行全生命周期与边界审计
# ==============================================================================
def run_isolated_lifecycle_and_edge_suites() -> dict:
    cal_dates = _generate_trading_calendar("2026-01-05", 160)
    # 取第 45 个交易日作为 Day 0，保证前面已有 45 根日线可供 ATR14 / MA20 计算
    day0_idx = 45
    sim_days = cal_dates[day0_idx : day0_idx + 90]

    orig_db_path = db.DB_PATH
    orig_wal = db._WAL_READY
    orig_pb_now = pb._now_str
    orig_pb_today = pb._today_str
    orig_ap_now = ap._now_str
    orig_ap_today = ap._today_str
    orig_session_fn = pb.get_trading_session_state
    orig_fetch_batch = pb.fetch_quotes_batch
    orig_fetch_fast = pb.fetch_quote_fast
    orig_fetch_1m = pb.analyze_intraday_structure
    orig_load_ck = ck.load_cockpit_state
    orig_live_act = market_data.fetch_market_activity
    orig_live_idx = market_data.fetch_index_spot
    orig_ai_devil = ap._ask_ai_devil_advocate
    orig_webhook = ap.ai_client.send_webhook_notification
    orig_upd_idx = fetcher.update_index_kline
    orig_upd_rc = fetcher.update_risk_calendar
    orig_schema_mig = pb._SCHEMA_MIGRATED

    with tempfile.TemporaryDirectory(prefix="stock_v41_audit_") as tmpdir:
        tmp_db = os.path.join(tmpdir, "audit_stock.db")
        try:
            db.DB_PATH = tmp_db
            db._WAL_READY = False
            pb._SCHEMA_MIGRATED = False
            ck._LIVE_REGIME_CACHE["ts"] = 0.0
            ck._LIVE_REGIME_CACHE["by_h"] = {}
            ap.ai_client.send_webhook_notification = lambda *a, **kw: {"ok": True}
            fetcher.update_index_kline = lambda *a, **kw: True
            fetcher.update_risk_calendar = lambda *a, **kw: {"ok": True}

            cands_tpl, price_matrix = _seed_synthetic_market_db(cal_dates)

            sim_clock = {"dt": datetime.datetime.fromisoformat(f"{sim_days[0]}T09:35:05")}
            price_overrides: Dict[str, float] = {}
            breadth_state = {"up_ratio": 52.0, "sh_chg": 0.35, "sh_price": 3300.0}
            active_top_offset = {"shift": 0}

            def _sim_now_str() -> str:
                return sim_clock["dt"].strftime("%Y-%m-%d %H:%M:%S")

            def _sim_today_str() -> str:
                return sim_clock["dt"].strftime("%Y-%m-%d")

            pb._now_str = _sim_now_str
            pb._today_str = _sim_today_str
            ap._now_str = _sim_now_str
            ap._today_str = _sim_today_str
            pb.get_trading_session_state = lambda dt=None: orig_session_fn(dt or sim_clock["dt"])

            def _get_sim_quote(code: str) -> dict:
                c = str(code).zfill(6)
                d = _sim_today_str()
                d_idx = cal_dates.index(d)
                prev_d = cal_dates[max(0, d_idx - 1)]
                prev_c = float(price_matrix.get(c, {}).get(prev_d, 10.0))
                cur_p = float(price_overrides.get(c, price_matrix.get(c, {}).get(d, prev_c)))
                is_etf = pb.is_etf_code(c)
                nd = 3 if is_etf else 2
                cur_p = round(cur_p, nd)
                prev_c = round(prev_c, nd)
                chg_pct = round((cur_p - prev_c) / max(0.01, prev_c) * 100.0, 2)
                step = 0.001 if is_etf else 0.01
                return {
                    "code": c,
                    "name": "短融ETF" if c == "511360" else f"稳健价值{c[-2:]}",
                    "price": cur_p,
                    "prev_close": prev_c,
                    "open": round(prev_c * 1.001, nd),
                    "high": round(max(cur_p, prev_c) * 1.005, nd),
                    "low": round(min(cur_p, prev_c) * 0.996, nd),
                    "chg_pct": chg_pct,
                    "up_limit": round(prev_c * 1.10, nd),
                    "down_limit": round(prev_c * 0.90, nd),
                    "bid1": round(max(0.01, cur_p - step), nd),
                    "ask1": cur_p,
                    "bid1_vol": 80000,
                    "ask1_vol": 60000,
                    "bid_ask_imb_pct": 14.2,
                    "active_buy_imb_pct": 12.5,
                    "big_net_pct": 6.8,
                    "vwap": round(cur_p * 0.998, nd),
                    "volume": 1.2e7,
                    "amount": round(cur_p * 1.2e7, 2),
                    "date": d,
                    "suspended": False,
                    "orderbook_verdict": "★主力吸筹承接",
                }

            pb.fetch_quotes_batch = lambda codes, sync_kline=False: {
                str(c).zfill(6): _get_sim_quote(c) for c in (codes or []) if c
            }
            pb.fetch_quote_fast = lambda code, sync_kline=False: _get_sim_quote(code)
            pb.analyze_intraday_structure = lambda code: {"ok": True, "code": str(code).zfill(6), "vwap": _get_sim_quote(code)["vwap"], "above_vwap": True, "tail_30m_ret_pct": 0.25, "verdict": "★站稳均价线承接"}

            def _mock_cockpit_state() -> dict:
                d = _sim_today_str()
                sh = active_top_offset["shift"]
                rotated = cands_tpl[sh:] + cands_tpl[:sh]
                picks_today = []
                for r in rotated[:34]:
                    q = _get_sim_quote(r["code"])
                    cp = q["price"]
                    atr_v = cp * float(r["atr_pct"])
                    sl = round(max(cp * 0.80, cp - 4.5 * atr_v), 2)
                    tp = round(cp + 15.0 * atr_v, 2)
                    item = dict(r)
                    item.update({
                        "close": cp,
                        "max_buy": round(cp * 1.025, 2),
                        "stop_loss": sl,
                        "take_profit": tp,
                    })
                    picks_today.append(item)
                return {
                    "asof": d,
                    "regime": {"code": "BULL", "name": "绿灯·偏强期", "pos_cap": 0.90},
                    "horizons": {
                        "60": {
                            "today_regime": {
                                "regime": "BULL",
                                "regime_short": "BULL",
                                "regime_long": "BULL",
                                "pos_cap": 0.90,
                                "breadth_ma20": 0.42,
                                "breadth_ma60": 0.45,
                                "breadth_up5": 0.48,
                                "breadth_up1": 0.48,
                                "idx_ma20": 3280.0,
                                "idx_ma60": 3250.0,
                                "idx_slope5": 0.002,
                                "idx_close": 3320.0,
                            },
                            "regime": {"code": "BULL", "name": "绿灯·慢轮动配置期", "pos_cap": 0.90},
                            "today_picks": picks_today,
                            "stocks": picks_today,
                        }
                    },
                }

            ck.load_cockpit_state = _mock_cockpit_state
            market_data.fetch_market_activity = lambda: {
                "上涨": int(50 * breadth_state["up_ratio"]),
                "下跌": int(50 * (100.0 - breadth_state["up_ratio"])),
                "平盘": 0,
                "涨停": 45,
                "跌停": 60 if breadth_state["up_ratio"] < 20.0 else 3,
            }
            market_data.fetch_index_spot = lambda: pd.DataFrame([
                {"code": "sh000001", "name": "上证指数", "price": breadth_state["sh_price"], "chg_pct": breadth_state["sh_chg"]},
                {"code": "sh000300", "name": "沪深300", "price": 3950.0, "chg_pct": breadth_state["sh_chg"]},
                {"code": "sz399006", "name": "创业板指", "price": 2150.0, "chg_pct": breadth_state["sh_chg"]},
            ])
            ap._ask_ai_devil_advocate = lambda cands, max_pick=14, reg_cn="", horizon=60: (
                [c["code"] for c in (cands or [])[:max_pick]],
                "本地确定性风控复核通过",
                0,
            )

            # ------------------------------------------------------------------
            # Suite 2: build_one_click_plan 纯只读无副作用 + 单槽预算上限 + 波动率配重
            # ------------------------------------------------------------------
            pb.reset_paper_account(1_000_000.0)
            # 先测试 L2a: regime_pos_cap_pct=32.0 (即使 strict_regime_gate=False) 严格限制买入总额 ~32万
            st_now = _mock_cockpit_state()
            plan_cap = pb.build_one_click_plan(
                candidate_rows=st_now["horizons"]["60"]["today_picks"],
                horizon=60,
                max_buy_count=18,
                per_stock_pct=2.5,
                strict_regime_gate=False,
                regime_pos_cap_pct=32.0,
                allow_pool_expansion=False,
            )
            _assert(
                250_000.0 <= float(plan_cap["est_buy_cash"]) <= 325_000.0,
                f"Suite 2 失败: regime_pos_cap_pct=32% 未生效, est_buy_cash={plan_cap['est_buy_cash']}",
            )
            # 验证 V4.1 波动率反比配重：在相同股价与相同昨收下，低 ATR(1.6%) 分配金额显著高于高 ATR(4.6%)
            prev_d_s2 = cal_dates[cal_dates.index(_sim_today_str()) - 1]
            saved_p0 = price_matrix["601000"][prev_d_s2]
            saved_p2 = price_matrix["601002"][prev_d_s2]
            price_matrix["601000"][prev_d_s2] = 9.95
            price_matrix["601002"][prev_d_s2] = 9.95
            low_vol_c = dict(st_now["horizons"]["60"]["today_picks"][0], code="601000", atr_pct=0.016, max_buy=10.25)
            high_vol_c = dict(st_now["horizons"]["60"]["today_picks"][1], code="601002", atr_pct=0.046, max_buy=10.25)
            price_overrides["601000"] = 10.00
            price_overrides["601002"] = 10.00
            plan_vs = pb.build_one_click_plan(
                candidate_rows=[low_vol_c, high_vol_c],
                horizon=60,
                max_buy_count=2,
                per_stock_pct=3.0,
                strict_regime_gate=False,
                regime_pos_cap_pct=50.0,
                allow_pool_expansion=False,
            )
            price_overrides.clear()
            price_matrix["601000"][prev_d_s2] = saved_p0
            price_matrix["601002"][prev_d_s2] = saved_p2
            amt_by_code = {b["code"]: b["est_amount"] for b in plan_vs["buy_plan"]}
            _assert(
                amt_by_code.get("601000", 0) > amt_by_code.get("601002", 0) * 1.25,
                f"Suite 2 失败: 波动率反比配重未生效: {amt_by_code}",
            )

            # 【V4.2 新增 Suite 2 校验】：(a) 60日盘中大单+外盘双砸盘阴跌票自动拒买；(b) 单批次准债券行业簇<=2只上限
            saved_batch_fn = pb.fetch_quotes_batch
            def _dump_quote_batch(codes, sync_kline=False):
                out_q = {str(c).zfill(6): _get_sim_quote(c) for c in (codes or []) if c}
                if "601000" in out_q:
                    q0 = dict(out_q["601000"])
                    q0["price"] = round(float(q0["prev_close"]) * 0.972, 2)
                    q0["chg_pct"] = -2.8
                    q0["big_net_pct"] = -11.5
                    q0["active_buy_imb_pct"] = -15.2
                    out_q["601000"] = q0
                return out_q
            pb.fetch_quotes_batch = _dump_quote_batch
            qb_cands = [
                dict(st_now["horizons"]["60"]["today_picks"][0], code="601000", industry="化学制品", subsector="化学制品"),
                dict(st_now["horizons"]["60"]["today_picks"][1], code="601002", industry="银行", subsector="银行Ⅱ"),
                dict(st_now["horizons"]["60"]["today_picks"][2], code="601004", industry="水上运输业", subsector="航运港口"),
                dict(st_now["horizons"]["60"]["today_picks"][3], code="601006", industry="道路运输业", subsector="铁路公路"),
                dict(st_now["horizons"]["60"]["today_picks"][4], code="601008", industry="新闻和出版业", subsector="出版"),
                dict(st_now["horizons"]["60"]["today_picks"][5], code="601010", industry="专用设备制造业", subsector="专用设备"),
            ]
            plan_v42 = pb.build_one_click_plan(
                candidate_rows=qb_cands, horizon=60, max_buy_count=6, per_stock_pct=3.0,
                strict_regime_gate=False, regime_pos_cap_pct=40.0, allow_pool_expansion=False,
            )
            pb.fetch_quotes_batch = saved_batch_fn
            bought_v42 = [b["code"] for b in plan_v42["buy_plan"]]
            _assert("601000" not in bought_v42, f"Suite 2 失败: 日内双砸盘阴跌股未被拦截: {bought_v42}")
            qb_bought = [c for c in bought_v42 if c in ("601002", "601004", "601006", "601008")]
            _assert(len(qb_bought) <= 2, f"Suite 2 失败: 单批次准债券买入选股突破2只上限: {qb_bought}")

            # 验证 L1a: build_one_click_plan 对满 60 日展期股 100% 零写库副作用！
            sim_clock["dt"] = datetime.datetime.fromisoformat(f"{sim_days[0]}T10:00:00")
            r_buy_test = pb.place_order("601000", "BUY", 0.0, 1000, order_type="MARKET", stop_loss=8.0, take_profit=15.0, horizon=60)
            _assert(r_buy_test["ok"], f"测试建仓失败: {r_buy_test}")
            old_ed = cal_dates[0]  # 距 sim_days[0] 已满 45 个交易日，我们推进到 sim_days[20] 即满 65 交易日
            with db.get_conn() as conn:
                conn.execute("UPDATE paper_positions SET entry_date=?, avail_qty=total_qty, locked_today_qty=0 WHERE code='601000'", (old_ed,))
            sim_clock["dt"] = datetime.datetime.fromisoformat(f"{sim_days[20]}T09:35:00")
            plan_ro = pb.build_one_click_plan(candidate_rows=[], horizon=60, max_buy_count=0)
            with db.get_conn() as conn:
                ed_after_preview = conn.execute("SELECT entry_date FROM paper_positions WHERE code='601000'").fetchone()[0]
            _assert(
                ed_after_preview == old_ed,
                f"Suite 2 失败: 只读 build_one_click_plan 偷偷篡改了 entry_date ({old_ed} -> {ed_after_preview})!",
            )
            _assert(
                any(x["code"] == "601000" for x in (plan_ro.get("rollover_plan") or [])),
                f"Suite 2 失败: rollover_plan 未识别满期前25名强势展期股: {plan_ro.get('rollover_plan')}",
            )

            # ------------------------------------------------------------------
            # Suite 3: 90 交易日连续时间快进全生命周期多槽位仿真 (Day 0 -> Day 89)
            # ------------------------------------------------------------------
            sim_clock["dt"] = datetime.datetime.fromisoformat(f"{sim_days[0]}T09:20:00")
            pb.reset_paper_account(1_000_000.0)
            ap.configure_autopilot(
                enabled=True,
                horizon=60,
                max_total_pos_pct=90.0,
                per_stock_pct=2.2,
                max_daily_buys=14,
                daily_loss_limit_pct=2.5,
                auto_bond_sweep=True,
                bond_etf_code="511360",
                stock_query="",
                reset_today_flags=True,
            )

            lifecycle_milestones = {}

            for d_i, d_str in enumerate(sim_days):
                price_overrides.clear()
                ck._LIVE_REGIME_CACHE["ts"] = 0.0
                ck._LIVE_REGIME_CACHE["by_h"] = {}
                breadth_state["up_ratio"] = 52.0
                breadth_state["sh_chg"] = 0.30
                breadth_state["sh_price"] = 3350.0

                # 注入特定生命周期事件
                if d_i == 12:
                    # Day 12: 让 1 只持仓累计大涨 +16%，验证移动保本锁利上移 stop_loss > avg_cost
                    cur_held = [p for p in pb.get_positions() if not pb.is_bond_cash_etf(p["code"])]
                    if cur_held:
                        w_code = cur_held[0]["code"]
                        target_hi = round(float(cur_held[0]["avg_cost"]) * 1.16, 2)
                        price_matrix[w_code][sim_days[d_i - 1]] = round(target_hi / 1.05, 2)
                        price_overrides[w_code] = target_hi
                        lifecycle_milestones["day12_winner"] = (w_code, float(cur_held[0]["avg_cost"]))

                if d_i == 18:
                    # Day 18 (距 Day 0 满 18 交易日窗口): 轮换主选池偏移，开启第 2 槽位
                    active_top_offset["shift"] = 10

                if 36 <= d_i <= 41:
                    # Day 36~41: 注入连续红灯恐慌 (上涨家数占比仅 14% < 23.5% 且指数跳水)，阻断第 3 槽位建仓
                    breadth_state["up_ratio"] = 14.0
                    breadth_state["sh_chg"] = -2.6
                    breadth_state["sh_price"] = 3050.0

                if d_i == 42:
                    # Day 42: 恐慌解除转绿灯，补开第 3 槽位 (注意此时距 Day 58 仅剩 16 个交易日 < 18！)
                    active_top_offset["shift"] = 20

                if d_i == 58:
                    # Day 58: 第 1 槽位满 58 交易日！
                    # 将候选池偏移设为 10：使第 1 槽位中恰好有数只仍在 today_picks[:25] 触发强势展期，其余满期调出！
                    active_top_offset["shift"] = 10

                if d_i == 76:
                    # Day 76: 第 2 槽位 (建于 Day 18) 满 58 交易日 (76 - 18 = 58)！
                    # 09:35 绿灯正常清退满期股，但 14:40 突遇红灯恐慌无法买股 -> 验证 open_mature_slot=1 跨夜记忆至 Day 77！
                    active_top_offset["shift"] = 28

                # --- 09:36 早盘定调与清弱/展期 ---
                sim_clock["dt"] = datetime.datetime.fromisoformat(f"{d_str}T09:36:05")
                pb.poll_and_match()
                ap.check_and_step_autopilot(now_dt=sim_clock["dt"])

                # --- 10:35 盘中毫秒级止损/保本盯盘 ---
                if d_i == 7:
                    # Day 7 盘中 10:35 突发跳水：让当前持仓中的前 2 只股票盘中跌破止损线
                    cur_held = [p for p in pb.get_positions() if not pb.is_bond_cash_etf(p["code"])]
                    for loser in cur_held[:2]:
                        sl_target = round(float(loser["stop_loss"]) * 0.98, 2)
                        price_matrix[loser["code"]][sim_days[d_i - 1]] = round(sl_target / 0.93, 2)
                        price_overrides[loser["code"]] = sl_target
                sim_clock["dt"] = datetime.datetime.fromisoformat(f"{d_str}T10:35:05")
                match_logs = pb.poll_and_match()
                ap.check_and_step_autopilot(now_dt=sim_clock["dt"])
                if d_i == 7:
                    lifecycle_milestones["day7_sl_logs"] = list(match_logs)

                # Day 76 下午突遇红灯测试
                if d_i == 76:
                    ck._LIVE_REGIME_CACHE["ts"] = 0.0
                    ck._LIVE_REGIME_CACHE["by_h"] = {}
                    breadth_state["up_ratio"] = 13.5
                    breadth_state["sh_chg"] = -2.8
                    breadth_state["sh_price"] = 3020.0

                # --- 14:42 尾盘选股建仓 ---
                sim_clock["dt"] = datetime.datetime.fromisoformat(f"{d_str}T14:42:05")
                ap.check_and_step_autopilot(now_dt=sim_clock["dt"])
                pb.poll_and_match()

                # --- 14:55 闲置现金归集短融 ETF ---
                sim_clock["dt"] = datetime.datetime.fromisoformat(f"{d_str}T14:55:05")
                ap.check_and_step_autopilot(now_dt=sim_clock["dt"])
                pb.poll_and_match()

                # --- 15:02 收盘清算与净值快照 ---
                sim_clock["dt"] = datetime.datetime.fromisoformat(f"{d_str}T15:02:05")
                ap.check_and_step_autopilot(now_dt=sim_clock["dt"])

                # 每日严格核验 7 大复式记账守恒不变量！
                _verify_accounting_invariants(f"Day {d_i} ({d_str})", check_eod_clean=True)

                # 关键里程碑断言
                pos_now = pb.get_positions()
                stk_now = [p for p in pos_now if not pb.is_bond_cash_etf(p["code"])]
                bond_now = [p for p in pos_now if pb.is_bond_cash_etf(p["code"])]
                acc_now = pb.get_account_summary()
                stk_pct = sum(float(p["market_value"]) for p in stk_now) / float(acc_now["total_asset"]) * 100.0
                cash_pct = float(acc_now["cash"]) / float(acc_now["total_asset"]) * 100.0
                st_ap_now = ap.get_autopilot_status(log_limit=3)

                if d_i == 0:
                    # Day 0 必须只建第 1 槽位 (~25%~33.5%)，绝不能打光 90%！且闲置现金泊入 511360 后账面现金接近 ~3%！
                    _assert(22.0 <= stk_pct <= 34.5, f"Day 0 第1槽仓位越界: {stk_pct:.2f}% (应约30%)")
                    _assert(len(bond_now) == 1 and float(bond_now[0]["market_value"]) > 550_000, f"Day 0 短融ETF未正常归集: {bond_now}")
                    _assert(cash_pct <= 5.5, f"Day 0 闲置现金留存过高(未降为3%): {cash_pct:.2f}%")
                    lifecycle_milestones["day0_stk_pct"] = round(stk_pct, 2)
                    lifecycle_milestones["day0_cash_pct"] = round(cash_pct, 2)

                elif d_i == 7:
                    # Day 7 必须成功触发 2 只破位止损卖出，且下午 14:40 严守慢轮动节拍 0 追买！
                    _assert(len(lifecycle_milestones.get("day7_sl_logs") or []) >= 2, f"Day 7 未触发盘中止损: {lifecycle_milestones.get('day7_sl_logs')}")
                    _assert(st_ap_now["daily_buys_count"] == 0, f"Day 7 止损后发生了违规零星追买: buys={st_ap_now['daily_buys_count']}")

                elif d_i == 12 and "day12_winner" in lifecycle_milestones:
                    wc, w_cost = lifecycle_milestones["day12_winner"]
                    wp = next((p for p in stk_now if p["code"] == wc), None)
                    _assert(wp is not None and float(wp["stop_loss"]) > w_cost, f"Day 12 大涨+16%后未自动上移保本止损: {wp}")

                elif d_i == 18:
                    # Day 18 开启第 2 槽位，股票总仓位升至 ~48%~67% (绝不直接打满 90%！)
                    _assert(st_ap_now["daily_buys_count"] >= 6, f"Day 18 未正常开启第2槽位: buys={st_ap_now['daily_buys_count']} | ap={st_ap_now}")
                    _assert(44.0 <= stk_pct <= 67.0, f"Day 18 第2槽后总仓位异常: {stk_pct:.2f}%")
                    lifecycle_milestones["day20_stk_pct"] = round(stk_pct, 2)

                elif 36 <= d_i <= 41:
                    # Day 36~41 红灯恐慌期严禁开立第 3 槽位！
                    _assert(st_ap_now["daily_buys_count"] == 0, f"Day {d_i} 红灯恐慌日违规买股!")

                elif d_i == 42:
                    # Day 42 转绿灯后成功开立第 3 槽位，三槽合拢后股票仓位达 ~70%~92%
                    _assert(st_ap_now["daily_buys_count"] >= 5, f"Day 42 转绿灯后未补开第3槽位: buys={st_ap_now['daily_buys_count']}")
                    _assert(68.0 <= stk_pct <= 92.5, f"Day 42 三槽合拢仓位异常: {stk_pct:.2f}%")
                    lifecycle_milestones["day42_stk_pct"] = round(stk_pct, 2)

                elif d_i == 58:
                    # 【核心回归断言 L1b】：Day 58 早盘第 1 槽既有强势展期又有满期调出，下午 14:40 必须立即补齐槽位（绝不被锁死 18 天！）
                    rolled_today = [p["code"] for p in stk_now if f"[展期@{d_str}]" in str(p.get("note") or "")]
                    _assert(len(rolled_today) >= 1, f"Day 58 未触发满期强势股展期: {rolled_today}")
                    _assert(
                        st_ap_now["daily_buys_count"] >= 3,
                        f"Day 58 发生满期补位死锁! 展期 {len(rolled_today)} 只后下午买入数为 {st_ap_now['daily_buys_count']}!",
                    )
                    _assert(st_ap_now["open_mature_slot"] == 0, "Day 58 补位完成后 open_mature_slot 未清零!")
                    lifecycle_milestones["day58_rolled"] = len(rolled_today)
                    lifecycle_milestones["day58_refilled"] = st_ap_now["daily_buys_count"]

                elif d_i == 76:
                    # Day 76 早盘第 2 槽满期卖出，下午红灯拒买 -> open_mature_slot 必须保持为 1！
                    _assert(st_ap_now["daily_buys_count"] == 0, "Day 76 红灯下午违规买入!")
                    _assert(st_ap_now["open_mature_slot"] == 1, "Day 76 满期清退遇红灯后 open_mature_slot 未保持为 1!")

                elif d_i == 77:
                    # Day 77 转绿灯后，凭借跨夜保留的 open_mature_slot=1 自动完成第 2 槽补位！
                    _assert(st_ap_now["daily_buys_count"] >= 3, f"Day 77 红灯次日未能自动恢复满期槽位补买: {st_ap_now['daily_buys_count']}")
                    _assert(st_ap_now["open_mature_slot"] == 0, "Day 77 补位后 open_mature_slot 未清零!")
                    lifecycle_milestones["day79_recovered_buys"] = st_ap_now["daily_buys_count"]

            final_acc_90d = pb.get_account_summary()
            lifecycle_milestones["final_90d_asset"] = round(float(final_acc_90d["total_asset"]), 2)
            lifecycle_milestones["n_total_trades"] = len(pb.get_trades(limit=5000))

            # ------------------------------------------------------------------
            # Suite 4: 多日离线累计超 15% 跌幅解冻止损 vs 单笔脏数据拦截 (L3)
            # ------------------------------------------------------------------
            # 4a) 关机 3 天累计下跌 -16.7% (ref_price=5.82)，但今日相较权威昨收 prev_close=5.10 仅跌 -4.9% -> 必须放行！
            ok_offline_drop = pb.is_valid_quote_tick(
                "002746", 4.85, ref_price=5.82, q={"prev_close": 5.10, "up_limit": 5.61, "down_limit": 4.59}
            )
            _assert(ok_offline_drop is True, "Suite 4 失败: 多日离线累计下跌真实报价被误拦截冻结!")

            # 4b) 上游接口错乱返回单笔闪崩脏数据 (prev_close=74.50, price=5.00) -> 必须拦截！
            ok_corrupt_tick = pb.is_valid_quote_tick(
                "601000", 5.00, ref_price=74.50, q={"prev_close": 74.50, "up_limit": 81.95, "down_limit": 67.05}
            )
            _assert(ok_corrupt_tick is False, "Suite 4 失败: -93% 单笔脏数据未被拦截!")

            # 4c) 实战验证：持仓旧 last_price=20.00, stop_loss=18.00，关机数日后今日 prev_close=17.50, price=17.10 -> poll_and_match 立即更新并止损平仓！
            pb.reset_paper_account(500_000.0)
            sim_clock["dt"] = datetime.datetime.fromisoformat(f"{sim_days[89]}T10:00:00")
            price_overrides["601000"] = 20.00
            price_matrix["601000"][sim_days[88]] = 20.00
            pb.place_order("601000", "BUY", 0.0, 1000, order_type="MARKET", stop_loss=18.00, take_profit=28.00, horizon=60)
            pb.unlock_t1_for_test()
            # 模拟关机跨多日后：昨日真实收盘已是 17.50，今日现价 17.10 (< 18.00 止损线，且距旧 last_price=20.00 已跌 -14.5% > 12%!)
            price_matrix["601000"][sim_days[88]] = 17.50
            price_overrides["601000"] = 17.10
            sl_logs_l3 = pb.poll_and_match()
            _assert(len(sl_logs_l3) == 1 and "601000" in sl_logs_l3[0], f"Suite 4 失败: 多日离线破位持仓未能解冻触发止损: {sl_logs_l3}")
            price_overrides.clear()

            # ------------------------------------------------------------------
            # Suite 5: 10送10 除权除息日实时同步防断层与全量 qfq 自动重拉 (L4)
            # ------------------------------------------------------------------
            pb.fetch_quotes_batch = orig_fetch_batch
            orig_http_fn = fetcher._http
            orig_update_kl = fetcher.update_kline
            reloaded_qfq_calls = []

            try:
                ex_code = "601000"
                prev_d_ex = sim_days[88]
                cur_d_ex = sim_days[89]
                raw_ts_ex = cur_d_ex.replace("-", "") + "150000"
                with db.get_conn() as conn:
                    conn.execute("DELETE FROM daily_kline WHERE code=? AND date>=?", (ex_code, prev_d_ex))
                    conn.execute(
                        "INSERT INTO daily_kline (code, date, open, high, low, close, volume, amount) VALUES (?,?,?,?,?,?,?,?)",
                        (ex_code, prev_d_ex, 19.80, 20.20, 19.60, 20.00, 1e7, 2e8),
                    )
                # 构造真实腾讯 gtimg 报文：今日发生 10送10 除权，交易所昨收 f[4]=10.00 (与本地未重算的 20.00 差 50% > 0.4%)，现价 f[3]=10.20
                fields = [""] * 55
                fields[0] = "1"
                fields[1] = "除权测试股"
                fields[2] = ex_code
                fields[3] = "10.20"
                fields[4] = "10.00"
                fields[5] = "10.05"
                fields[6] = "150000"
                fields[7] = "85000"
                fields[8] = "65000"
                fields[9] = "10.19"
                fields[10] = "500"
                fields[19] = "10.20"
                fields[20] = "400"
                fields[30] = raw_ts_ex
                fields[32] = "2.00"
                fields[33] = "10.30"
                fields[34] = "9.95"
                fields[35] = "10.20/150000/153000000"
                fields[36] = "150000"
                fields[37] = "15300"
                fields[47] = "11.00"
                fields[48] = "9.00"
                fields[51] = "10.18"
                fake_tx_body = f'v_sh{ex_code}="{"~".join(fields)}";\nv_s_pksh{ex_code}="0.35~0.25~0.20~0.20";\n'

                class _FakeResp:
                    status_code = 200
                    text = fake_tx_body

                class _FakeSession:
                    def get(self, url, timeout=5):
                        return _FakeResp()

                fetcher._http = lambda: _FakeSession()

                def _spy_update_kline(code, start_date="20210101", adjust="qfq", incremental=True, reload=True, qt_bar=None, **kw):
                    reloaded_qfq_calls.append((code, incremental, qt_bar))
                    with db.get_conn() as conn_u:
                        conn_u.execute("UPDATE daily_kline SET open=9.90, high=10.10, low=9.80, close=10.00 WHERE code=? AND date=?", (code, prev_d_ex))
                        conn_u.execute(
                            "INSERT OR REPLACE INTO daily_kline (code, date, open, high, low, close, volume, amount) VALUES (?,?,?,?,?,?,?,?)",
                            (code, cur_d_ex, 10.05, 10.30, 9.95, 10.20, 1.5e7, 1.53e8),
                        )

                fetcher.update_kline = _spy_update_kline
                pb.fetch_quotes_batch([ex_code], sync_kline=True)

                _assert(
                    len(reloaded_qfq_calls) == 1 and reloaded_qfq_calls[0][0] == ex_code and reloaded_qfq_calls[0][1] is False,
                    f"Suite 5 失败: 除权除息断层未触发全量前复权(incremental=False)重拉: {reloaded_qfq_calls}",
                )
                with db.get_conn() as conn:
                    last2 = conn.execute(
                        "SELECT date, close FROM daily_kline WHERE code=? ORDER BY date DESC LIMIT 2", (ex_code,)
                    ).fetchall()
                _assert(
                    len(last2) == 2 and abs(last2[0][1] - 10.20) < 0.01 and abs(last2[1][1] - 10.00) < 0.01,
                    f"Suite 5 失败: 除权后日线未平滑对齐: {last2}",
                )
            finally:
                fetcher._http = orig_http_fn
                fetcher.update_kline = orig_update_kl
                pb.fetch_quotes_batch = lambda codes, sync_kline=False: {
                    str(c).zfill(6): _get_sim_quote(c) for c in (codes or []) if c
                }

            # ------------------------------------------------------------------
            # Suite 6: 60日盘中红绿灯 23.5%~28.5% 迟滞防抖与真实归因文案校验 (O1)
            # ------------------------------------------------------------------
            ck._LIVE_REGIME_CACHE["ts"] = 0.0
            ck._LIVE_REGIME_CACHE["by_h"] = {}
            # 模拟上证跌破 MA20 (3080 < MA20 3280)，宽度在 25% 临界线附近反复拉锯
            seq_up_ratios = [26.0, 24.4, 25.3, 23.9, 22.8, 26.2, 29.1]
            observed_codes = []
            prev_rg = None
            for ur in seq_up_ratios:
                res_rg = ck.evaluate_live_intraday_regime(
                    horizon=60,
                    ttl_sec=0.0,
                    mock_activity={"上涨": int(ur * 50), "下跌": int((100 - ur) * 50), "平盘": 0, "涨停": 20, "跌停": 8},
                    mock_indexes={"sh000001": {"name": "上证指数", "price": 3080.0, "chg_pct": -0.85}},
                    prev_regime=prev_rg,
                )
                cur_rg = res_rg["regime"]
                observed_codes.append(cur_rg)
                prev_rg = cur_rg
                if cur_rg == "BULL":
                    _assert(
                        "指数站稳均线" not in str(res_rg.get("trigger_reason") or ""),
                        f"Suite 6 失败: 指数已破 MA20 却仍输出失真文案: {res_rg.get('trigger_reason')}",
                    )
            expected_codes = ["BULL", "BULL", "BULL", "BULL", "NEUTRAL", "NEUTRAL", "BULL"]
            _assert(
                observed_codes == expected_codes,
                f"Suite 6 失败: 60日迟滞防抖状态序列不符合预期: got={observed_codes} vs expected={expected_codes}",
            )

            # ------------------------------------------------------------------
            # Suite 7: 自定义收紧 (-15%) 与手工放宽止损在早盘计划中双向严格生效 (S2)
            # ------------------------------------------------------------------
            pb.reset_paper_account(500_000.0)
            sim_clock["dt"] = datetime.datetime.fromisoformat(f"{sim_days[89]}T09:36:00")
            price_matrix["601002"][sim_days[88]] = 20.00
            price_overrides["601002"] = 20.00
            pb.place_order("601002", "BUY", 0.0, 1000, order_type="MARKET", stop_loss=17.00, take_profit=30.00, horizon=60)
            pb.unlock_t1_for_test()
            # 7a) 若手工将止损放宽至 16.50，而现价跌至 17.80 (可能低于窄 ATR 线但高于 16.50)，早盘 build_one_click_plan 绝不能擅自清退！
            pb.update_position_sltp(code="601002", stop_loss=16.50)
            price_matrix["601002"][sim_days[88]] = 18.20
            price_overrides["601002"] = 17.80
            plan_s7a = pb.build_one_click_plan(candidate_rows=[], horizon=60, max_buy_count=0)
            _assert(len(plan_s7a["sell_plan"]) == 0, f"Suite 7a 失败: 现价(17.80)高于自定义止损(16.50)却被早盘误清退: {plan_s7a['sell_plan']}")
            # 7b) 将止损收紧至 -15% (17.00)，现价 16.95 <= 17.00 -> 立即生成止损卖单！
            pb.update_position_sltp(code="601002", stop_loss=17.00)
            price_overrides["601002"] = 16.95
            plan_s7b = pb.build_one_click_plan(candidate_rows=[], horizon=60, max_buy_count=0)
            _assert(
                len(plan_s7b["sell_plan"]) == 1 and "17.00" in plan_s7b["sell_plan"][0]["reason"],
                f"Suite 7b 失败: 收紧后的 -15% 止损线(17.00)未触发: {plan_s7b['sell_plan']}",
            )
            price_overrides.clear()

            # ------------------------------------------------------------------
            # Suite 8a: 在隔离库内运行原生 7 场景 18 项混沌故障注入自检
            # ------------------------------------------------------------------
            pb.fetch_quotes_batch = orig_fetch_batch
            pb.fetch_quote_fast = orig_fetch_fast
            pb.analyze_intraday_structure = orig_fetch_1m
            pb._now_str = orig_pb_now
            pb._today_str = orig_pb_today
            ap._now_str = orig_ap_now
            ap._today_str = orig_ap_today
            pb.get_trading_session_state = orig_session_fn
            ck.load_cockpit_state = orig_load_ck
            market_data.fetch_market_activity = orig_live_act
            market_data.fetch_index_spot = orig_live_idx
            ap._ask_ai_devil_advocate = orig_ai_devil

            chaos_res = ap.run_chaos_failsafe_selftest()
            _assert(
                bool(chaos_res.get("ok")) and int(chaos_res.get("passed_count") or 0) == int(chaos_res.get("total_count") or 18),
                f"Suite 8 混沌故障注入未全绿: {chaos_res}",
            )

            return {
                "lifecycle": lifecycle_milestones,
                "chaos_passed": f"{chaos_res['passed_count']}/{chaos_res['total_count']}",
            }
        finally:
            db.DB_PATH = orig_db_path
            db._WAL_READY = orig_wal
            pb._now_str = orig_pb_now
            pb._today_str = orig_pb_today
            ap._now_str = orig_ap_now
            ap._today_str = orig_ap_today
            pb.get_trading_session_state = orig_session_fn
            pb.fetch_quotes_batch = orig_fetch_batch
            pb.fetch_quote_fast = orig_fetch_fast
            pb.analyze_intraday_structure = orig_fetch_1m
            ck.load_cockpit_state = orig_load_ck
            market_data.fetch_market_activity = orig_live_act
            market_data.fetch_index_spot = orig_live_idx
            ap._ask_ai_devil_advocate = orig_ai_devil
            ap.ai_client.send_webhook_notification = orig_webhook
            fetcher.update_index_kline = orig_upd_idx
            fetcher.update_risk_calendar = orig_upd_rc
            pb._SCHEMA_MIGRATED = orig_schema_mig


def main():
    t0 = time.time()
    real_db_path = db.DB_PATH
    fp_before = _live_db_fingerprint(real_db_path)

    print("=" * 78)
    print("A-Share Probability V4.1 全生命周期自动化仿真与不变量审计套件")
    print("=" * 78)

    s1 = run_suite_1_cockpit_purity()
    print(
        f"[PASS] Suite 1 | 60d候选池纯度审计: {s1['n_picks']}只 | 0杂牌漏入 | "
        f"最高ATR={s1['max_atr_pct']:.2f}% (<=4.80%) | 最深止损={s1['worst_sl_pct']:.2f}% (>=-20.1%) | 覆盖{s1['n_industries']}行业"
    )

    iso = run_isolated_lifecycle_and_edge_suites()
    lc = iso["lifecycle"]
    print("[PASS] Suite 2 | build_one_click_plan 零写库副作用幂等 + 32%单槽预算硬约束 + 波动率反比配重")
    print(
        f"[PASS] Suite 3 | 90交易日连续快进仿真 ({lc['n_total_trades']}笔成交, 期末净值 {lc['final_90d_asset']:,.2f}元):\n"
        f"               - Day 0 首槽={lc['day0_stk_pct']}% (留现={lc['day0_cash_pct']}%) -> Day 20 二槽={lc['day20_stk_pct']}% -> Day 42 红灯后三槽={lc['day42_stk_pct']}%\n"
        f"               - Day 58 满期轮动: 强势展期 {lc['day58_rolled']} 只 + 同日下午立即补仓 {lc['day58_refilled']} 只 (0死锁!)\n"
        f"               - Day 78~79 满期遇红灯跨夜记忆: 次日转绿自动补仓 {lc['day79_recovered_buys']} 只 | 90天x7项复式记账恒等式 100% 闭合"
    )
    print("[PASS] Suite 4 | 多日关机累计跌超15%自动解冻止损 vs -93%单笔脏数据拦截 (L3)")
    print("[PASS] Suite 5 | 10送10除权除息日实时快照防断层 + 自动触发全量前复权(incremental=False)重拉 (L4)")
    print("[PASS] Suite 6 | 60日盘中红绿灯 23.5%~28.5% 迟滞防抖 + 破MA20真实归因文案 (O1)")
    print("[PASS] Suite 7 | 自定义收紧(-15%)与放宽止损线在盘中及早盘计划双向严格生效 (S2)")

    fp_after = _live_db_fingerprint(real_db_path)
    _assert(
        fp_before == fp_after,
        f"严重告警: 真实生产库 stock.db 在测试前后发生变化! before={fp_before} != after={fp_after}",
    )
    print(
        f"[PASS] Suite 8 | 原生混沌故障注入 ({iso['chaos_passed']}) + 生产库 stock.db 零污染 SHA256 指纹核验 ({fp_after['sha256'][:12]}...)"
    )
    print("=" * 78)
    print(f"ALL 8 AUTOMATED LIFECYCLE AUDIT SUITES PASSED IN {time.time() - t0:.2f}s!")


if __name__ == "__main__":
    main()
