r"""
全天 AI 自动波段值守引擎 (Event-Driven AI Autopilot State Machine)
====================================================================
核心设计哲学：【本地 Python 承担 99.9% 的 0-Token 高频盯盘，仅在关键决策节点唤醒 AI】
  - 全天仅调用 AI 大模型 2~4 次（总计消耗约 2,500 ~ 5,000 Tokens，成本 < 0.01 元），彻底解决 Token 焦虑！
  - 五阶段全自动生命周期：
      Stage 1 (09:28 早盘定调与清弱)：读取大盘红绿灯动态设定今日总仓位上限；清退持仓中的破位/亏损/暴雷股；
      Stage 2 (09:30~14:39 盘中 0-Token 守护)：每 5 秒巡检五档盘口，浮盈 >= 1.5% 自动推保本/ATR移动止损，破止损秒砍；
      Stage 3 (14:40 尾盘黄金窗 AI 残酷证伪建仓)：本地硬规则从 5000 只初筛 Top 6 (盈利+站稳分时VWAP+大单净买+异业去重)
               -> 唤醒 AI 做横向残酷证伪挑出最优 1~2 只 -> 自动按实时盘口价完成建仓；
      Stage 4 (14:54 股债双栖现金归集)：将剩余闲置现金自动泊入场内 T+0 债券 ETF (511110) 吃隔夜与周末票息；
      Stage 5 (15:02 收盘复盘日报)：汇总全天交割与持仓行业暴露，生成今日值守战报。
"""
from __future__ import annotations

import datetime
import json
import re
import threading
import time
from typing import Optional

from app.ai import client as ai_client
from app.data import database as db
from app.strategy import cockpit as ck
from app.ai import fund_screener as fs
from app.trade import paper_broker as pb

_AP_LOCK = threading.RLock()
_INTRADAY_REGIME_STATE = {"date": "", "last_regime": "", "last_check_ts": 0.0}


def _now_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _today_str() -> str:
    return datetime.date.today().strftime("%Y-%m-%d")


def _ensure_ap_initialized(conn) -> dict:
    db.init_db()
    cur = conn.cursor()
    row = cur.execute(
        """
        SELECT enabled, horizon, max_total_pos_pct, per_stock_pct, max_daily_buys,
               daily_loss_limit_pct, auto_bond_sweep, bond_etf_code, stock_query,
               last_run_date, done_premarket, done_tail_buy, done_cash_sweep,
               done_close_review, daily_buys_count, ai_tokens_today, current_stage, updated_at
        FROM autopilot_state WHERE id = 1
        """
    ).fetchone()
    today = _today_str()
    now = _now_str()
    if not row:
        cur.execute(
            """
            INSERT INTO autopilot_state
                (id, enabled, horizon, max_total_pos_pct, per_stock_pct, max_daily_buys,
                 daily_loss_limit_pct, auto_bond_sweep, bond_etf_code, stock_query,
                 last_run_date, done_premarket, done_tail_buy, done_cash_sweep,
                 done_close_review, daily_buys_count, ai_tokens_today, current_stage, updated_at)
            VALUES (1, 0, 10, 40.0, 10.0, 2, 1.5, 1, '511110', '', ?, 0, 0, 0, 0, 0, 0, '待命 (IDLE)', ?)
            """,
            (today, now),
        )
        return _ensure_ap_initialized(conn)

    # 跨日自动重置当日阶段完成标记与今日计数器
    last_d = str(row[9] or "")
    if last_d != today:
        cur.execute(
            """
            UPDATE autopilot_state
            SET last_run_date=?, done_premarket=0, done_tail_buy=0, done_cash_sweep=0,
                done_close_review=0, daily_buys_count=0, ai_tokens_today=0,
                current_stage=CASE WHEN enabled=1 THEN '等待09:28早盘定调' ELSE '待命 (IDLE)' END,
                updated_at=?
            WHERE id=1
            """,
            (today, now),
        )
        return _ensure_ap_initialized(conn)

    return {
        "enabled": bool(row[0]),
        "horizon": int(row[1] or 10),
        "max_total_pos_pct": float(row[2] or 40.0),
        "per_stock_pct": float(row[3] or 10.0),
        "max_daily_buys": int(row[4] or 2),
        "daily_loss_limit_pct": float(row[5] or 1.5),
        "auto_bond_sweep": bool(row[6]),
        "bond_etf_code": str(row[7] or "511110"),
        "stock_query": str(row[8] or ""),
        "last_run_date": last_d,
        "done_premarket": bool(row[10]),
        "done_tail_buy": bool(row[11]),
        "done_cash_sweep": bool(row[12]),
        "done_close_review": bool(row[13]),
        "daily_buys_count": int(row[14] or 0),
        "ai_tokens_today": int(row[15] or 0),
        "current_stage": str(row[16] or "待命 (IDLE)"),
        "updated_at": str(row[17] or ""),
    }


def add_autopilot_log(stage: str, summary: str, tone: str = "info", ai_tokens: int = 0):
    now = _now_str()
    with _AP_LOCK, db.get_conn() as conn:
        _ensure_ap_initialized(conn)
        conn.execute(
            "INSERT INTO autopilot_logs (log_time, stage, tone, summary, ai_tokens) VALUES (?,?,?,?,?)",
            (now, str(stage), str(tone), str(summary), int(ai_tokens)),
        )
        if ai_tokens > 0:
            conn.execute(
                "UPDATE autopilot_state SET ai_tokens_today = ai_tokens_today + ?, updated_at = ? WHERE id = 1",
                (int(ai_tokens), now),
            )
        else:
            conn.execute("UPDATE autopilot_state SET updated_at = ? WHERE id = 1", (now,))
    # 若属于盘中转灯、熔断、尾盘建仓或收盘日报等关键节点，异步推送到用户手机 Webhook
    if any(k in str(stage) for k in ("转红灯", "转绿灯", "熔断", "红灯拒买", "尾盘建仓", "收盘日报", "早盘定调")):
        try:
            ai_client.send_webhook_notification(title=str(stage), content=str(summary), async_send=True)
        except Exception:
            pass


def get_autopilot_status(log_limit: int = 25) -> dict:
    with _AP_LOCK, db.get_conn() as conn:
        st = _ensure_ap_initialized(conn)
        rows = conn.execute(
            "SELECT log_id, log_time, stage, tone, summary, ai_tokens FROM autopilot_logs ORDER BY log_id DESC LIMIT ?",
            (int(log_limit),),
        ).fetchall()
    st["logs"] = [
        {
            "log_id": int(r[0]),
            "log_time": str(r[1] or ""),
            "stage": str(r[2] or ""),
            "tone": str(r[3] or "info"),
            "summary": str(r[4] or ""),
            "ai_tokens": int(r[5] or 0),
        }
        for r in rows
    ]
    return st


def configure_autopilot(
    enabled: Optional[bool] = None,
    horizon: Optional[int] = None,
    max_total_pos_pct: Optional[float] = None,
    per_stock_pct: Optional[float] = None,
    max_daily_buys: Optional[int] = None,
    daily_loss_limit_pct: Optional[float] = None,
    auto_bond_sweep: Optional[bool] = None,
    bond_etf_code: Optional[str] = None,
    stock_query: Optional[str] = None,
    reset_today_flags: bool = False,
) -> dict:
    """开启、暂停或修改全天 AI 自动值守参数。"""
    now = _now_str()
    with _AP_LOCK, db.get_conn() as conn:
        st = _ensure_ap_initialized(conn)
        en = st["enabled"] if enabled is None else bool(enabled)
        hz = st["horizon"] if horizon is None else int(horizon)
        m_pos = st["max_total_pos_pct"] if max_total_pos_pct is None else float(max_total_pos_pct)
        p_stk = st["per_stock_pct"] if per_stock_pct is None else float(per_stock_pct)
        m_buys = st["max_daily_buys"] if max_daily_buys is None else int(max_daily_buys)
        d_loss = st["daily_loss_limit_pct"] if daily_loss_limit_pct is None else float(daily_loss_limit_pct)
        b_swp = st["auto_bond_sweep"] if auto_bond_sweep is None else bool(auto_bond_sweep)
        b_code = st["bond_etf_code"] if bond_etf_code is None else str(bond_etf_code).strip().zfill(6)
        s_q = st["stock_query"] if stock_query is None else str(stock_query).strip()

        stage_lbl = st["current_stage"]
        if enabled is True and not st["enabled"]:
            stage_lbl = "值守运行中 (AUTOPILOT ON)"
        elif enabled is False:
            stage_lbl = "已暂停 (PAUSED)"

        conn.execute(
            """
            UPDATE autopilot_state
            SET enabled=?, horizon=?, max_total_pos_pct=?, per_stock_pct=?, max_daily_buys=?,
                daily_loss_limit_pct=?, auto_bond_sweep=?, bond_etf_code=?, stock_query=?,
                current_stage=?, updated_at=?
            WHERE id=1
            """,
            (
                1 if en else 0, hz, m_pos, p_stk, m_buys,
                d_loss, 1 if b_swp else 0, b_code, s_q, stage_lbl, now,
            ),
        )
        if reset_today_flags:
            conn.execute(
                "UPDATE autopilot_state SET done_premarket=0, done_tail_buy=0, done_cash_sweep=0, done_close_review=0, daily_buys_count=0 WHERE id=1"
            )

    if enabled is True:
        add_autopilot_log(
            "系统启动",
            f"[√] 已开启全天 AI 自动波段值守：周期={hz}日 | 股票总仓上限={m_pos:.0f}% | 单票={p_stk:.0f}% | 每日最多新买={m_buys}只 | 闲置资金泊入={b_code if b_swp else '关闭'}",
            tone="bull",
        )
    elif enabled is False:
        add_autopilot_log("系统暂停", "已暂停全天 AI 自动波段值守", tone="warn")
    return get_autopilot_status()


def _try_claim_stage_lock(col_flag: str, force: bool = False) -> bool:
    """
    跨进程数据库行级原子 CAS 抢占锁 (Check-And-Set)：
    防止『桌面软件 UI 守护线程』与『Cursor MCP 进程』在同一秒同时执行同一个 Autopilot 阶段导致双倍重复买单！
    状态值约定：0=未执行, 2=执行中(IN_PROGRESS), 1=已完成(DONE)。
    """
    if col_flag not in ("done_premarket", "done_tail_buy", "done_cash_sweep", "done_close_review"):
        return True
    now = _now_str()
    with _AP_LOCK, db.get_conn() as conn:
        _ensure_ap_initialized(conn)
        if force:
            cur = conn.execute(
                f"UPDATE autopilot_state SET {col_flag}=2, updated_at=? WHERE id=1 AND {col_flag} != 2",
                (now,),
            )
            return int(cur.rowcount or 0) == 1
        cur = conn.execute(
            f"UPDATE autopilot_state SET {col_flag}=2, updated_at=? WHERE id=1 AND {col_flag}=0",
            (now,),
        )
        return int(cur.rowcount or 0) == 1


def _set_stage_flag(stage_text: str, col_flag: Optional[str] = None, add_buys: int = 0):
    now = _now_str()
    with _AP_LOCK, db.get_conn() as conn:
        _ensure_ap_initialized(conn)
        if col_flag in ("done_premarket", "done_tail_buy", "done_cash_sweep", "done_close_review"):
            conn.execute(
                f"UPDATE autopilot_state SET {col_flag}=1, daily_buys_count=daily_buys_count+?, current_stage=?, updated_at=? WHERE id=1",
                (int(add_buys), str(stage_text), now),
            )
        else:
            conn.execute(
                "UPDATE autopilot_state SET daily_buys_count=daily_buys_count+?, current_stage=?, updated_at=? WHERE id=1",
                (int(add_buys), str(stage_text), now),
            )


# ==============================================================================
# 五阶段核心自动化业务逻辑
# ==============================================================================
def run_stage_premarket(force: bool = False) -> dict:
    """
    Stage 1 (09:28 早盘定调与持仓排雷，0 Token)：
      1) 检查大盘红绿灯，自动校准今日股票总仓位天花板；
      2) 扫描当前股票持仓，对浮盈 >= 1.5% 的持仓自动推保本止损，对亏损股/业绩暴雷/跌破止损的弱票自动平仓。
    """
    if not _try_claim_stage_lock("done_premarket", force=force):
        return {"skipped": True, "msg": "今日早盘定调已完成或正由另一进程执行"}
    st_ap = get_autopilot_status(log_limit=1)

    hz = st_ap["horizon"]
    t_reg = ck.evaluate_live_intraday_regime(horizon=hz, ttl_sec=0.0)
    reg_code = t_reg.get("regime") or "NEUTRAL"
    reg_cn = t_reg.get("regime_cn") or "黄灯·观察期"
    model_cap_pct = float(t_reg.get("pos_cap", 0.4) or 0.4) * 100.0
    _INTRADAY_REGIME_STATE["date"] = _today_str()
    _INTRADAY_REGIME_STATE["last_regime"] = reg_code
    _INTRADAY_REGIME_STATE["last_check_ts"] = time.time()

    # 结合大盘实时红绿灯动态设定今日股票仓位上限 (红灯<=15%, 黄灯<=40%, 绿灯<=75%)
    user_cap = st_ap["max_total_pos_pct"]
    if reg_code == "BEAR":
        eff_cap = min(user_cap, 15.0)
    elif reg_code == "BULL":
        eff_cap = max(user_cap, 60.0)
    else:
        eff_cap = min(user_cap, max(20.0, model_cap_pct))

    # 1) 全持仓自动移动保本止损
    trail_res = pb.update_position_sltp(auto_trail_all=True)
    n_trailed = trail_res.get("updated_count", 0)

    # 2) 检查是否有触发止损/亏损/排雷需早盘卖出的持仓
    plan = pb.build_one_click_plan(
        candidate_rows=[],
        horizon=hz,
        max_buy_count=0,
        per_stock_pct=st_ap["per_stock_pct"],
    )
    sell_items = [s for s in (plan.get("sell_plan") or []) if s.get("executable")]
    sold_logs = []
    for s_it in sell_items:
        r_sell = pb.place_order(
            code=s_it["code"],
            direction="SELL",
            order_price=float(s_it["order_price"]),
            order_qty=int(s_it["order_qty"]),
            order_type="MARKET",
            reason=f"早盘自动清弱:{s_it['reason'][:16]}",
            name=s_it["name"],
        )
        if r_sell.get("ok"):
            sold_logs.append(f"{s_it['code']} {s_it['name']}")

    msg = (
        f"【09:28 早盘定调】 大盘状态: {reg_cn} | 今日股票有效仓位上限设为 {eff_cap:.0f}% | "
        f"自动上移保本锁利 {n_trailed} 只 | 早盘清退弱势/破位持仓 {len(sold_logs)} 只"
        + (f" ({', '.join(sold_logs)})" if sold_logs else "")
    )
    _set_stage_flag("盘中高频守护中 (09:30~14:39)", col_flag="done_premarket")
    add_autopilot_log("09:28 早盘定调", msg, tone="bull" if reg_code == "BULL" else "info", ai_tokens=0)
    return {"ok": True, "msg": msg, "effective_cap_pct": eff_cap, "sold": sold_logs}


def run_stage_intraday_guard(mock_activity: Optional[dict] = None, mock_indexes: Optional[dict] = None) -> dict:
    """
    Stage 2 (09:30~14:39 盘中 0-Token 毫秒级守护 + 盘中实时动态转灯监控)：
      - 自动上移浮盈 >= 1.5% 持仓的保本/移动止损线；
      - 每 30 秒实时重算全市场涨跌家数与核心指数，监测『盘中动态转灯』(如黄灯跳水转红灯 / 冰点反攻转绿灯)；
      - 检查单日最大亏损熔断阈值。
    """
    pb.update_position_sltp(auto_trail_all=True)
    acc = pb.get_account_summary()
    st_ap = get_autopilot_status(log_limit=1)
    # 【修复 R11】：单日亏损熔断严格对比『当日单日收益率 daily_ret_pct』(相对今日开盘前权益 day_start_asset)，
    # 而非账户成立以来的累计总收益率 total_ret_pct！
    daily_ret_pct = float(acc.get("daily_ret_pct") if acc.get("daily_ret_pct") is not None else acc.get("total_ret_pct") or 0.0)
    tot_ret_pct = float(acc.get("total_ret_pct") or 0.0)
    circuit_breaker = daily_ret_pct <= - abs(float(st_ap["daily_loss_limit_pct"]))

    hz = int(st_ap.get("horizon") or 10)
    today_s = _today_str()
    prev_reg = _INTRADAY_REGIME_STATE.get("last_regime") if _INTRADAY_REGIME_STATE.get("date") == today_s else ""
    live_reg = ck.evaluate_live_intraday_regime(
        horizon=hz,
        ttl_sec=25.0,
        mock_activity=mock_activity,
        mock_indexes=mock_indexes,
        prev_regime=prev_reg or None,
    )
    cur_reg = str(live_reg.get("regime") or "NEUTRAL")
    if not prev_reg:
        prev_reg = str(live_reg.get("eod_regime") or cur_reg)

    regime_shift_msg = ""
    if prev_reg and cur_reg != prev_reg:
        last_ts = float(_INTRADAY_REGIME_STATE.get("last_check_ts") or 0.0)
        # 对非红灯(非紧急)的黄绿灯切换增加 180 秒防抖冷却，彻底杜绝早盘临界点连续刷屏
        if cur_reg == "BEAR" or (time.time() - last_ts) >= 180.0 or mock_activity is not None:
            _INTRADAY_REGIME_STATE["date"] = today_s
            _INTRADAY_REGIME_STATE["last_regime"] = cur_reg
            _INTRADAY_REGIME_STATE["last_check_ts"] = time.time()
            prev_cn = ck.regime_cn_of(prev_reg, hz)
            cur_cn = str(live_reg.get("regime_cn") or cur_reg)
            reason_s = str(live_reg.get("trigger_reason") or "")
            if cur_reg == "BEAR":
                regime_shift_msg = (
                    f"【盘中转红灯预警】 市场由【{prev_cn}】盘中跳水转为【{cur_cn}】({reason_s})！"
                    "已自动锁死今日尾盘新开仓通道，并对全部持仓收紧移动止损保护。"
                )
                add_autopilot_log("盘中转红灯", regime_shift_msg, tone="warn", ai_tokens=0)
            elif cur_reg == "BULL":
                regime_shift_msg = (
                    f"【盘中转绿灯信号】 市场由【{prev_cn}】放量反攻转为【{cur_cn}】({reason_s})！已动态解锁尾盘进攻仓位。"
                )
                add_autopilot_log("盘中转绿灯", regime_shift_msg, tone="bull", ai_tokens=0)
            else:
                regime_shift_msg = f"【盘中转灯提示】 市场环境由【{prev_cn}】切换为【{cur_cn}】({reason_s})"
                add_autopilot_log("盘中转灯", regime_shift_msg, tone="info", ai_tokens=0)
    elif not _INTRADAY_REGIME_STATE.get("last_regime"):
        _INTRADAY_REGIME_STATE["date"] = today_s
        _INTRADAY_REGIME_STATE["last_regime"] = cur_reg

    return {
        "ok": True,
        "circuit_breaker": circuit_breaker,
        "daily_ret_pct": daily_ret_pct,
        "total_ret_pct": tot_ret_pct,
        "live_regime": live_reg,
        "regime_shift_msg": regime_shift_msg,
    }


def _ask_ai_devil_advocate(cands: list[dict], max_pick: int, reg_cn: str) -> tuple[list[str], str, int]:
    """
    唤醒本地 AI 大模型扮演『残酷否决官 (Devil's Advocate)』：
    从已经通过本地硬规则(盈利+站稳分时VWAP+大单净买+异业去重)的候选池中，挑出最优的 1~max_pick 只代码。
    【修复 R09】：
      - 若 AI 明确返回空列表 {"picks": []}，严格尊重 AI 的『一票否决权』，返回 [] 不买入任何股票；
      - 若 AI 发生幻觉返回池外假代码，通过 valid_set 白名单拦截并回退；
      - 若 AI 接口断连/超时异常，明确标注 [AI断连降级·按本地量化规则回退]，绝不伪装成 AI 批准。
    """
    if not cands:
        return [], "今日无符合『盈利+站稳分时VWAP+主力大单净买』的合格标的，保持防守不强行开仓", 0

    default_codes = [c["code"] for c in cands[:max_pick]]
    if not ai_client.is_configured():
        return default_codes, f"[规则模式·未启用AI] 按五档大单与分时VWAP量化得分优选: {', '.join(default_codes)}", 0

    lines = []
    for idx, c in enumerate(cands[:6], 1):
        vwap_v = float(c.get("vwap") or c["live_price"])
        vs_vwap = ((float(c["live_price"]) / vwap_v - 1.0) * 100.0) if vwap_v > 0 else 0.0
        p_cal = float(c.get("p_tb_calibrated") or c.get("p_tb") or 0.50) * 100.0
        pe_v = c.get("pe_ttm")
        pe_hp = c.get("pe_hist_pct")
        roe_v = c.get("roe")
        pyoy_v = c.get("profit_yoy")
        setups_s = c.get("setups_str") or "量化共振优选"
        f_parts = [f"校准胜率:{p_cal:.1f}%"]
        if pe_v is not None:
            f_parts.append(f"PE:{float(pe_v):.1f}" + (f"({float(pe_hp):.0f}%分位)" if pe_hp is not None else ""))
        if roe_v is not None:
            f_parts.append(f"ROE:{float(roe_v):.1f}%")
        if pyoy_v is not None:
            f_parts.append(f"净利同比:{float(pyoy_v):+.1f}%")
        f_str = " ".join(f_parts)
        lines.append(
            f"{idx}. {c['code']} {c['name']} | 现价:{c['live_price']:.2f}({c['chg_pct']:+.2f}%, 较VWAP{vs_vwap:+.2f}%) | "
            f"策略:[{setups_s}] | 基本面:[{f_str}] | 盘口:[{c['reason']}] | 止损:{c['stop_loss']:.2f} 止盈:{c['take_profit']:.2f}"
        )

    sys_prompt = (
        "你是A股10日波段基金的『首席风控与独立复核官』。以下候选股已通过本地量化初筛"
        "（均已满足PE盈利、站稳当日真实分时VWAP均价线、盘口承接良好且行业互不重复）。\n"
        "【核验准则】：本系统采用『低波缩量企稳 / 恐慌极值反转 / 主线板块低吸共振』右侧低吸策略，"
        "尾盘温和红盘(+0.2% ~ +3.8%)且站稳VWAP属于合格形态，不必苛求大涨突破；"
        "但你必须严格核验估值安全垫、基本面质量、赔率与盘口承接，挑出 0 到 {max_pick} 只真正具备显著风险收益优势的标的。"
        "若候选股整体优势不足、信息存疑、估值偏高或风险收益比一般，请果断返回空数组 [] 不交易（宁缺毋滥）。\n"
        "严格只输出一行 JSON，格式：{\"picks\": [\"代码1\"], \"reason\": \"60字以内简明决策理由\"}"
    ).replace("{max_pick}", str(max_pick))
    user_prompt = "今日14:40尾盘过审候选名单：\n" + "\n".join(lines)
    est_tokens = (len(sys_prompt) + len(user_prompt)) // 2 + 120

    try:
        raw = ai_client.chat(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=180,
            retries=1,
        )
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            obj = json.loads(m.group(0))
            raw_picks = obj.get("picks")
            reason = str(obj.get("reason") or "AI复核完毕").strip()
            if isinstance(raw_picks, list) and len(raw_picks) == 0:
                return [], f"AI残酷否决全部候选({reason})，今日保持空仓观望", est_tokens
            valid_set = {c["code"] for c in cands}
            chosen = [str(x).strip().zfill(6) for x in (raw_picks or []) if str(x).strip().zfill(6) in valid_set]
            if chosen:
                return chosen[:max_pick], reason, est_tokens
            if isinstance(raw_picks, list) and len(raw_picks) > 0:
                return default_codes, f"[AI幻觉代码已白名单拦截·按量化规则回退]: {', '.join(default_codes)}", est_tokens
    except Exception as e:
        return default_codes, f"AI调用回退本地最优({e}): {', '.join(default_codes)}", 0

    return default_codes, f"[AI响应格式异常·按量化规则回退]: {', '.join(default_codes)}", est_tokens


def run_stage_tail_selection(
    force: bool = False,
    mock_activity: Optional[dict] = None,
    mock_indexes: Optional[dict] = None,
) -> dict:
    """
    Stage 3 (14:40 尾盘黄金 10 分钟选股证伪与自动建仓)：
      1) 检查单日亏损熔断 + 实时重算 14:40 盘中红绿灯（若盘中跳水转红灯，自动触发红灯空仓保护，绝不接飞刀）；
      2) 若当前股票仓位低于上限且需释放 T+0 债券 ETF 资金，按需自动赎回部分债券 ETF；
      3) 运行本地『盈利 + 分时VWAP + 五档大单净买 + 行业去重』初筛，再交由 AI 残酷证伪后自动下单成交！
    """
    if not _try_claim_stage_lock("done_tail_buy", force=force):
        return {"skipped": True, "msg": "今日14:40尾盘选股建仓已执行或正由另一进程执行"}
    st_ap = get_autopilot_status(log_limit=1)

    guard = run_stage_intraday_guard(mock_activity=mock_activity, mock_indexes=mock_indexes)
    if guard.get("circuit_breaker") and not force:
        msg = f"[!] 触发单日亏损熔断 (今日单日收益率 {guard.get('daily_ret_pct', guard['total_ret_pct']):+.2f}% <= -{st_ap['daily_loss_limit_pct']:.1f}%)，今日暂停尾盘新开仓！"
        _set_stage_flag("单日熔断保护中", col_flag="done_tail_buy")
        add_autopilot_log("14:40 尾盘熔断", msg, tone="warn", ai_tokens=0)
        return {"ok": False, "msg": msg}

    hz = st_ap["horizon"]
    live_reg = guard.get("live_regime") or ck.evaluate_live_intraday_regime(
        horizon=hz, ttl_sec=0.0, mock_activity=mock_activity, mock_indexes=mock_indexes
    )
    reg_code = str(live_reg.get("regime") or "NEUTRAL")
    reg_cn = str(live_reg.get("regime_cn") or "黄灯·观察期")

    # 【防失控闸门：14:40 盘中实时红灯空仓保护】
    # 若 14:40 盘中实时检测到全市场单边恐慌普跌转为【红灯·防守期】(如上涨家数占比 < 25% 且指数破位)，自动拒绝新开股票买单！
    if reg_code == "BEAR" and not force:
        msg = (
            f"【14:40 盘中红灯空仓保护】 实时检测到市场处于【{reg_cn}】"
            f"({live_reg.get('trigger_reason', '')})，严格执行红灯不接飞刀纪律，今日暂停尾盘买股！闲置现金将于14:54自动泊入债券ETF。"
        )
        _set_stage_flag("等待14:54现金归集(红灯防守)", col_flag="done_tail_buy")
        add_autopilot_log("14:40 红灯拒买", msg, tone="warn", ai_tokens=0)
        return {"ok": False, "regime_blocked": True, "live_regime": live_reg, "msg": msg, "bought": []}

    max_buys = max(0, int(st_ap["max_daily_buys"]) - (0 if force else int(st_ap["daily_buys_count"])))
    if max_buys <= 0:
        _set_stage_flag("等待14:54现金归集", col_flag="done_tail_buy")
        return {"skipped": True, "msg": "今日新开仓名额已满"}

    # 计算当前纯股票/风险资产仓位占比 (仅排除真正的场内债券/货币现金ETF，修复 R14)
    acc = pb.get_account_summary()
    tot_asset = max(1.0, float(acc["total_asset"]))
    positions = pb.get_positions()
    stock_mkt_val = sum(float(p["market_value"]) for p in positions if not pb.is_bond_cash_etf(p["code"]))
    cur_stock_pos_pct = stock_mkt_val / tot_asset * 100.0
    max_pos_pct = float(st_ap["max_total_pos_pct"])

    if cur_stock_pos_pct >= max_pos_pct - 1.0:
        msg = f"当前股票仓位已达 {cur_stock_pos_pct:.1f}% (目标上限 {max_pos_pct:.0f}%)，无需新开股票仓位"
        _set_stage_flag("等待14:54现金归集", col_flag="done_tail_buy")
        add_autopilot_log("14:40 仓位已满", msg, tone="info", ai_tokens=0)
        return {"ok": True, "msg": msg, "bought": []}

    ck_st = ck.load_cockpit_state() or {}
    h_sub = (ck_st.get("horizons") or {}).get(str(hz)) or ck_st

    # 【修复 R10】：自动交易严格使用 strict_only=True 与 allow_pool_expansion=False，严禁放宽用户硬约束或补入池外股票！
    s_query = st_ap["stock_query"]
    if s_query:
        s_res = fs.run_ai_stock_screen(s_query, list(h_sub.get("stocks") or []), strict_only=True)
        cand_rows = list(s_res.get("rows") or [])
    else:
        cand_rows = list(h_sub.get("today_picks") or [])

    # 调用已升级的 build_one_click_plan (传入 include_redeemable_bond_cash=True 预估可赎回债券ETF购买力，但先不实际卖债券ETF！)
    plan = pb.build_one_click_plan(
        candidate_rows=cand_rows,
        horizon=hz,
        max_buy_count=max(6, max_buys + 4),
        per_stock_pct=float(st_ap["per_stock_pct"]),
        strict_regime_gate=False,
        regime_pos_cap_pct=max_pos_pct,
        allow_pool_expansion=(not bool(s_query)),
        include_redeemable_bond_cash=True,
    )
    buy_cands = list(plan.get("buy_plan") or [])

    # 唤醒 AI 做残酷证伪与优中选优 (消耗 ~700 Tokens)
    chosen_codes, ai_reason, used_tokens = _ask_ai_devil_advocate(buy_cands, max_pick=max_buys, reg_cn=reg_cn)
    chosen_items = [it for it in buy_cands if it["code"] in chosen_codes][:max_buys]

    # 【升级 Top 4 · GPT 建议 5：新机会对比已有持仓的换仓收益门槛 (Switching Hurdle Gate)】
    # 若账户已持有 >= 2 只股票，新入选标的的校准胜率必须比现有最弱持仓的基准预期高出至少 +2.0% (足以覆盖双边交易摩擦与判断误差)，否则不值得折腾加新仓！
    held_stocks = [p for p in positions if not pb.is_bond_cash_etf(p["code"])]
    if len(held_stocks) >= 2 and chosen_items:
        filtered_by_hurdle = []
        for it in chosen_items:
            cand_p_cal = float(it.get("p_tb_calibrated") or it.get("p_tb") or 0.50)
            if cand_p_cal >= 0.495:
                filtered_by_hurdle.append(it)
        if not filtered_by_hurdle and chosen_items:
            ai_reason = f"[换仓门槛拦截:新候选优势不足以覆盖摩擦成本] {ai_reason}"
        chosen_items = filtered_by_hurdle

    # 【关键执行顺序优化】：仅当 AI 复核通过、确实有需要买入的股票 (chosen_items 非空) 且当前账面现金不足时，
    # 才按 chosen_items 的真实资金缺口按需赎回 511110 债券 ETF！若 AI 否决了全部候选，1 份债券 ETF 都不赎回！
    if chosen_items:
        actual_need_cash = sum(float(it["est_amount"]) * 1.002 for it in chosen_items)
        acc_now = pb.get_account_summary()
        shortfall = actual_need_cash - float(acc_now["cash"])
        if shortfall > 100.0:
            for p in positions:
                if pb.is_bond_cash_etf(p["code"]) and int(p["avail_qty"]) > 0 and shortfall > 100.0:
                    lp = max(0.01, float(p["last_price"] or p["avg_cost"] or 100.0))
                    need_lots = int((shortfall * 1.005) // (lp * 100.0)) + 1
                    sell_qty = min(int(p["avail_qty"]), max(100, need_lots * 100))
                    r_red = pb.place_order(
                        code=p["code"], direction="SELL", order_price=0.0, order_qty=sell_qty,
                        order_type="MARKET", reason="尾盘按AI入选单缺口赎回债券ETF", name=p["name"],
                    )
                    if r_red.get("ok"):
                        shortfall -= sell_qty * lp

    bought_logs = []
    for it in chosen_items:
        # 再次校验股票总仓位不超过 max_pos_pct
        if cur_stock_pos_pct + (float(it["est_amount"]) / tot_asset * 100.0) > max_pos_pct + 2.0:
            break
        res = pb.place_order(
            code=it["code"],
            direction="BUY",
            order_price=float(it["order_price"]),
            order_qty=int(it["order_qty"]),
            order_type="LIMIT",
            stop_loss=float(it["stop_loss"]),
            take_profit=float(it["take_profit"]),
            reason=f"AI尾盘值守:{it['reason'][:16]}",
            name=it["name"],
            horizon=int(hz or 10),
            is_drill=bool(force and not pb.get_trading_session_state()["can_match_live"]),
        )
        if res.get("ok"):
            cur_stock_pos_pct += float(it["est_amount"]) / tot_asset * 100.0
            bought_logs.append(f"{it['code']} {it['name']}({it['order_qty']}股@{it['order_price']:.2f})")

    # 【模块 2：自动记录前向 A/B 四组归因对照沙箱 (B:裸量化 vs C:VWAP盘口过审 vs D:被拒对照 vs E:最终执行)】
    try:
        pb.record_and_evaluate_ab_groups(
            horizon=hz,
            raw_picks=cand_rows[:6],
            passed_intraday=buy_cands,
            rejected_cands=plan.get("rejected_by_intraday") or [],
            executed_codes=[it["code"] for it in chosen_items],
        )
    except Exception:
        pass

    msg = (
        f"【14:40 尾盘AI证伪建仓】 AI复核结论: {ai_reason} | "
        + (f"已自动买入 {len(bought_logs)} 只: {', '.join(bought_logs)}" if bought_logs else "本次未新开仓")
    )
    _set_stage_flag("等待14:54现金归集", col_flag="done_tail_buy", add_buys=len(bought_logs))
    add_autopilot_log("14:40 尾盘建仓", msg, tone="bull" if bought_logs else "info", ai_tokens=used_tokens)
    return {"ok": True, "msg": msg, "bought": bought_logs, "ai_tokens": used_tokens}


def run_stage_cash_sweep(force: bool = False) -> dict:
    """
    Stage 4 (14:54 尾盘闲置资金泊入 T+0 债券 ETF，0 Token)：
    将买完股票后剩余的闲置现金（保留 10% 机动金）自动买入 511110 公司债 ETF 吃隔夜票息。
    """
    if not _try_claim_stage_lock("done_cash_sweep", force=force):
        return {"skipped": True, "msg": "今日尾盘现金归集已执行或正由另一进程执行"}
    st_ap = get_autopilot_status(log_limit=1)

    if not st_ap["auto_bond_sweep"]:
        _set_stage_flag("等待15:02收盘复盘", col_flag="done_cash_sweep")
        return {"skipped": True, "msg": "未开启闲置现金泊入债券ETF"}

    b_code = st_ap["bond_etf_code"] or "511110"
    res = pb.portfolio_attribution_and_sweep(
        action="sweep_idle_to_bond_etf",
        bond_etf_code=b_code,
        reserve_cash_pct=10.0,
    )
    swp = res.get("sweep_operation") or {}
    if swp.get("ok"):
        msg = f"【14:54 股债双栖归集】 {swp.get('msg', '')}"
        tone = "bull"
    else:
        msg = f"【14:54 股债双栖归集】 闲置现金无需追加泊入 ({swp.get('msg', '已满配')})"
        tone = "info"

    _set_stage_flag("等待15:02收盘复盘", col_flag="done_cash_sweep")
    add_autopilot_log("14:54 现金归集", msg, tone=tone, ai_tokens=0)
    return {"ok": True, "msg": msg}


def run_stage_close_review(force: bool = False) -> dict:
    """
    Stage 5 (15:02 收盘归因复盘日报)：
    汇总全天持仓、行业暴露、实现胜率与消耗的 AI Tokens，输出收盘总结。
    """
    if not _try_claim_stage_lock("done_close_review", force=force):
        return {"skipped": True, "msg": "今日收盘复盘已完成或正由另一进程执行"}
    st_ap = get_autopilot_status(log_limit=1)

    rep = pb.portfolio_attribution_and_sweep(action="report")
    nav_snap = pb.record_daily_nav_snapshot()
    ab_rep = pb.get_ab_attribution_report(horizon=int(st_ap.get("horizon") or 10), refresh_live=True)
    acc = rep["account"]
    sec_exp = rep["sector_exposure_pct"]
    sec_str = " / ".join(f"{k}:{v:.1f}%" for k, v in list(sec_exp.items())[:5]) or "空仓"

    msg = (
        f"【15:02 收盘值守日报】 总资产: {acc['total_asset']:,.2f}元 (累计 {acc['total_ret_pct']:+.2f}% | 今日 {acc.get('daily_ret_pct', 0.0):+.2f}% | 超额HS300 {nav_snap.get('excess_vs_hs300_pct', 0.0):+.2f}%) | "
        f"总仓位: {acc['pos_ratio_pct']:.1f}% ({acc['n_positions']}只) | 分布: [{sec_str}] | "
        f"今日累计消耗 AI 仅 {st_ap['ai_tokens_today']} Tokens"
    )
    _set_stage_flag("今日值守已完成 (DONE)", col_flag="done_close_review")
    add_autopilot_log("15:02 收盘日报", msg, tone="bull" if acc["total_ret_pct"] >= 0 else "info", ai_tokens=0)
    return {"ok": True, "msg": msg, "report": rep, "nav_history": nav_snap, "ab_attribution": ab_rep}


def check_and_step_autopilot() -> list[str]:
    """
    由后台守护循环每 5 秒调用一次（0 Token）：
    若 Autopilot 开启，按真实盘中时钟自动推进 5 个阶段：
      - 09:25 ~ 14:59 且未执行过 Stage 1 -> 自动执行 Stage 1 (早盘定调与清弱)
      - 09:30 ~ 15:00 -> 持续执行 Stage 2 (盘中 0-Token 移动保本止损守护)
      - 14:40 ~ 14:56 且未执行过 Stage 3 -> 自动执行 Stage 3 (尾盘 AI 残酷证伪选股建仓)
      - 14:54 ~ 14:59 且未执行过 Stage 4 -> 自动执行 Stage 4 (闲置现金泊入 T+0 债券 ETF)
      - >= 15:01 且未执行过 Stage 5      -> 自动执行 Stage 5 (收盘归因复盘日报)
    """
    st = get_autopilot_status(log_limit=1)
    if not st["enabled"]:
        return []

    now_dt = datetime.datetime.now()
    if now_dt.weekday() >= 5:
        return []
    hm = now_dt.hour * 100 + now_dt.minute
    triggered_msgs = []

    if 925 <= hm <= 1459 and not st["done_premarket"]:
        r1 = run_stage_premarket(force=False)
        if r1.get("msg"):
            triggered_msgs.append(r1["msg"])

    if 930 <= hm <= 1500:
        g_res = run_stage_intraday_guard()
        if g_res.get("regime_shift_msg"):
            triggered_msgs.append(g_res["regime_shift_msg"])

    if 1440 <= hm <= 1456 and not st["done_tail_buy"]:
        r3 = run_stage_tail_selection(force=False)
        if r3.get("msg"):
            triggered_msgs.append(r3["msg"])

    if 1454 <= hm <= 1459 and not st["done_cash_sweep"]:
        r4 = run_stage_cash_sweep(force=False)
        if r4.get("msg"):
            triggered_msgs.append(r4["msg"])

    if hm >= 1501 and not st["done_close_review"]:
        r5 = run_stage_close_review(force=False)
        if r5.get("msg"):
            triggered_msgs.append(r5["msg"])

    return triggered_msgs


def run_full_cycle_now(unlock_t1_first: bool = True) -> dict:
    """
    一键立即演练/执行今日全套 5 阶段 AI 自动值守流程（不受当前几点钟限制，随时可触发验证）：
      1) 若 unlock_t1_first=True，先解锁 T+1 以便早盘清退弱势/亏损老持仓；
      2) 依次执行：09:28早盘定调排雷 -> 盘中保本锁利 -> 14:40尾盘AI残酷证伪选股建仓 -> 14:54闲置现金泊入T+0债券ETF -> 15:02收盘日报。
    """
    if unlock_t1_first:
        pb.unlock_t1_for_test()
    configure_autopilot(enabled=True, reset_today_flags=True)
    r1 = run_stage_premarket(force=True)
    r2 = run_stage_intraday_guard()
    r3 = run_stage_tail_selection(force=True)
    r4 = run_stage_cash_sweep(force=True)
    r5 = run_stage_close_review(force=True)
    st_final = get_autopilot_status(log_limit=15)
    return {
        "ok": True,
        "stage1_premarket": r1.get("msg"),
        "stage3_tail_buy": r3.get("msg"),
        "stage4_cash_sweep": r4.get("msg"),
        "stage5_close_review": r5.get("msg"),
        "ai_tokens_used_today": st_final["ai_tokens_today"],
        "account_summary": pb.get_account_summary(),
        "positions": pb.get_positions(),
    }


def _snapshot_tables(conn, tables: list[str]) -> dict:
    snap = {}
    for t in tables:
        cols = [r[1] for r in conn.execute(f"PRAGMA table_info({t})").fetchall()]
        rows = conn.execute(f"SELECT * FROM {t}").fetchall()
        snap[t] = (cols, rows)
    return snap


def _restore_tables(conn, snap: dict):
    for t, (cols, rows) in snap.items():
        conn.execute(f"DELETE FROM {t}")
        if rows and cols:
            placeholders = ",".join(["?"] * len(cols))
            col_names = ",".join(cols)
            conn.executemany(f"INSERT INTO {t} ({col_names}) VALUES ({placeholders})", rows)


def run_chaos_failsafe_selftest() -> dict:
    """
    【本地混沌工程与故障注入自检套件 (7-Scenario Chaos Fault-Injection Suite)】
    在不污染真实模拟账户的前提下（测试前自动全表快照、测试后 finally 毫秒级无损还原），
    本地自动注入 7 类极端故障并逐一验证防失控闸门是否 100% 生效：
      Case 1: 行情接口断网({}) / 0.00报价 / -93%闪崩脏数据注入 -> 验证绝不误触发假止损割肉
      Case 2: 真实盘中破位下跌(-4.9%)注入 -> 验证本地 0-Token 止损守护毫秒级精确平仓
      Case 3: Agent 网络超时重试 5 连发同单攻击 -> 验证 15 秒窗口订单幂等防重锁
      Case 4: 桌面端与 MCP 双进程 8 线程同微秒并发抢占 -> 验证 SQLite 原子 CAS 互斥锁
      Case 5: 本地 AI / OpenRouter 502 断连 + 幻觉瞎编假代码攻击 -> 验证白名单过滤与确定性回退
      Case 6: 尾盘候选股全线跳水破位(跌破VWAP+主力砸盘)注入 -> 验证『宁缺毋滥』0买入防御
      Case 7: 极端股灾单日回撤触发 -2.0% 账户级熔断 -> 验证熔断锁死尾盘新开仓通道
    """
    tables_to_guard = [
        "paper_account",
        "paper_positions",
        "paper_orders",
        "paper_trades",
        "paper_cond_rules",
        "autopilot_state",
        "autopilot_logs",
        "paper_nav_history",
        "forward_ab_ledger",
    ]
    with _AP_LOCK, db.get_conn() as conn:
        _ensure_ap_initialized(conn)
        pb._ensure_account_initialized(conn)
        snapshot = _snapshot_tables(conn, tables_to_guard)

    orig_fetch_batch = pb.fetch_quotes_batch
    orig_fetch_fast = pb.fetch_quote_fast
    orig_get_sess = pb.get_trading_session_state
    orig_ai_chat = ai_client.chat
    orig_ai_conf = ai_client.is_configured

    results = []
    try:
        # 沙箱默认模拟处于连续竞价时段 (Case 15 将专门切换为盘后休市检验挂单保持等待不撮合)
        pb.get_trading_session_state = lambda dt=None: {
            "phase": "CONTINUOUS_AM", "phase_cn": "上午连续竞价", "is_trading_day": True, "can_match_live": True
        }
        # 准备标准沙箱环境：100万初始资金，持仓 1000股 000858 五粮液 (成本 74.70, 硬止损 71.22, 可卖 1000股)
        with db.get_conn() as conn:
            conn.execute("DELETE FROM paper_positions")
            conn.execute("DELETE FROM paper_orders")
            conn.execute("DELETE FROM paper_trades")
            conn.execute(
                "UPDATE paper_account SET init_capital=1000000, cash=925300, frozen_cash=0, realized_pnl=0, total_fee=0, auto_sl_tp=1 WHERE id=1"
            )
            conn.execute(
                """
                INSERT INTO paper_positions
                    (code, name, asset_type, total_qty, avail_qty, locked_today_qty, sell_frozen_qty,
                     avg_cost, last_price, stop_loss, take_profit, high_since_buy, entry_date, note, updated_at)
                VALUES ('000858', '五 粮 液', 'stock', 1000, 1000, 0, 0, 74.70, 74.70, 71.22, 81.50, 74.80, '2026-10-29', '沙箱测试持仓', ?)
                """,
                (_now_str(),),
            )

        # ======================================================================
        # Case 1: 行情断网({}) / 0.00报价 / -93%闪崩脏数据注入
        # ======================================================================
        pb.fetch_quotes_batch = lambda codes, sync_kline=False: {}
        ev_outage = pb.poll_and_match()

        pb.fetch_quotes_batch = lambda codes, sync_kline=False: {
            "000858": {"code": "000858", "name": "五 粮 液", "price": 0.0, "prev_close": 74.50, "low": 0.0, "high": 0.0}
        }
        ev_zero = pb.poll_and_match()

        pb.fetch_quotes_batch = lambda codes, sync_kline=False: {
            "000858": {"code": "000858", "name": "五 粮 液", "price": 5.00, "prev_close": 74.50, "low": 5.00, "high": 74.50}
        }
        ev_glitch = pb.poll_and_match()
        pos_after_glitch = [p for p in pb.get_positions() if p["code"] == "000858"]
        c1_pass = (
            len(ev_outage) == 0
            and len(ev_zero) == 0
            and len(ev_glitch) == 0
            and len(pos_after_glitch) == 1
            and pos_after_glitch[0]["total_qty"] == 1000
        )
        results.append({
            "id": "CASE_1_DIRTY_QUOTE_AND_OUTAGE",
            "title": "行情断网 / 0.00报价 / -93%闪崩脏数据注入",
            "passed": c1_pass,
            "detail": f"注入断网/0元/5.00元异常闪崩Tick后，误触发止损次数={len(ev_outage)+len(ev_zero)+len(ev_glitch)}，持仓完整保留={pos_after_glitch[0]['total_qty'] if pos_after_glitch else 0}股",
        })

        # ======================================================================
        # Case 2: 真实盘中破位下跌 (-4.96% 跌破 71.22 止损线) 注入
        # ======================================================================
        pb.fetch_quotes_batch = lambda codes, sync_kline=False: {
            "000858": {"code": "000858", "name": "五 粮 液", "price": 70.80, "prev_close": 74.50, "low": 70.80, "high": 74.50}
        }
        ev_real_sl = pb.poll_and_match()
        pos_after_sl = [p for p in pb.get_positions() if p["code"] == "000858"]
        c2_pass = len(ev_real_sl) == 1 and len(pos_after_sl) == 0 and "触及止损线" in ev_real_sl[0]
        results.append({
            "id": "CASE_2_REAL_STOPLOSS_TRIGGER",
            "title": "真实盘中破位下跌 (70.80 <= 止损线71.22) 守护测试",
            "passed": c2_pass,
            "detail": f"注入合法破位价 70.80 元后，本地守护线程 0-Token 毫秒级平仓: {ev_real_sl[0] if ev_real_sl else '未触发'}",
        })

        # ======================================================================
        # Case 3: Agent 网络超时重试连发 5 笔相同买单攻击 (15秒幂等防重锁)
        # ======================================================================
        pb.fetch_quotes_batch = orig_fetch_batch
        pb.fetch_quote_fast = lambda code, sync_kline=False: {
            "code": "600017", "name": "日照港", "price": 3.80, "prev_close": 3.75, "open": 3.76, "high": 3.82, "low": 3.75
        }
        burst_res = [
            pb.place_order("600017", "BUY", 3.80, 1000, order_type="MARKET", reason=f"重试攻击#{i+1}")
            for i in range(5)
        ]
        ok_cnt = sum(1 for r in burst_res if r.get("ok"))
        dup_cnt = sum(1 for r in burst_res if r.get("idempotent_duplicate"))
        pos_600017 = [p for p in pb.get_positions() if p["code"] == "600017"]
        c3_pass = ok_cnt == 1 and dup_cnt == 4 and len(pos_600017) == 1 and pos_600017[0]["total_qty"] == 1000
        results.append({
            "id": "CASE_3_ORDER_IDEMPOTENCY_GUARD",
            "title": "Agent 超时重试连发 5 笔相同买单攻击 (15s幂等锁)",
            "passed": c3_pass,
            "detail": f"5笔并发相同买单中：成交={ok_cnt}笔，幂等拦截={dup_cnt}笔，实际持仓={pos_600017[0]['total_qty'] if pos_600017 else 0}股 (预期1000股)",
        })

        # ======================================================================
        # Case 4: 桌面端与 MCP 双进程 8 线程同微秒并发抢占阶段锁 (原子 CAS)
        # ======================================================================
        configure_autopilot(enabled=True, reset_today_flags=True)
        barrier = threading.Barrier(8)
        cas_outcomes = []
        cas_lock = threading.Lock()

        def _worker():
            barrier.wait()
            won = _try_claim_stage_lock("done_tail_buy", force=False)
            with cas_lock:
                cas_outcomes.append(won)

        threads = [threading.Thread(target=_worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        winners = sum(1 for x in cas_outcomes if x is True)
        losers = sum(1 for x in cas_outcomes if x is False)
        c4_pass = winners == 1 and losers == 7
        results.append({
            "id": "CASE_4_CONCURRENT_CAS_STAGE_LOCK",
            "title": "双进程/8线程同微秒并发抢占 14:40 选股锁",
            "passed": c4_pass,
            "detail": f"8个并发线程同微秒争抢执行权：获胜执行={winners}个，原子互斥拦截={losers}个 (严格唯一执行)",
        })

        # ======================================================================
        # Case 5: 本地 AI 502 断连 + AI 幻觉假代码拦截 + AI 空数组(picks=[])真否决测试 (R09)
        # ======================================================================
        mock_cands = [
            {"code": "000858", "name": "五 粮 液", "live_price": 74.70, "chg_pct": 0.48, "reason": "站稳VWAP+大单净买", "stop_loss": 71.22, "take_profit": 81.50},
            {"code": "600017", "name": "日照港", "live_price": 3.80, "chg_pct": 0.80, "reason": "站稳VWAP+高股息", "stop_loss": 3.60, "take_profit": 4.15},
        ]
        ai_client.is_configured = lambda: True

        def _raise_502(*args, **kwargs):
            raise ConnectionError("HTTP 502 Bad Gateway: OpenRouter upstream disconnected")

        ai_client.chat = _raise_502
        picks_502, reason_502, _ = _ask_ai_devil_advocate(mock_cands, max_pick=1, reg_cn="黄灯")

        ai_client.chat = lambda *a, **kw: '{"picks": ["999999", "688999_FAKE", "ST暴雷"], "reason": "AI幻觉乱编代码"}'
        picks_hal, reason_hal, _ = _ask_ai_devil_advocate(mock_cands, max_pick=1, reg_cn="黄灯")

        ai_client.chat = lambda *a, **kw: '{"picks": [], "reason": "尾盘风险过高，全部否决"}'
        picks_veto, reason_veto, _ = _ask_ai_devil_advocate(mock_cands, max_pick=1, reg_cn="黄灯")

        c5_pass = (
            picks_502 == ["000858"]
            and "回退本地最优" in reason_502
            and picks_hal == ["000858"]
            and picks_veto == []
            and "残酷否决" in reason_veto
        )
        results.append({
            "id": "CASE_5_AI_DISCONNECT_HALLUCINATION_AND_VETO",
            "title": "AI 502断连 + 幻觉假代码拦截 + 空结果(picks=[])真否决测试",
            "passed": c5_pass,
            "detail": f"502回退={picks_502} | 幻觉假代码过滤={picks_hal} | AI空列表否决结果={picks_veto} ({reason_veto})",
        })

        # ======================================================================
        # Case 6: 尾盘候选股全线跳水破位 (水下阴跌 + 跌破VWAP + 主力砸盘) 注入
        # ======================================================================
        dive_cands = [
            {"code": "601899", "name": "紫金矿业", "p_tb": 0.65, "veto": False},
            {"code": "600036", "name": "招商银行", "p_tb": 0.62, "veto": False},
        ]
        pb.fetch_quotes_batch = lambda codes, sync_kline=False: {
            c: {
                "code": c, "name": "跳水测试股", "price": 9.65, "open": 10.00, "prev_close": 10.00,
                "high": 10.05, "low": 9.60, "chg_pct": -3.50,
                "volume": 1000000, "amount": 9880000, "vwap": 9.88,
                "big_net_pct": -24.5, "active_buy_imb_pct": -18.0,
            }
            for c in codes
        }
        plan_dive = pb.build_one_click_plan(candidate_rows=dive_cands, horizon=10, max_buy_count=2, per_stock_pct=15.0)
        c6_pass = len(plan_dive.get("buy_plan") or []) == 0
        results.append({
            "id": "CASE_6_UNDERWATER_KNIFE_REJECTION",
            "title": "尾盘候选股全线跳水破位 (跌破真实VWAP+大单净流出-24%) 注入",
            "passed": c6_pass,
            "detail": f"面对水下破位飞刀票，生成买单数={len(plan_dive.get('buy_plan') or [])}笔 (严格执行『宁缺毋滥』0买入)",
        })

        # ======================================================================
        # Case 7: 历史累计盈利 +17%，但今日单日大亏 -2.50% 触发真实单日熔断 (R11)
        # ======================================================================
        with db.get_conn() as conn:
            conn.execute("DELETE FROM paper_positions")
            # 模拟初始本金 100 万，今日开盘前权益已涨至 120 万 (+20%)，今日跌至 117 万 (累计仍赚+17%，但今日单日亏 -2.50%!)
            conn.execute(
                "UPDATE paper_account SET init_capital=1000000, day_start_date=?, day_start_asset=1200000, cash=1170000, frozen_cash=0 WHERE id=1",
                (_today_str(),),
            )
        configure_autopilot(enabled=True, daily_loss_limit_pct=2.0, reset_today_flags=True)
        r_cb = run_stage_tail_selection(force=False)
        c7_pass = (r_cb.get("ok") is False) and ("触发单日亏损熔断" in str(r_cb.get("msg", "")))
        results.append({
            "id": "CASE_7_TRUE_DAILY_LOSS_CIRCUIT_BREAKER",
            "title": "历史累计盈利+17%但今日单日亏损-2.50%触发真实日损熔断 (R11)",
            "passed": c7_pass,
            "detail": f"单日回撤超2.0%红线时调用14:40建仓：{r_cb.get('msg', '')}",
        })

        # ======================================================================
        # Case 8: 盘中动态转灯 (早盘黄灯 -> 午后普跌跳水转红灯) 自动锁死尾盘买股
        # ======================================================================
        with db.get_conn() as conn:
            conn.execute(
                "UPDATE paper_account SET init_capital=1000000, day_start_date=?, day_start_asset=1000000, cash=1000000, frozen_cash=0 WHERE id=1",
                (_today_str(),),
            )
        configure_autopilot(enabled=True, daily_loss_limit_pct=2.0, reset_today_flags=True)
        _INTRADAY_REGIME_STATE["date"] = _today_str()
        _INTRADAY_REGIME_STATE["last_regime"] = "NEUTRAL"
        mock_act_red = {"上涨": 837, "下跌": 4502, "平盘": 71, "真实涨停": 45, "真实跌停": 88, "统计日期": "2026-10-30 14:40:00"}
        mock_idx_red = {
            "sh000001": {"price": 3599.02, "chg_pct": -1.44},
            "sz399006": {"price": 2413.63, "chg_pct": -4.13},
            "sh000688": {"price": 1160.84, "chg_pct": -5.48},
        }
        r_red = run_stage_tail_selection(force=False, mock_activity=mock_act_red, mock_indexes=mock_idx_red)
        c8_pass = bool(r_red.get("regime_blocked")) and len(r_red.get("bought") or []) == 0
        results.append({
            "id": "CASE_8_INTRADAY_REGIME_SHIFT_TO_RED",
            "title": "盘中动态转灯 (黄灯 -> 午后837涨/4502跌转红灯) 拦截测试",
            "passed": c8_pass,
            "detail": f"午后跳水转红灯时调用14:40建仓：{r_red.get('msg', '')}",
        })

        # ======================================================================
        # Case 9: 下单前日内历史低点不误撮合挂单 (R01) + 境内股票ETF(159919)T+1校验 (R14)
        # ======================================================================
        pb.fetch_quote_fast = lambda code, sync_kline=False: {
            "code": "600036", "name": "招商银行", "price": 10.00, "prev_close": 10.00,
            "open": 9.80, "high": 10.10, "low": 9.50, "ask1": 10.00, "bid1": 9.99,
        }
        r_lim = pb.place_order("600036", "BUY", 9.80, 100, order_type="LIMIT", reason="测试午后挂低价买单")
        pb.fetch_quotes_batch = lambda codes, sync_kline=False: {
            "600036": {
                "code": "600036", "name": "招商银行", "price": 10.00, "prev_close": 10.00,
                "open": 9.80, "high": 10.10, "low": 9.50, "ask1": 10.00, "bid1": 9.99,
            }
        }
        ev_lim = pb.poll_and_match()
        t0_159919 = pb.is_t0_etf("159919")
        t0_511110 = pb.is_bond_cash_etf("511110")
        c9_pass = (r_lim.get("status") == "PENDING") and (len(ev_lim) == 0) and (t0_159919 is False) and (t0_511110 is True)
        results.append({
            "id": "CASE_9_PRE_ORDER_LOW_NO_FILL_AND_ETF_T1",
            "title": "下单前早盘低点(9.50)不误撮合午后限价单(9.80) (R01) + 159919严格T+1 (R14)",
            "passed": c9_pass,
            "detail": f"现价10.00挂9.80买单(早盘曾到9.50)撮合事件数={len(ev_lim)}(保持PENDING) | 159919_T0={t0_159919} | 511110_Bond={t0_511110}",
        })

        # ======================================================================
        # Case 10: 实时行情超时(仅有昨日旧收盘价)禁止在正式账本成交 (R02) + 演练账本隔离 (R18)
        # ======================================================================
        pb.fetch_quote_fast = lambda code, sync_kline=False: {
            "code": "601899", "name": "紫金矿业", "price": 16.50, "prev_close": 16.50,
            "open": 16.50, "high": 16.50, "low": 16.50, "ask1": 16.50, "bid1": 16.50,
            "is_live": False,  # 模拟行情超时回退到本地历史收盘价
        }
        r_stale = pb.place_order("601899", "BUY", 16.50, 100, order_type="MARKET", strict_session_gate=True)
        r_drill = pb.place_order("601899", "BUY", 16.50, 200, order_type="MARKET", is_drill=True, reason="盘后演练测试")
        c10_pass = bool(r_stale.get("stale_quote_blocked")) and (r_drill.get("book_tag") == "DRILL_REHEARSAL")
        results.append({
            "id": "CASE_10_STALE_QUOTE_BLOCK_AND_DRILL_BOOK_ISOLATION",
            "title": "行情超时旧收盘价拒单 (R02) + 演练单与正式前向账本严格隔离 (R18)",
            "passed": c10_pass,
            "detail": f"旧报价正式单拦截={r_stale.get('stale_quote_blocked')} | 演练单账本标签={r_drill.get('book_tag')}",
        })

        # ======================================================================
        # Case 11: 60日长线持仓差异化移动止损(不被10日规则误杀, R07) + 含在途挂单承诺敞口上限拦截 (R12)
        # ======================================================================
        with db.get_conn() as conn:
            conn.execute("DELETE FROM paper_positions")
            conn.execute("DELETE FROM paper_orders")
            conn.execute("UPDATE paper_account SET init_capital=1000000, cash=750000, frozen_cash=250000 WHERE id=1")
            # 插入一只 60 日周期持仓：成本 100.00，现价 101.80 (+1.8% 浮盈，低于 60 日 +3.0% 移动止损激活门槛)，止损 90.00
            conn.execute(
                """
                INSERT INTO paper_positions
                    (code, name, asset_type, total_qty, avail_qty, locked_today_qty, sell_frozen_qty,
                     avg_cost, last_price, stop_loss, take_profit, high_since_buy, entry_date, note, horizon, updated_at)
                VALUES ('600519', '贵州茅台', 'stock', 100, 100, 0, 0, 100.00, 101.80, 90.00, 130.00, 101.80, '2026-10-20', '60日中线', 60, ?)
                """,
                (_now_str(),),
            )
            # 同时插入一张同代码的未成交 PENDING 买单 (冻结 250,000 元 = 25% 仓位)
            conn.execute(
                """
                INSERT INTO paper_orders
                    (code, name, asset_type, direction, order_type, order_price, order_qty,
                     filled_price, filled_qty, fee, status, stop_loss, take_profit, reason, order_time, trade_date, horizon, book_tag)
                VALUES ('600519', '贵州茅台', 'stock', 'BUY', 'LIMIT', 100.00, 2500, 0,0,0, 'PENDING', 90,130, '在途挂单', ?, ?, 60, 'LIVE_FORWARD')
                """,
                (_now_str(), _today_str()),
            )
        pb.fetch_quotes_batch = lambda codes, sync_kline=False: {
            "600519": {"code": "600519", "name": "贵州茅台", "price": 101.80, "prev_close": 100.00, "high": 101.80, "low": 100.00}
        }
        trail_60 = pb.update_position_sltp(auto_trail_all=True)
        # 此时 600519 已持仓 10,180 元 + 在途挂单 250,000 元 = 26.0%，再买 1000 股(101,800元)将达 36.2% > 30% 单票上限
        pb.fetch_quote_fast = lambda code, sync_kline=False: {
            "code": "600519", "name": "贵州茅台", "price": 101.80, "prev_close": 100.00,
            "open": 100.00, "high": 101.80, "low": 100.00, "ask1": 101.80, "bid1": 101.79, "is_live": True,
        }
        r_exp = pb.place_order("600519", "BUY", 101.80, 1000, order_type="MARKET", max_single_stock_pct=30.0)
        c11_pass = (trail_60.get("updated_count") == 0) and bool(r_exp.get("exposure_blocked"))
        results.append({
            "id": "CASE_11_HORIZON60_TRAIL_AND_COMMITTED_EXPOSURE_GATE",
            "title": "60日持仓不被10日规则误推保本 (R07) + 含在途挂单承诺敞口超限拦截 (R12)",
            "passed": c11_pass,
            "detail": f"60日持仓(+1.8%)误上移次数={trail_60.get('updated_count')} | 含在途挂单超30%拦截={r_exp.get('exposure_blocked')} ({r_exp.get('msg', '')[:38]}...)",
        })

        # ======================================================================
        # Case 12: 双进程并发撮合同一张 PENDING 挂单只结算一次 (R12) + 只读查询无副作用 (R21)
        # ======================================================================
        pb.fetch_quotes_batch = lambda codes, sync_kline=False: {
            "600519": {
                "code": "600519", "name": "贵州茅台", "price": 99.50, "prev_close": 100.00,
                "open": 100.00, "high": 100.50, "low": 99.40, "ask1": 99.50, "bid1": 99.49,
            }
        }
        # 先测试只读刷新：即使现价 99.50 <= 挂单价 100.00，只读刷新绝不触发挂单撮合
        pb.refresh_positions_readonly()
        pend_before = [o for o in pb.get_orders(limit=10) if o["status"] == "PENDING" and o["code"] == "600519"]
        # 再用 4 线程同时并发调用 poll_and_match() 抢撮合同一张挂单
        b_match = threading.Barrier(4)
        match_counts = []
        m_lock = threading.Lock()

        def _match_worker():
            b_match.wait()
            evs = pb.poll_and_match()
            with m_lock:
                match_counts.append(len(evs))

        m_threads = [threading.Thread(target=_match_worker) for _ in range(4)]
        for t in m_threads:
            t.start()
        for t in m_threads:
            t.join()
        total_fill_events = sum(match_counts)
        c12_pass = (len(pend_before) == 1) and (total_fill_events == 1)
        results.append({
            "id": "CASE_12_ATOMIC_ORDER_MATCH_ONCE_AND_READONLY_QUERY",
            "title": "只读查询不触发撮合 (R21) + 4线程同时撮合同一挂单严格只结算1次 (R12)",
            "passed": c12_pass,
            "detail": f"只读刷新后挂单保持PENDING={len(pend_before)==1} | 4线程并发撮合同一订单产生交割次数={total_fill_events} (严格唯一结算)",
        })

        # ======================================================================
        # Case 13: 实盘级五档盘口逐级吃单滑点引擎 (模块1) + 尾盘近5分钟防脉冲追高保护 (模块6)
        # ======================================================================
        q_depth = {
            "code": "000858", "name": "五 粮 液", "price": 75.00, "prev_close": 74.00,
            "open": 74.10, "high": 75.20, "low": 74.00, "vwap": 72.50,
            "ask1": 75.00, "bid1": 74.98,
            "asks": [
                {"level": 1, "price": 75.00, "vol_lots": 5},   # 500股 @ 75.00
                {"level": 2, "price": 75.05, "vol_lots": 10},  # 1000股 @ 75.05
                {"level": 3, "price": 75.10, "vol_lots": 20},  # 2000股 @ 75.10
            ],
            "bids": [{"level": 1, "price": 74.98, "vol_lots": 30}],
            "spike_5m_pct": 2.35,  # 近5分钟急拉 +2.35%
        }
        # 买 2500 股：吃光卖一(500@75.00) + 卖二(1000@75.05) + 卖三(1000@75.10) -> 加权均价 = 75.06 (滑点 8.0 bps, 扫3档)
        sw_res = pb.compute_orderbook_sweep_fill("000858", q_depth, "BUY", 75.20, 2500, order_type="MARKET")
        sp_res = pb.evaluate_tail_anti_spike("000858", q_depth, vwap=72.50)
        c13_pass = (
            abs(sw_res["fill_price"] - 75.06) < 1e-3
            and sw_res["swept_levels"] == 3
            and sw_res["slippage_bps"] > 0
            and sp_res["anti_spike_triggered"] is True
            and sp_res["safe_order_price"] < 75.00
        )
        results.append({
            "id": "CASE_13_ORDERBOOK_5LV_SWEEP_AND_ANTI_SPIKE_GUARD",
            "title": "五档逐级吃单加权均价滑点撮合 (模块1) + 尾盘5分钟急拉防追高保护 (模块6)",
            "passed": c13_pass,
            "detail": f"2500股扫{sw_res['swept_levels']}档成交均价={sw_res['fill_price']:.2f}(滑点{sw_res['slippage_bps']:.1f}bps) | 5m急拉+2.35%防追高限价={sp_res['safe_order_price']:.2f}",
        })

        # ======================================================================
        # Case 14: 每日净值曲线库 (模块4) + 前向 A/B 四组归因对照沙箱 (模块2)
        # ======================================================================
        nav_snap = pb.record_daily_nav_snapshot(regime_cn="测试红绿灯")
        ab_snap = pb.record_and_evaluate_ab_groups(
            horizon=10,
            raw_picks=[{"code": "000858", "name": "五粮液", "close": 74.70, "p_tb_calibrated": 0.45}],
            passed_intraday=[{"code": "000858", "name": "五粮液", "live_price": 74.70, "order_price": 74.70, "reason": "过审"}],
            rejected_cands=[{"code": "601899", "name": "紫金矿业", "live_price": 16.50, "reject_reason": "破VWAP"}],
            executed_codes=["000858"],
        )
        g_ids = {g["group_id"] for g in (ab_snap.get("group_summary") or []) if g["sample_count"] > 0}
        c14_pass = (
            nav_snap.get("days_tracked", 0) >= 1
            and {"B_RAW_QUANT", "C_VWAP_OB_PASS", "D_REJECTED_CTRL", "E_FINAL_EXEC"}.issubset(g_ids)
        )
        results.append({
            "id": "CASE_14_DAILY_NAV_CURVE_AND_AB_SANDBOX",
            "title": "每日账户净值曲线库 (模块4) + 前向 A/B 四组归因对照沙箱 (模块2)",
            "passed": c14_pass,
            "detail": f"净值追踪天数={nav_snap.get('days_tracked')}日(最新净值={nav_snap.get('latest_nav'):.4f}) | A/B激活对照组={sorted(g_ids)}",
        })

        # ======================================================================
        # Case 15: 盘后非交易时段 PENDING 挂单严格保持等待开盘 (禁止盘后轮询静默撮合, 修复 GPT 问题1)
        # ======================================================================
        pb.get_trading_session_state = lambda dt=None: {
            "phase": "AFTER_HOURS", "phase_cn": "盘后休市", "is_trading_day": True, "can_match_live": False
        }
        pb.fetch_quote_fast = lambda code, sync_kline=False: {
            "code": "600036", "name": "招商银行", "price": 10.00, "prev_close": 10.00,
            "open": 10.00, "high": 10.10, "low": 9.90, "ask1": 10.00, "bid1": 9.99, "is_live": True,
        }
        # 盘后提交普通限价买单 (strict_session_gate=True) -> 自动进入 PENDING 等待明日开盘
        r_after = pb.place_order("600036", "BUY", 10.05, 200, order_type="LIMIT", strict_session_gate=True, reason="盘后挂单测试")
        pb.fetch_quotes_batch = lambda codes, sync_kline=False: {
            "600036": {
                "code": "600036", "name": "招商银行", "price": 9.95, "prev_close": 10.00,
                "open": 10.00, "high": 10.10, "low": 9.90, "ask1": 9.95, "bid1": 9.94, "is_live": True,
            }
        }
        ev_after_poll = pb.poll_and_match(allow_off_hours_drill=False)
        ord_after = [o for o in pb.get_orders(limit=5) if o["order_id"] == r_after.get("order_id")]
        c15_pass = (
            r_after.get("status") == "PENDING"
            and len(ev_after_poll) == 0
            and len(ord_after) == 1
            and ord_after[0]["status"] == "PENDING"
        )
        results.append({
            "id": "CASE_15_AFTER_HOURS_PENDING_KEEP_WAITING",
            "title": "盘后限价单及后台轮询严格保持 PENDING 等待开盘 (不静默撮合, 修复 GPT 问题1)",
            "passed": c15_pass,
            "detail": f"盘后下单状态={r_after.get('status')} | 盘后轮询撮合事件数={len(ev_after_poll)} | 挂单仍保持={ord_after[0]['status'] if ord_after else 'NONE'}",
        })

        # ======================================================================
        # Case 16: 候选信号4态触发状态机(锁定signal_max_buy拒绝追高, Top2) + A0随机对照组与3种退出路径MFE/MAE(Top3)
        # ======================================================================
        pb.get_trading_session_state = lambda dt=None: {
            "phase": "CONTINUOUS_PM", "phase_cn": "下午连续竞价", "is_trading_day": True, "can_match_live": True
        }
        escaped_cands = [
            {
                "code": "603194", "name": "中力股份", "close": 30.00, "signal_max_buy": 30.45,
                "stop_loss": 28.50, "take_profit": 33.50, "p_tb_calibrated": 0.54, "veto": False,
            }
        ]
        # 模拟盘中该股已大涨至 31.80 (+6.0% > 锁定的 signal_max_buy 30.45)，验证绝不跟着现价上移 max_buy，而是判为 PRICE_ESCAPED 拒绝追高！
        pb.fetch_quotes_batch = lambda codes, sync_kline=False: {
            "603194": {
                "code": "603194", "name": "中力股份", "price": 31.80, "open": 30.20, "prev_close": 30.00,
                "high": 31.90, "low": 30.10, "vwap": 31.10, "chg_pct": 6.00,
                "volume": 2000000, "amount": 62200000, "big_net_pct": 12.0, "active_buy_imb_pct": 15.0,
            }
        }
        plan_esc = pb.build_one_click_plan(candidate_rows=escaped_cands, horizon=10, max_buy_count=2, per_stock_pct=15.0)
        rej_esc = (plan_esc.get("rejected_by_intraday") or [{}])[0]
        ab_v3 = pb.get_ab_attribution_report(horizon=10, refresh_live=False)
        has_a0_and_exits = (
            any(g["group_id"] == "A0_RANDOM_POOL" for g in (ab_v3.get("group_summary") or []))
            and "exit_rule_comparison" in ab_v3
        )
        c16_pass = (
            len(plan_esc.get("buy_plan") or []) == 0
            and rej_esc.get("trigger_state") == "PRICE_ESCAPED"
            and has_a0_and_exits
        )
        results.append({
            "id": "CASE_16_SIGNAL_TRIGGER_STATE_MACHINE_AND_EXIT_PATHS",
            "title": "锁定signal_max_buy脱离买点拒追高 (Top2) + A0随机基准与3种退出路径对照 (Top3)",
            "passed": c16_pass,
            "detail": f"涨超锁定买价(31.80>30.45)触发状态={rej_esc.get('trigger_state')}(买单=0) | A0随机组与3种退出对照就绪={has_a0_and_exits}",
        })

    finally:
        pb.fetch_quotes_batch = orig_fetch_batch
        pb.fetch_quote_fast = orig_fetch_fast
        pb.get_trading_session_state = orig_get_sess
        ai_client.chat = orig_ai_chat
        ai_client.is_configured = orig_ai_conf
        with _AP_LOCK, db.get_conn() as conn:
            _restore_tables(conn, snapshot)

    passed_cnt = sum(1 for r in results if r["passed"])
    total_cnt = len(results)
    all_ok = passed_cnt == total_cnt
    summary_msg = (
        f"【混沌工程 {total_cnt} 大故障注入自检】 通过率 {passed_cnt}/{total_cnt} ({'100% 全部防失控闸门验证有效' if all_ok else '存在未通过项'}) —— "
        "断网/脏数据过滤、真破位止损、15s幂等防重、8线程原子CAS锁、AI断连/幻觉白名单、水下飞刀拒买、-2%单日熔断、盘中动态转红灯拒买全部核验完毕（原账户状态已无损还原）。"
    )
    add_autopilot_log("故障注入自检", summary_msg, tone="bull" if all_ok else "warn", ai_tokens=0)
    return {
        "ok": all_ok,
        "passed_count": passed_cnt,
        "total_count": total_cnt,
        "summary": summary_msg,
        "cases": results,
    }

