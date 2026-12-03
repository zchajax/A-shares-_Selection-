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
from app.ai import intel_radar
from app.data import database as db
from app.strategy import cockpit as ck
from app.ai import fund_screener as fs
from app.trade import paper_broker as pb

_AP_LOCK = threading.RLock()
_INTRADAY_REGIME_STATE = {"date": "", "last_regime": "", "last_check_ts": 0.0}
_INTRADAY_CLINIC_STATE = {"last_scan_ts": 0.0}


def _now_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _today_str() -> str:
    return datetime.date.today().strftime("%Y-%m-%d")


def _ensure_ap_initialized(conn) -> dict:
    db.init_db()
    cur = conn.cursor()
    existing_ap_cols = {r[1] for r in cur.execute("PRAGMA table_info(autopilot_state)").fetchall()}
    for _cn, _cd in (
        ("last_tranche_date", "last_tranche_date TEXT DEFAULT ''"),
        ("open_mature_slot", "open_mature_slot INTEGER DEFAULT 0"),
        ("done_midday_radar", "done_midday_radar INTEGER DEFAULT 0"),
        ("done_tail_followup", "done_tail_followup INTEGER DEFAULT 0"),
        ("tranche_interval_days", "tranche_interval_days INTEGER DEFAULT 0"),
        ("rollover_days", "rollover_days INTEGER DEFAULT 0"),
        ("strategy_mode", "strategy_mode TEXT DEFAULT 'V5_CORE'"),
        ("done_postclose_sync", "done_postclose_sync INTEGER DEFAULT 0"),
    ):
        if _cn not in existing_ap_cols:
            try:
                cur.execute(f"ALTER TABLE autopilot_state ADD COLUMN {_cd}")
            except Exception:
                pass
    row = cur.execute(
        """
        SELECT enabled, horizon, max_total_pos_pct, per_stock_pct, max_daily_buys,
               daily_loss_limit_pct, auto_bond_sweep, bond_etf_code, stock_query,
               last_run_date, done_premarket, done_tail_buy, done_cash_sweep,
               done_close_review, daily_buys_count, ai_tokens_today, current_stage, updated_at,
               last_tranche_date, open_mature_slot,
               COALESCE(done_midday_radar, 0), COALESCE(done_tail_followup, 0),
               COALESCE(tranche_interval_days, 0), COALESCE(rollover_days, 0),
               COALESCE(strategy_mode, 'V5_CORE'), COALESCE(done_postclose_sync, 0)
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
                 done_close_review, daily_buys_count, ai_tokens_today, current_stage,
                 last_tranche_date, open_mature_slot, done_midday_radar, done_tail_followup, updated_at)
            VALUES (1, 0, 60, 90.0, 2.2, 14, 2.5, 1, '511360', '', ?, 0, 0, 0, 0, 0, 0, '待命 (IDLE)', '', 0, 0, 0, ?)
            """,
            (today, now),
        )
        return _ensure_ap_initialized(conn)

    # 兼容存量账户迁移：若 last_tranche_date 为空但当前已有 60 日股票持仓，自动回填最近一批真实建仓日
    last_tr_d = str(row[18] or "")
    open_mat_slot = int(row[19] or 0)
    if not last_tr_d:
        try:
            r_ed = cur.execute(
                "SELECT MAX(substr(entry_date, 1, 10)) FROM paper_positions "
                "WHERE COALESCE(horizon, 10) >= 60 AND code NOT IN ('511360','511110','511520','511880','511990','511260','511010','511220','159972','511090')"
            ).fetchone()
            if r_ed and r_ed[0]:
                last_tr_d = str(r_ed[0])[:10]
                cur.execute(
                    "UPDATE autopilot_state SET last_tranche_date=? WHERE id=1",
                    (last_tr_d,),
                )
        except Exception:
            pass

    # 跨日自动重置当日阶段完成标记与今日计数器
    last_d = str(row[9] or "")
    if last_d != today:
        cur.execute(
            """
            UPDATE autopilot_state
            SET last_run_date=?, done_premarket=0, done_midday_radar=0, done_tail_buy=0,
                done_tail_followup=0, done_cash_sweep=0, done_close_review=0, done_postclose_sync=0,
                daily_buys_count=0, ai_tokens_today=0,
                current_stage=CASE WHEN enabled=1 THEN '等待09:30早盘巡检' ELSE '待命 (IDLE)' END,
                updated_at=?
            WHERE id=1
            """,
            (today, now),
        )
        return _ensure_ap_initialized(conn)

    return {
        "enabled": bool(row[0]),
        "horizon": int(row[1] or 60),
        "max_total_pos_pct": float(row[2] or 95.0),
        "per_stock_pct": float(row[3] or 3.15),
        "max_daily_buys": int(row[4] or 14),
        "daily_loss_limit_pct": float(row[5] or 2.5),
        "auto_bond_sweep": bool(row[6]),
        "bond_etf_code": str(row[7] or "511360"),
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
        "last_tranche_date": last_tr_d,
        "open_mature_slot": open_mat_slot,
        "done_midday_radar": bool(row[20]),
        "done_tail_followup": bool(row[21]),
        "tranche_interval_days": int(row[22] or 0),
        "rollover_days": int(row[23] or 0),
        "strategy_mode": str(row[24] or "V5_CORE"),
        "done_postclose_sync": bool(row[25]),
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
    tranche_interval_days: Optional[int] = None,
    rollover_days: Optional[int] = None,
    strategy_mode: Optional[str] = None,
) -> dict:
    """开启、暂停或修改全天 AI 自动值守参数（默认 strategy_mode='V5_CORE' 机构级行业中性高息现金流月度阶梯换仓 + Tushare Pro 数据源）。"""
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
        tr_int = st["tranche_interval_days"] if tranche_interval_days is None else max(0, int(tranche_interval_days))
        ro_d = st["rollover_days"] if rollover_days is None else max(0, int(rollover_days))
        s_mode = st.get("strategy_mode", "V5_CORE") if strategy_mode is None else str(strategy_mode).strip().upper()
        if s_mode not in ("V5_CORE", "LEGACY_V4"):
            s_mode = "V5_CORE"

        stage_lbl = st["current_stage"]
        if enabled is True and not st["enabled"]:
            stage_lbl = f"值守运行中 ({s_mode})"
        elif enabled is False:
            stage_lbl = "已暂停 (PAUSED)"

        conn.execute(
            """
            UPDATE autopilot_state
            SET enabled=?, horizon=?, max_total_pos_pct=?, per_stock_pct=?, max_daily_buys=?,
                daily_loss_limit_pct=?, auto_bond_sweep=?, bond_etf_code=?, stock_query=?,
                tranche_interval_days=?, rollover_days=?, strategy_mode=?,
                current_stage=?, updated_at=?
            WHERE id=1
            """,
            (
                1 if en else 0, hz, m_pos, p_stk, m_buys,
                d_loss, 1 if b_swp else 0, b_code, s_q,
                tr_int, ro_d, s_mode, stage_lbl, now,
            ),
        )
        if reset_today_flags:
            conn.execute(
                "UPDATE autopilot_state SET done_premarket=0, done_midday_radar=0, done_tail_buy=0, "
                "done_tail_followup=0, done_cash_sweep=0, done_close_review=0, done_postclose_sync=0, daily_buys_count=0 WHERE id=1"
            )

    if enabled is True:
        add_autopilot_log(
            "系统启动",
            f"[√] 已开启全天自动值守：引擎={s_mode} | 股票总仓上限={m_pos:.0f}% | 单票={p_stk:.2f}% | 闲置资金泊入={b_code if b_swp else '关闭'}",
            tone="bull",
        )
    elif enabled is False:
        add_autopilot_log("系统暂停", "已暂停全天自动值守", tone="warn")
    return get_autopilot_status()


_STAGE_LOCK_COLS = (
    "done_premarket",
    "done_midday_radar",
    "done_tail_buy",
    "done_tail_followup",
    "done_cash_sweep",
    "done_close_review",
    "done_postclose_sync",
)


def _try_claim_stage_lock(col_flag: str, force: bool = False) -> bool:
    """
    跨进程数据库行级原子 CAS 抢占锁 (Check-And-Set)：
    防止『桌面软件 UI 守护线程』与『Cursor MCP 进程』在同一秒同时执行同一个 Autopilot 阶段导致双倍重复买单！
    状态值约定：0=未执行, 2=执行中(IN_PROGRESS), 1=已完成(DONE)。
    """
    if col_flag not in _STAGE_LOCK_COLS:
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
        if col_flag in _STAGE_LOCK_COLS:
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

    # 无人值守长跑保障：每日早盘走 Tushare Pro 5000积分官方接口补齐前一交易日增量日线/估值/指数/ETF、结算当日除权分红送转与排雷日历
    if not force:
        try:
            from app.data import fetcher, tushare_source as _ts
            if _ts.is_tushare_configured():
                _ts.sync_daily_incremental_ts(refresh_meta=(datetime.date.today().weekday() == 0))
                # 09:20 早盘前先结算当日除权现金红利与送转股，杜绝开盘除权导致盘中净值假跳水或误触日损熔断！
                _ts.settle_paper_corporate_actions_standalone(asof_date=_today_str())
            else:
                fetcher.update_index_kline("sh000001", start_date="20210101")
            fetcher.update_risk_calendar()
        except Exception:
            pass

    # 【V5.0 机构核心模式】：严禁对 V5_CORE 持仓套用老 V4.2 ATR 追踪止损或老 cockpit 选股！
    # 早盘仅检查 V5.0 硬触发清退条件（新戴帽 ST/*ST、PE<=0、扣非/经营现金流转负、<2元退市红线），其余 30 只静默持有。
    if str(st_ap.get("strategy_mode") or "V5_CORE").upper() == "V5_CORE":
        from app.strategy import v5_core

        pos_all = pb.get_positions()
        held_stocks = [
            str(p["code"]).zfill(6)
            for p in pos_all
            if int(p.get("total_qty") or 0) > 0 and (not pb.is_etf_code(p["code"]))
        ]
        pos_by_code = {str(p["code"]).zfill(6): p for p in pos_all}
        v5_plan = v5_core.compute_v5_rebalance_plan(held_stocks, config=v5_core.DEFAULT_V5_MONTHLY)
        hard_exits = list(v5_plan.get("sell_hard") or [])

        sold_logs = []
        for hx in hard_exits:
            c_hx = str(hx["code"]).zfill(6)
            p_hx = pos_by_code.get(c_hx)
            if not p_hx or int(p_hx.get("avail_qty") or 0) <= 0:
                continue
            r_s = pb.place_order(
                code=c_hx,
                direction="SELL",
                order_price=0.0,
                order_qty=int(p_hx["avail_qty"]),
                order_type="MARKET",
                reason=f"V5硬排雷清退:{str(hx.get('reason') or '')[:14]}",
                name=p_hx.get("name") or c_hx,
                horizon=60,
            )
            if r_s.get("ok"):
                sold_logs.append(f"{c_hx} {p_hx.get('name', '')}({hx.get('reason', '')})")

        # 隔夜巨潮公告雷达（遵循 P1-4 安全铁律：仅作风险预警记录，不经 LLM 直接盲砍）
        notice_note = ""
        notice_tokens = 0
        if not force:
            try:
                rem_pos = [p for p in pos_all if (not pb.is_etf_code(p["code"])) and int(p.get("total_qty") or 0) > 0]
                tri = intel_radar.triage_holding_notices_with_ai(rem_pos, lookback_days=2)
                notice_tokens = int(tri.get("ai_tokens") or 0)
                if tri.get("sell_codes"):
                    notice_note = f" | [公告预警·需人工复核]:{','.join(tri['sell_codes'])} ({str(tri.get('summary') or '')[:30]})"
                elif tri.get("risk_hits"):
                    notice_note = f" | 隔夜公告核验安全({len(tri['risk_hits'])}条)"
            except Exception:
                pass

        msg = (
            f"【09:30 V5.0 早盘巡检】 数据源=Tushare Pro (asof={v5_plan.get('asof')}) | "
            f"在持 V5 核心股 {len(held_stocks)} 只 (无ATR机械止损干扰) | "
            f"硬排雷清退 {len(sold_logs)} 只"
            + (f" ({', '.join(sold_logs)})" if sold_logs else " (全员健康)")
            + notice_note
        )
        _set_stage_flag("V5.0 盘中0-Token守护中 (09:30~14:40)", col_flag="done_premarket")
        add_autopilot_log("09:30 V5早盘巡检", msg, tone="warn" if sold_logs else "bull", ai_tokens=notice_tokens)
        return {"ok": True, "msg": msg, "strategy_mode": "V5_CORE", "sold": sold_logs, "v5_asof": v5_plan.get("asof")}

    hz = st_ap["horizon"]
    t_reg = ck.evaluate_live_intraday_regime(horizon=hz, ttl_sec=0.0)
    reg_code = t_reg.get("regime") or "NEUTRAL"
    reg_cn = t_reg.get("regime_cn") or "黄灯·观察期"
    model_cap_pct = float(t_reg.get("pos_cap", 0.4) or 0.4) * 100.0
    _INTRADAY_REGIME_STATE["date"] = _today_str()
    _INTRADAY_REGIME_STATE["last_regime"] = reg_code
    _INTRADAY_REGIME_STATE["last_check_ts"] = time.time()

    # 结合大盘实时红绿灯动态设定今日股票仓位上限
    user_cap = st_ap["max_total_pos_pct"]
    if int(hz) >= 60:
        eff_cap = user_cap if reg_code == "BULL" else min(user_cap, 70.0)
    else:
        if reg_code == "BEAR":
            eff_cap = min(user_cap, 15.0)
        elif reg_code == "BULL":
            eff_cap = max(user_cap, 60.0)
        else:
            eff_cap = min(user_cap, max(20.0, model_cap_pct))

    # 1) 全持仓自动移动保本止损
    trail_res = pb.update_position_sltp(auto_trail_all=True)
    n_trailed = trail_res.get("updated_count", 0)

    # 2) 检查是否有触发止损/亏损/排雷/60日满期需早盘卖出或强势展期的持仓
    plan = pb.build_one_click_plan(
        candidate_rows=[],
        horizon=hz,
        max_buy_count=0,
        per_stock_pct=st_ap["per_stock_pct"],
    )
    rolled_logs = pb.apply_mature_rollovers(plan.get("rollover_plan") or [])
    sell_items = [s for s in (plan.get("sell_plan") or []) if s.get("executable")]
    sold_logs = []
    sold_codes_set = set()
    mature_sold_count = 0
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
            sold_codes_set.add(s_it["code"])
            sold_logs.append(f"{s_it['code']} {s_it['name']}")
            reason_s = str(s_it.get("reason") or "")
            if "满期轮动调出" in reason_s or "60日满期" in reason_s:
                mature_sold_count += 1

    # 3) 【V4.3 模块3：0-Token 早盘持仓隔夜公告排雷雷达】
    # 本地规则秒扫隔夜/早盘巨潮真实公告，无高危公告消耗 0 Token；仅发现新增高危公告时唤醒 AI 研判并保护清仓
    notice_tokens = 0
    notice_note = ""
    if not force:
        try:
            rem_pos = [
                p for p in pb.get_positions()
                if (not pb.is_etf_code(p["code"])) and p["code"] not in sold_codes_set
            ]
            tri = intel_radar.triage_holding_notices_with_ai(rem_pos, lookback_days=2)
            notice_tokens = int(tri.get("ai_tokens") or 0)
            ai_sell_codes = set(tri.get("sell_codes") or [])
            if ai_sell_codes:
                for p in rem_pos:
                    if p["code"] in ai_sell_codes and int(p.get("avail_qty") or 0) > 0:
                        r_ns = pb.place_order(
                            code=p["code"],
                            direction="SELL",
                            order_price=0.0,
                            order_qty=int(p["avail_qty"]),
                            order_type="MARKET",
                            reason=f"早盘公告排雷:{str(tri.get('summary') or '')[:14]}",
                            name=p.get("name") or p["code"],
                        )
                        if r_ns.get("ok"):
                            sold_codes_set.add(p["code"])
                            sold_logs.append(f"{p['code']} {p.get('name','')}[公告排雷]")
                notice_note = f" | 隔夜公告AI排雷:{tri.get('summary', '')}"
            elif tri.get("risk_hits"):
                notice_note = f" | 隔夜公告核验安全({len(tri['risk_hits'])}条)"
        except Exception:
            pass

    # 【修复 L1b 满期轮动槽位状态机】：
    # - 若早盘有 >=1 只 60 日满期持仓调出释放了槽位，置 open_mature_slot=1，确保当日(或红灯恢复后首日)14:35立即补齐该槽位，绝不被展期股锁死 18 天！
    # - 若满期批次全部位列前25强势展期(mature_sold_count==0 且 rolled_logs 非空)，直接将该槽位建仓锚点更新为今日。
    if mature_sold_count > 0:
        with _AP_LOCK, db.get_conn() as conn_ms:
            conn_ms.execute("UPDATE autopilot_state SET open_mature_slot=1, updated_at=? WHERE id=1", (_now_str(),))
    elif rolled_logs:
        # 若该批次中途曾有个股触发止损清仓留出 >=3.0% 缺口，满期日允许 14:35 补齐缺口；若满仓展期则直接刷新建槽锚点
        acc_chk = pb.get_account_summary()
        tot_chk = max(1.0, float(acc_chk["total_asset"]))
        alpha_chk_pct = sum(
            float(p["market_value"]) for p in pb.get_positions()
            if (not pb.is_bond_cash_etf(p["code"])) and (not pb.is_bridge_equity_etf(p))
        ) / tot_chk * 100.0
        with _AP_LOCK, db.get_conn() as conn_ms:
            if alpha_chk_pct < float(st_ap["max_total_pos_pct"]) - 3.0:
                conn_ms.execute("UPDATE autopilot_state SET open_mature_slot=1, updated_at=? WHERE id=1", (_now_str(),))
            else:
                conn_ms.execute("UPDATE autopilot_state SET last_tranche_date=?, updated_at=? WHERE id=1", (_today_str(), _now_str()))

    msg = (
        f"【09:28 早盘定调】 大盘状态: {reg_cn} | 今日股票有效仓位上限设为 {eff_cap:.0f}% | "
        f"自动上移多阶梯棘轮锁利 {n_trailed} 只"
        + (f" | 60日强势展期 {len(rolled_logs)} 只({', '.join(rolled_logs[:4])})" if rolled_logs else "")
        + f" | 早盘清退弱势/满期持仓 {len(sold_logs)} 只"
        + (f" ({', '.join(sold_logs)})" if sold_logs else "")
        + notice_note
    )
    _set_stage_flag("盘中高频守护中 (09:30~14:35)", col_flag="done_premarket")
    add_autopilot_log("09:28 早盘定调", msg, tone="bull" if reg_code == "BULL" else "info", ai_tokens=notice_tokens)
    return {"ok": True, "msg": msg, "effective_cap_pct": eff_cap, "sold": sold_logs, "rolled": rolled_logs}


def run_stage_midday_radar(force: bool = False) -> dict:
    """
    Stage 2b (12:55 午间持仓突发公告排雷巡检，平时 0 Token)：
    扫描午休时段(11:30~12:55)上市公司突发利空公告；无高危公告静默通过(0 Token)，发现真黑天鹅则在 13:00 开盘保护撤离。
    """
    if not _try_claim_stage_lock("done_midday_radar", force=force):
        return {"skipped": True, "msg": "今日午间公告巡检已完成"}
    st_ap_mid = get_autopilot_status(log_limit=1)
    is_v5_mid = str(st_ap_mid.get("strategy_mode") or "V5_CORE").upper() == "V5_CORE"
    sold_logs = []
    used_tokens = 0
    summary_txt = "午间持仓无新增风险公告"
    if not force:
        try:
            pos_list = [p for p in pb.get_positions() if not pb.is_etf_code(p["code"])]
            tri = intel_radar.triage_holding_notices_with_ai(pos_list, lookback_days=1)
            used_tokens = int(tri.get("ai_tokens") or 0)
            summary_txt = str(tri.get("summary") or summary_txt)
            sell_set = set(tri.get("sell_codes") or [])
            if is_v5_mid and sell_set:
                summary_txt = f"[V5公告预警·需人工复核:{','.join(sorted(sell_set))}] {summary_txt}"
            elif not is_v5_mid:
                for p in pos_list:
                    if p["code"] in sell_set and int(p.get("avail_qty") or 0) > 0:
                        q = pb.fetch_quote_fast(p["code"])
                        lp = max(0.01, float(q.get("bid1") or q.get("price") or p.get("last_price") or p.get("avg_cost") or 1.0))
                        lim_sell = round(lp * 0.985, 2)
                        r_s = pb.place_order(
                            code=p["code"],
                            direction="SELL",
                            order_price=lim_sell,
                            order_qty=int(p["avail_qty"]),
                            order_type="LIMIT",
                            reason=f"午间公告排雷:{summary_txt[:14]}",
                            name=p.get("name") or p["code"],
                        )
                        if r_s.get("ok"):
                            sold_logs.append(f"{p['code']} {p.get('name','')}")
        except Exception:
            pass
    _set_stage_flag("盘中高频守护中 (13:00~14:35)", col_flag="done_midday_radar")
    if sold_logs or used_tokens > 0:
        msg = f"【12:55 午间公告排雷】 {summary_txt}" + (f" | 已挂出保护卖单: {', '.join(sold_logs)}" if sold_logs else "")
        add_autopilot_log("12:55 午间排雷", msg, tone="warn" if sold_logs else "info", ai_tokens=used_tokens)
        return {"ok": True, "msg": msg, "sold": sold_logs, "ai_tokens": used_tokens}
    return {"ok": True, "msg": "", "sold": [], "ai_tokens": 0}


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

    # 【V4.3 模块3：盘中持仓独立暴跌急诊室 (60秒节流 + 每股每日最多触发1次)】
    # 当持仓个股出现逆板块独立放量闪崩 (跌幅<=-3.5% 且跑输同行业均值>=2.8% 且大单净卖<=-10%) 且尚未打穿硬止损时，
    # 自动调取该股今日公告与财联社电报交由 AI 急诊：若确系突发基本面暴雷则不等硬止损立即保护斩仓！
    clinic_msg = ""
    if mock_activity is None and pb.get_trading_session_state().get("can_match_live"):
        now_ts = time.time()
        if (now_ts - float(_INTRADAY_CLINIC_STATE.get("last_scan_ts") or 0.0)) >= 60.0:
            _INTRADAY_CLINIC_STATE["last_scan_ts"] = now_ts
            try:
                pos_live = [
                    p for p in pb.get_positions()
                    if (not pb.is_etf_code(p["code"])) and int(p.get("avail_qty") or 0) > 0
                ]
                if pos_live:
                    q_map = pb.fetch_quotes_batch([p["code"] for p in pos_live])
                    suspects = []
                    for p in pos_live:
                        q = q_map.get(p["code"]) or {}
                        chg_p = float(q.get("chg_pct") or 0.0)
                        big_net = float(q.get("big_net_pct") or 0.0)
                        sl_p = float(p.get("stop_loss") or 0.0)
                        cur_p = float(q.get("price") or p.get("last_price") or 0.0)
                        if chg_p <= -3.5 and big_net <= -10.0 and (sl_p <= 0 or cur_p > sl_p):
                            if not db.has_seen_intel_event(f"EMG_CLINIC:{today_s}:{p['code']}"):
                                suspects.append((p, q))
                    if suspects:
                        s_df = db.load_stock_list()
                        ind_map = {}
                        ind_peers: dict[str, list[str]] = {}
                        if s_df is not None and not s_df.empty and "industry" in s_df.columns:
                            for r_c, r_i in zip(s_df["code"].astype(str), s_df["industry"].astype(str)):
                                ind_map[r_c] = r_i
                                if r_i and r_i not in ("nan", "None", "-"):
                                    ind_peers.setdefault(r_i, []).append(r_c)
                        for p, q in suspects[:2]:
                            ind_nm = ind_map.get(p["code"], "")
                            peers = [c for c in ind_peers.get(ind_nm, []) if c != p["code"]][:8]
                            sec_avg = 0.0
                            if peers:
                                pq_map = pb.fetch_quotes_batch(peers)
                                p_chgs = [float(pq.get("chg_pct") or 0.0) for pq in pq_map.values() if float(pq.get("price") or 0) > 0]
                                if p_chgs:
                                    sec_avg = sum(p_chgs) / len(p_chgs)
                            if (float(q.get("chg_pct") or 0.0) - sec_avg) <= -2.8:
                                diag = intel_radar.diagnose_intraday_crash_with_ai(p, q, sec_avg, today_s)
                                c_toks = int(diag.get("ai_tokens") or 0)
                                if diag.get("action") == "EXIT_NOW":
                                    # 【P1-4 风控隔离】：彻底剥夺 LLM 盘中直接市价斩仓权限，严禁基于非结构化舆情触发市价强平；
                                    # 仅发出最高级别人工确认告警，严格由机械 ATR 止损线或人工复核决定卖出。
                                    clinic_msg = (
                                        f"【盘中急诊人工确认告警 · 未自动斩仓】 {p['code']} {p.get('name','')} "
                                        f"逆板块闪崩({q.get('chg_pct',0):+.2f}% vs 板块{sec_avg:+.2f}%)，"
                                        f"AI提示疑似利空({diag.get('reason','')})。"
                                        f"已按风控规则拦截 LLM 市价卖单，请人工核实公告决定是否减仓，机械止损线({float(p.get('stop_loss') or 0):.2f})持续守护中。"
                                    )
                                    add_autopilot_log("盘中急诊告警", clinic_msg, tone="warn", ai_tokens=c_toks)
                                elif c_toks > 0:
                                    add_autopilot_log(
                                        "盘中急诊留守",
                                        f"【盘中异动急诊】 {p['code']} {p.get('name','')} 逆势回撤({q.get('chg_pct',0):+.2f}%)，AI核验无实质利空({diag.get('reason','')})，维持原棘轮止损线持有",
                                        tone="info",
                                        ai_tokens=c_toks,
                                    )
            except Exception:
                pass

    return {
        "ok": True,
        "circuit_breaker": circuit_breaker,
        "daily_ret_pct": daily_ret_pct,
        "total_ret_pct": tot_ret_pct,
        "live_regime": live_reg,
        "regime_shift_msg": regime_shift_msg or clinic_msg,
    }


def _ask_ai_devil_advocate(cands: list[dict], max_pick: int, reg_cn: str, horizon: int = 10) -> tuple[list[str], str, int]:
    """
    唤醒本地 AI 大模型扮演『全维情报首席风控复核官』(V4.3 模块3 + 模块5)：
    - 自动挂载每只候选股的【PIT经营现金流净现比、扣非EPS、近90日股东回购/增持、细分板块共振度、近14日去噪真实公告、今日财联社核心电报】；
    - 接入 forward_ab_ledger 实盘归因治理闸门：若 AI 近30笔相对裸量化组无正 Alpha (STRICT_VETO_ONLY)，自动将 AI 权限收紧为纯黑天鹅一票否决制！
    """
    if not cands:
        return [], "今日无符合风控底线的合格标的，保持防守不强行开仓", 0

    is_long_60 = int(horizon or 10) >= 60
    cand_limit = max(18, max_pick + 4) if is_long_60 else max(8, max_pick + 3)
    default_codes = [c["code"] for c in cands[:max_pick]]
    if not ai_client.is_configured():
        return default_codes, f"[规则模式·未启用AI] 按V4.3量化多因子优选: {', '.join(default_codes)}", 0

    # 模块5b：查询前向 A/B 账本自适应治理权限
    try:
        gov_info = pb.evaluate_ai_governance_mode(horizon=horizon)
    except Exception:
        gov_info = {"mode": "STRICT_VETO_ONLY" if is_long_60 else "FULL_TRADER", "reason": "默认治理"}
    strict_veto_mode = is_long_60 or (gov_info.get("mode") == "STRICT_VETO_ONLY")

    # 模块3：拉取近14日巨潮去噪真实公告 + 今日财联社宏观行业脱水电报
    try:
        dossier = intel_radar.build_candidates_intel_dossier(cands[:cand_limit], lookback_days=14)
    except Exception:
        dossier = {"by_code": {}, "cls_digest": []}
    per_brief = dossier.get("by_code") or {}
    raw_cls = dossier.get("cls_digest") or []
    cls_digest = "\n".join(raw_cls) if isinstance(raw_cls, list) else str(raw_cls).strip()

    lines = []
    for idx, c in enumerate(cands[:cand_limit], 1):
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
        d_b = per_brief.get(c["code"]) or {}
        if d_b.get("quality_str"):
            f_parts.append(str(d_b["quality_str"]))
        if d_b.get("insider_str") and d_b.get("insider_str") != "无近期增减持":
            f_parts.append(f"资本动向:{d_b['insider_str']}")
        notice_s = str(d_b.get("notice_str") or "近14日无重大异动公告")
        f_str = " ".join(f_parts)
        lines.append(
            f"{idx}. {c['code']} {c['name']} | 现价:{c['live_price']:.2f}({c['chg_pct']:+.2f}%, 较VWAP{vs_vwap:+.2f}%) | "
            f"策略:[{setups_s}] | 质量:[{f_str}] | 公告:[{notice_s}] | 盘口:[{c['reason']}] | 止损:{c['stop_loss']:.2f} 止盈:{c['take_profit']:.2f}"
        )

    cls_block = f"\n【今日财联社核心宏观/行业电报】：\n{cls_digest}\n" if cls_digest else "\n"

    if strict_veto_mode:
        sys_prompt = (
            "你是A股多因子定量基金的『黑天鹅与治理风险排雷官』。以下候选股已通过日均成交额、"
            "历史PIT季报盈利与经营现金流/扣非排雷、细分板块盘中共振过滤及多因子排序，并已做过细分行业分散。\n"
            "【核验准则】：请结合每只股票的【近14日真实公告】、【现金流/回购增持质量】与【今日宏观行业电报】，"
            "严格只剔除存在重大财务造假嫌疑、监管立案、股东新增违规减持、退市隐患、主业突发崩塌或行业重大突发政策利空的黑天鹅标的！"
            "绝不能因短期微跌或主观偏好擅自打乱量化前排顺序或缩减分散持仓数量。\n"
            "严格只输出一行 JSON，格式：{\"veto_codes\": [\"仅填需剔除的黑天鹅代码，无实质风险请留空数组[]\"], \"reason\": \"60字以内复核意见\"}"
        )
    else:
        sys_prompt = (
            "你是A股10日波段基金的『首席投决与独立风控官』。以下候选股已通过本地量化初筛"
            "（均已满足PE盈利与现金流排雷、站稳当日分时VWAP均价线、非孤股逆板块塌方且行业互不重复）。\n"
            "【核验准则】：请综合每只股票的【估值与净现比质量】、【近90日回购/增持】、【近14日真实公告】、【细分板块共振度】及【今日财联社行业电报】，"
            "挑出 0 到 {max_pick} 只真正具备基本面安全垫与催化剂共振的高胜率标的。"
            "若发现近14日存在隐性利空公告、估值透支或风险收益比平庸，请果断剔除；若整体优势不足可返回空数组 [] 宁缺毋滥。\n"
            "严格只输出一行 JSON，格式：{\"picks\": [\"代码1\"], \"reason\": \"60字以内简明决策理由\"}"
        ).replace("{max_pick}", str(max_pick))
    user_prompt = (
        f"当前大盘环境:{reg_cn} | 治理模式:{gov_info.get('mode','DEFAULT')}"
        + cls_block
        + (
            f"今日14:35拟建仓分散候选池(共{min(len(cands), cand_limit)}只，目标保留前{max_pick}只干净标的)：\n"
            if strict_veto_mode
            else f"今日14:35尾盘投决会候选名单(最多选{max_pick}只)：\n"
        )
        + "\n".join(lines)
    )
    est_tokens = (len(sys_prompt) + len(user_prompt)) // 2 + (240 if strict_veto_mode else 150)

    try:
        raw = ai_client.chat(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=360 if strict_veto_mode else 200,
            retries=1,
        )
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            obj = json.loads(m.group(0))
            reason = str(obj.get("reason") or "AI复核完毕").strip()
            valid_set = {c["code"] for c in cands}
            if strict_veto_mode:
                veto_raw = obj.get("veto_codes")
                if isinstance(veto_raw, list):
                    veto_set = {str(x).strip().zfill(6) for x in veto_raw if str(x).strip().zfill(6) in valid_set}
                    kept = [c["code"] for c in cands if c["code"] not in veto_set][:max_pick]
                    if veto_set:
                        return kept, f"AI排雷剔除{sorted(veto_set)}({reason})", est_tokens
                    return kept, f"AI全维情报排雷通过({reason})", est_tokens
            raw_picks = obj.get("picks")
            if isinstance(raw_picks, list) and len(raw_picks) == 0:
                return [], f"AI残酷否决全部候选({reason})，今日保持空仓观望", est_tokens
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

    # 【V5.0 机构核心模式 · 月度阶梯低换手换仓 (R20 / Buf180 / MaxSwaps<=4 / 0 Token)】
    if str(st_ap.get("strategy_mode") or "V5_CORE").upper() == "V5_CORE" and mock_activity is None:
        from app.strategy import v5_core

        v5_st = v5_core.load_v5_state() or {}
        gen_info = v5_st.get("live_forward_genesis") or {}
        last_reb_d = str(
            v5_st.get("last_rebalance_date")
            or gen_info.get("start_date")
            or v5_st.get("genesis_date")
            or ""
        )[:10]
        td_elapsed = pb.count_trading_days_since(last_reb_d) if last_reb_d else 999
        cfg_v5 = v5_core.DEFAULT_V5_MONTHLY
        reb_step_td = int(cfg_v5.rebal_days)  # 20 trading days
        target_n = int(cfg_v5.n_hold)         # 30 stocks

        positions = pb.get_positions()
        held_stocks = [
            str(p["code"]).zfill(6)
            for p in positions
            if int(p.get("total_qty") or 0) > 0 and (not pb.is_etf_code(p["code"]))
        ]
        pos_by_code = {str(p["code"]).zfill(6): p for p in positions}
        v5_plan = v5_core.compute_v5_rebalance_plan(held_stocks, config=cfg_v5)
        hard_list = list(v5_plan.get("sell_hard") or [])
        rot_list = list(v5_plan.get("sell_buffer") or [])
        buy_list = list(v5_plan.get("buy") or [])

        is_monthly_window = (td_elapsed >= reb_step_td) or bool(force)
        need_slot_refill = (len(held_stocks) < target_n) or bool(hard_list)

        if (not is_monthly_window) and (not need_slot_refill):
            wait_td = max(1, reb_step_td - td_elapsed)
            msg = (
                f"【14:40 V5.0 静默守仓】 当前持有 {len(held_stocks)}/{target_n} 只核心股 (asof={v5_plan.get('asof')})，"
                f"距上次换仓日({last_reb_d})已过 {td_elapsed}/{reb_step_td} 交易日，剩余 {wait_td} 交易日再评审换仓，今日零换手！"
            )
            _set_stage_flag("等待14:54现金归集(V5静默守仓)", col_flag="done_tail_buy")
            add_autopilot_log("14:40 V5静默守仓", msg, tone="info", ai_tokens=0)
            return {"ok": True, "strategy_mode": "V5_CORE", "msg": msg, "bought": [], "sold": []}

        # 决定本次需卖出列表：月度换仓窗执行 hard + buffer(最多4只)；月中补槽仅执行 hard
        sells_to_exec = (hard_list + rot_list) if is_monthly_window else hard_list
        sold_logs = []
        for s_it in sells_to_exec:
            c_s = str(s_it["code"]).zfill(6)
            p_s = pos_by_code.get(c_s)
            if not p_s or int(p_s.get("avail_qty") or 0) <= 0:
                continue
            r_s = pb.place_order(
                code=c_s,
                direction="SELL",
                order_price=0.0,
                order_qty=int(p_s["avail_qty"]),
                order_type="MARKET",
                reason=f"V5月度换仓卖出:{str(s_it.get('reason') or '')[:14]}",
                name=p_s.get("name") or c_s,
                horizon=60,
            )
            if r_s.get("ok"):
                sold_logs.append(f"{c_s} {p_s.get('name', '')}")

        # 确定本次需买入列表（严格补足至 n_hold=30 只，每只等权 ~3.15%）
        pos_mid = pb.get_positions()
        cur_held_set = {
            str(p["code"]).zfill(6)
            for p in pos_mid
            if int(p.get("total_qty") or 0) > 0 and (not pb.is_etf_code(p["code"]))
        }
        slots_needed = max(0, target_n - len(cur_held_set))
        buys_to_exec = [b for b in buy_list if str(b["code"]).zfill(6) not in cur_held_set][:slots_needed]

        bought_logs = []
        if buys_to_exec:
            acc_now = pb.get_account_summary()
            tot_asset = max(1.0, float(acc_now["total_asset"]))
            target_per_stock = tot_asset * 0.95 / float(target_n)
            est_need = target_per_stock * len(buys_to_exec) * 1.01
            shortfall = est_need - float(acc_now["cash"])

            # 若现金不足，按需赎回 511360 债券现金垫
            if shortfall > 100.0:
                for p in pos_mid:
                    if pb.is_bond_cash_etf(p["code"]) and int(p.get("avail_qty") or 0) >= 100 and shortfall > 100.0:
                        lp_b = max(0.01, float(p.get("last_price") or p.get("avg_cost") or 100.0))
                        need_lots = int((shortfall * 1.005) // (lp_b * 100.0)) + 1
                        sell_q = min(int(p["avail_qty"]), max(100, need_lots * 100))
                        r_red = pb.place_order(
                            code=p["code"], direction="SELL", order_price=0.0, order_qty=sell_q,
                            order_type="MARKET", reason="V5换仓按需赎回511360现金垫", name=p["name"],
                        )
                        if r_red.get("ok"):
                            shortfall -= sell_q * lp_b

            q_map = pb.fetch_quotes_batch([str(b["code"]).zfill(6) for b in buys_to_exec], sync_kline=False)
            for b_it in buys_to_exec:
                c_b = str(b_it["code"]).zfill(6)
                q_b = q_map.get(c_b) or {}
                px = float(q_b.get("ask1") or q_b.get("price") or 0.0)
                if px <= 0:
                    continue
                up_lim = q_b.get("up_limit")
                if up_lim and px >= float(up_lim) - 0.01 and int(q_b.get("ask_total_lots") or 0) == 0:
                    continue  # 跳过一字涨停买不进标的
                qty = int(target_per_stock // (px * 100.0)) * 100
                if qty < 100:
                    continue
                r_b = pb.place_order(
                    code=c_b,
                    direction="BUY",
                    order_price=px,
                    order_qty=qty,
                    order_type="MARKET",
                    stop_loss=0.0,
                    take_profit=0.0,
                    reason=f"V5月度换仓等权买入(#{b_it.get('rank', '')})",
                    name=str(b_it.get("name") or q_b.get("name") or c_b),
                    horizon=60,
                    max_single_stock_pct=10.0,
                    max_total_stock_pct=97.0,
                )
                if r_b.get("ok"):
                    bought_logs.append(f"{c_b} {b_it.get('name', '')}")
                    try:
                        with db.get_conn() as _conn_v5t:
                            _conn_v5t.execute(
                                "UPDATE paper_positions SET origin_tag='V5_CORE', stop_loss=0.0, take_profit=0.0 WHERE code=?",
                                (c_b,),
                            )
                    except Exception:
                        pass

        # 仅在月度正式换仓窗更新 last_rebalance_date 节拍锚点
        if is_monthly_window:
            v5_st["last_rebalance_date"] = _today_str()
            v5_st["asof"] = v5_plan.get("asof")
            v5_core.save_v5_state(v5_st)

        mode_lbl = "月度阶梯换仓" if is_monthly_window else "月中硬排雷补槽"
        msg = (
            f"【14:40 V5.0 {mode_lbl}】 卖出 {len(sold_logs)} 只"
            + (f"({', '.join(sold_logs)})" if sold_logs else "")
            + f" | 等权买入 {len(bought_logs)} 只"
            + (f"({', '.join(bought_logs)})" if bought_logs else "")
            + f" | 0 Token 零情绪执行"
        )
        _set_stage_flag("等待14:54现金归集", col_flag="done_tail_buy", add_buys=len(bought_logs))
        add_autopilot_log("14:40 V5尾盘建仓", msg, tone="bull" if (bought_logs or sold_logs) else "info", ai_tokens=0)
        return {"ok": True, "strategy_mode": "V5_CORE", "msg": msg, "sold": sold_logs, "bought": bought_logs}

    hz = st_ap["horizon"]
    live_reg = guard.get("live_regime") or ck.evaluate_live_intraday_regime(
        horizon=hz, ttl_sec=0.0, mock_activity=mock_activity, mock_indexes=mock_indexes
    )
    reg_code = str(live_reg.get("regime") or "NEUTRAL")
    reg_cn = str(live_reg.get("regime_cn") or "黄灯·观察期")

    # 【修复 L5 防失控闸门：14:40 盘中极端恐慌暂停建仓保护】
    # 注意：10日短线在恐慌日返回 BEAR(红灯)，而 60/120 日长线慢轮动在极端恐慌日(上涨占比<23.5%)返回 NEUTRAL(持仓不恐慌清仓、仅暂停新开槽位)！
    is_panic_pause = (reg_code == "BEAR") or (int(hz) >= 60 and reg_code != "BULL")
    if is_panic_pause and not force:
        msg = (
            f"【14:40 盘中恐慌暂停建仓保护】 实时检测到市场处于【{reg_cn}】"
            f"({live_reg.get('trigger_reason', '')})，严格执行恐慌日不接飞刀纪律，今日暂停尾盘新开仓！闲置现金将于14:54自动泊入债券ETF。"
        )
        _set_stage_flag("等待14:54现金归集(恐慌暂停建仓)", col_flag="done_tail_buy")
        add_autopilot_log("14:40 红灯拒买", msg, tone="warn", ai_tokens=0)
        return {"ok": False, "regime_blocked": True, "live_regime": live_reg, "msg": msg, "bought": []}

    max_buys = max(0, int(st_ap["max_daily_buys"]) - (0 if force else int(st_ap["daily_buys_count"])))
    if max_buys <= 0:
        _set_stage_flag("等待14:54现金归集", col_flag="done_tail_buy")
        return {"skipped": True, "msg": "今日新开仓名额已满"}

    # 计算当前纯 Alpha 个股仓位占比 vs 冷启动过渡宽基 ETF 仓位占比 (方案1自动轮动置换支持)
    acc = pb.get_account_summary()
    tot_asset = max(1.0, float(acc["total_asset"]))
    positions = pb.get_positions()
    stock_mkt_val = sum(float(p["market_value"]) for p in positions if not pb.is_bond_cash_etf(p["code"]))
    bridge_mkt_val = sum(float(p["market_value"]) for p in positions if pb.is_bridge_equity_etf(p))
    alpha_mkt_val = max(0.0, stock_mkt_val - bridge_mkt_val)
    cur_stock_pos_pct = stock_mkt_val / tot_asset * 100.0
    cur_alpha_pos_pct = alpha_mkt_val / tot_asset * 100.0
    max_pos_pct = float(st_ap["max_total_pos_pct"])

    if cur_alpha_pos_pct >= max_pos_pct - 1.0 or (bridge_mkt_val <= 1.0 and cur_stock_pos_pct >= max_pos_pct - 1.0):
        msg = f"当前Alpha股票仓位已达 {cur_alpha_pos_pct:.1f}% (目标上限 {max_pos_pct:.0f}%)，无需新开股票仓位"
        _set_stage_flag("等待14:54现金归集", col_flag="done_tail_buy")
        add_autopilot_log("14:40 仓位已满", msg, tone="info", ai_tokens=0)
        return {"ok": True, "msg": msg, "bought": []}

    # 【V4.1 60日 3 槽 20 交易日慢轮动节拍锁】：避免 3 天内一次性打光 90% 弹药，保证每 20 个交易日建 1/3 槽位 (~30%)
    # 【修复 L1b】：节拍锚定独立状态列 last_tranche_date + open_mature_slot（而非会被满期展期污染的 max(entry_date)），
    # 确保第 58~60 日早盘有满期持仓调出时，即便部分强势股同日展期，下午 14:40 仍立即补齐释放的槽位！
    tranche_cap_pct = max_pos_pct
    if int(hz) >= 60 and not force:
        held_60 = [
            p for p in positions
            if (not pb.is_bond_cash_etf(p["code"]))
            and (not pb.is_bridge_equity_etf(p))
            and int(p.get("horizon") or 10) >= 60
        ]
        open_mat_slot = int(st_ap.get("open_mature_slot") or 0)
        if held_60 and open_mat_slot == 0:
            non_rolled_eds = [
                str(p.get("entry_date") or "")[:10]
                for p in held_60
                if f"[展期@" not in str(p.get("note") or "")
            ]
            anchor_ed = str(st_ap.get("last_tranche_date") or "")[:10] or (
                max(non_rolled_eds) if non_rolled_eds else max(str(p.get("entry_date") or "")[:10] for p in held_60)
            )
            t_days_elapsed = pb.count_trading_days_since(anchor_ed)
            n_tranches_60 = max(1, len({str(p.get("entry_date") or "")[:10] for p in held_60}))
            cur_60_pct = sum(float(p["market_value"]) for p in held_60) / tot_asset * 100.0
            cfg_tr_int = int(st_ap.get("tranche_interval_days") or 0)
            eff_wait_td = cfg_tr_int if cfg_tr_int > 0 else 18
            eff_step_lbl = cfg_tr_int if cfg_tr_int > 0 else 20
            if t_days_elapsed < eff_wait_td and (len(held_60) >= 4 or cur_60_pct >= (max_pos_pct / 3.0) * 0.75):
                wait_days = max(1, eff_step_lbl - t_days_elapsed)
                bridge_tip = f"，期间由 {bridge_mkt_val/tot_asset*100:.1f}% 宽基过渡底仓承接权益Beta" if bridge_mkt_val > 100.0 else ""
                msg = (
                    f"【14:40 轮动节拍等待期】 当前已持有第 {min(3, n_tranches_60)}/3 Alpha槽位 ({len(held_60)}只, {cur_60_pct:.1f}%仓位{bridge_tip}，"
                    f"最近建槽日 {anchor_ed})，距下一批 {eff_step_lbl} 交易日轮动窗口还剩约 {wait_days} 个交易日，今日保持定力不追买。"
                )
                _set_stage_flag("等待14:54现金归集(60日节拍等待)", col_flag="done_tail_buy")
                add_autopilot_log("14:40 慢轮动节拍", msg, tone="info", ai_tokens=0)
                return {"ok": True, "msg": msg, "bought": []}
        # 单批次槽位增量上限：每次新开/补齐槽位最多加仓 ~32% Alpha个股权益（若存在冷启动过渡ETF将按缺口自动等额置换）
        tranche_cap_pct = min(max_pos_pct, cur_alpha_pos_pct + max(32.0, max_pos_pct / 3.0 + 2.0))

    ck_st = ck.load_cockpit_state() or {}
    # 无人值守防过期保护：若本地数据落后 >= 2 个交易日，走 Tushare Pro 5000积分增量补齐！
    if (not force) and mock_activity is None and pb.count_trading_days_since(str(ck_st.get("asof") or "")) >= 2:
        try:
            from app.data import fetcher, tushare_source as _ts
            if _ts.is_tushare_configured():
                _ts.sync_daily_incremental_ts()
            else:
                s_df = db.load_stock_list()
                if s_df is not None and not s_df.empty:
                    fetcher.update_all_kline(s_df["code"].astype(str).tolist(), start_date="20210101", incremental=True, workers=16)
                fetcher.update_index_kline("sh000001", start_date="20210101")
            ck_st = ck.refresh_latest_cockpit_fast() or ck_st
            add_autopilot_log("自动增量刷新", f"检测到本地数据落后，已通过 Tushare 自动同步最新日线并重算 (asof={ck_st.get('asof')})", tone="info")
        except Exception:
            pass
    h_sub = (ck_st.get("horizons") or {}).get(str(hz)) or ck_st

    # 【修复 R10】：自动交易严格使用 strict_only=True 与 allow_pool_expansion=False，严禁放宽用户硬约束或补入池外股票！
    s_query = st_ap["stock_query"]
    if s_query:
        s_res = fs.run_ai_stock_screen(s_query, list(h_sub.get("stocks") or []), strict_only=True)
        cand_rows = list(s_res.get("rows") or [])
    else:
        cand_rows = list(h_sub.get("today_picks") or [])

    # 调用已升级的 build_one_click_plan (传入 include_redeemable_bond_cash=True 预估可赎回债券ETF购买力，但先不实际卖债券ETF！)
    # 【修复 S3】：严禁 allow_pool_expansion=True 混入未过 V4.1 路由与 ATR<=4.8% 过滤的旧 stocks[:80] 全表！
    plan = pb.build_one_click_plan(
        candidate_rows=cand_rows,
        horizon=hz,
        max_buy_count=max(18, max_buys + 4) if int(hz) >= 60 else max(6, max_buys + 4),
        per_stock_pct=float(st_ap["per_stock_pct"]),
        strict_regime_gate=False,
        regime_pos_cap_pct=tranche_cap_pct,
        allow_pool_expansion=False,
        include_redeemable_bond_cash=True,
    )
    buy_cands = list(plan.get("buy_plan") or [])

    # 唤醒 AI 做残酷证伪 / 黑天鹅排雷
    chosen_codes, ai_reason, used_tokens = _ask_ai_devil_advocate(buy_cands, max_pick=max_buys, reg_cn=reg_cn, horizon=hz)
    chosen_items = [it for it in buy_cands if it["code"] in chosen_codes][:max_buys]

    # 【升级 Top 4 · GPT 建议 5】：10日短波段启用新机会对比已有持仓的换仓收益门槛；60日多因子核心靠分散轮动无需该门槛
    held_stocks = [p for p in positions if not pb.is_bond_cash_etf(p["code"])]
    if int(hz) < 60 and len(held_stocks) >= 2 and chosen_items:
        filtered_by_hurdle = []
        for it in chosen_items:
            cand_p_cal = float(it.get("p_tb_calibrated") or it.get("p_tb") or 0.50)
            if cand_p_cal >= 0.495:
                filtered_by_hurdle.append(it)
        if not filtered_by_hurdle and chosen_items:
            ai_reason = f"[换仓门槛拦截:新候选优势不足以覆盖摩擦成本] {ai_reason}"
        chosen_items = filtered_by_hurdle

    # 【关键执行顺序优化】：仅当 AI 复核通过、确实有需要买入的股票 (chosen_items 非空) 且当前账面现金不足时，
    # 优先赎回『方案1：冷启动宽基过渡ETF』(高弹性卫星优先，释放权益敞口与现金)，若仍有缺口再赎回 T+0 短融 ETF！
    if chosen_items:
        actual_need_cash = sum(float(it["est_amount"]) * 1.008 for it in chosen_items)
        acc_now = pb.get_account_summary()
        shortfall = actual_need_cash - float(acc_now["cash"])
        # 若持有冷启动过渡宽基 ETF，为维持总权益不超过 max_pos_pct，即便账面有少量机动现金也优先按新槽买入额等量置换过渡宽基 ETF；
        # 若当前 Alpha 仓位已过半 (>= max_pos_pct * 0.50，即正在开启最后的第 3 槽)，一次性全额清空剩余全部过渡宽基 ETF，杜绝残留零碎尾巴！
        total_redeemable_bridge = sum(
            float(p["market_value"]) for p in positions if pb.is_bridge_equity_etf(p) and int(p["avail_qty"]) > 0
        )
        if cur_alpha_pos_pct >= float(max_pos_pct) * 0.50:
            target_bridge_swap = total_redeemable_bridge
        else:
            target_bridge_swap = min(
                total_redeemable_bridge,
                sum(float(it["est_amount"]) for it in chosen_items),
            )
        need_from_bridge = max(shortfall, target_bridge_swap)
        if need_from_bridge > 100.0:
            # 置换优先级：高波动成长/中小盘卫星(159915 -> 512100)优先于大盘核心压舱石(510310/510300)
            def _bridge_redeem_prio(pos_item: dict) -> tuple:
                c_s = str(pos_item.get("code") or "")
                if c_s.startswith(("159915", "588")):
                    return (0, c_s)
                if c_s.startswith(("512100", "159845", "510500", "563300")):
                    return (1, c_s)
                return (2, c_s)

            bridge_pos_sorted = sorted(
                [p for p in positions if pb.is_bridge_equity_etf(p) and int(p["avail_qty"]) > 0],
                key=_bridge_redeem_prio,
            )
            for p in bridge_pos_sorted:
                if need_from_bridge <= 100.0:
                    break
                lp = max(0.01, float(p["last_price"] or p["avg_cost"] or 1.0))
                avail_sh = int(p["avail_qty"])
                need_lots = int((need_from_bridge * 1.003) // (lp * 100.0)) + 1
                sell_qty = min(avail_sh, max(100, need_lots * 100))
                # 若赎回后该只过渡 ETF 仅剩不足 1.5 万元零头碎股，直接一并清完，避免账户残留碎股尾巴
                if (avail_sh - sell_qty) * lp < 15000.0:
                    sell_qty = avail_sh
                r_br = pb.place_order(
                    code=p["code"], direction="SELL", order_price=0.0, order_qty=sell_qty,
                    order_type="MARKET", reason="新槽建仓自动置换过渡宽基ETF", name=p["name"],
                )
                if r_br.get("ok"):
                    sold_val = sell_qty * lp
                    need_from_bridge -= sold_val
                    shortfall -= sold_val

        if shortfall > 100.0:
            for p in positions:
                if pb.is_bond_cash_etf(p["code"]) and int(p["avail_qty"]) > 0 and shortfall > 100.0:
                    lp = max(0.01, float(p["last_price"] or p["avg_cost"] or 100.0))
                    need_lots = int((shortfall * 1.005) // (lp * 100.0)) + 1
                    sell_qty = min(int(p["avail_qty"]), max(100, need_lots * 100))
                    r_red = pb.place_order(
                        code=p["code"], direction="SELL", order_price=0.0, order_qty=sell_qty,
                        order_type="MARKET", reason="尾盘按AI入选单缺口赎回现金ETF", name=p["name"],
                    )
                    if r_red.get("ok"):
                        shortfall -= sell_qty * lp

    # 赎回置换完成后刷新最新 Alpha 仓位与剩余过渡宽基仓位，确保单槽上限与总敞口上限双双严丝合缝
    pos_after = pb.get_positions()
    rem_bridge_pct = sum(float(p["market_value"]) for p in pos_after if pb.is_bridge_equity_etf(p)) / tot_asset * 100.0
    cur_alpha_pos_pct = sum(
        float(p["market_value"]) for p in pos_after
        if (not pb.is_bond_cash_etf(p["code"])) and (not pb.is_bridge_equity_etf(p))
    ) / tot_asset * 100.0

    bought_logs = []
    pending_logs = []
    sess_st = pb.get_trading_session_state()
    now_hm = datetime.datetime.now().hour * 100 + datetime.datetime.now().minute
    use_passive_peg = (
        (not force)
        and (mock_activity is None)
        and bool(sess_st.get("can_match_live"))
        and (1435 <= now_hm <= 1446)
    )
    eff_loop_cap_pct = min(float(max_pos_pct) + 1.5, float(tranche_cap_pct) + 1.2)
    eff_total_stock_gate_pct = max(35.0, min(float(max_pos_pct) + 2.0, eff_loop_cap_pct + rem_bridge_pct + 1.5))
    for it in chosen_items:
        # 【修复 L2b】：严格同时校验单批次 Alpha 槽位上限 tranche_cap_pct 与含过渡ETF的总权益上限 max_pos_pct！
        add_est_pct = float(it["est_amount"]) / tot_asset * 100.0
        if cur_alpha_pos_pct + add_est_pct > eff_loop_cap_pct:
            break
        if (cur_alpha_pos_pct + rem_bridge_pct + add_est_pct) > float(max_pos_pct) + 1.5:
            break
        exec_price = (
            float(it.get("passive_peg_price") or it["order_price"])
            if use_passive_peg
            else float(it["order_price"])
        )
        ord_reason = (
            f"AI尾盘低吸:{it['reason'][:14]}"
            if use_passive_peg
            else f"AI尾盘值守:{it['reason'][:16]}"
        )
        res = pb.place_order(
            code=it["code"],
            direction="BUY",
            order_price=exec_price,
            order_qty=int(it["order_qty"]),
            order_type="LIMIT",
            stop_loss=float(it["stop_loss"]),
            take_profit=float(it["take_profit"]),
            reason=ord_reason,
            name=it["name"],
            horizon=int(hz or 10),
            is_drill=bool(force and not sess_st["can_match_live"]),
            max_total_stock_pct=eff_total_stock_gate_pct,
        )
        if res.get("ok"):
            cur_alpha_pos_pct += add_est_pct
            if str(res.get("status") or "") == "PENDING":
                pending_logs.append(f"{it['code']} {it['name']}({it['order_qty']}股@低吸{exec_price:.2f})")
            else:
                bought_logs.append(f"{it['code']} {it['name']}({it['order_qty']}股@{exec_price:.2f})")

    if bought_logs and int(hz) >= 60:
        with _AP_LOCK, db.get_conn() as conn_tr:
            conn_tr.execute(
                "UPDATE autopilot_state SET last_tranche_date=?, open_mature_slot=0, updated_at=? WHERE id=1",
                (_today_str(), _now_str()),
            )
    if not pending_logs:
        with _AP_LOCK, db.get_conn() as conn_tf:
            conn_tf.execute("UPDATE autopilot_state SET done_tail_followup=1 WHERE id=1")

    # 【模块 5：自动记录前向 A/B 四组归因对照沙箱 (B:裸量化 vs C:VWAP盘口过审 vs D:被拒对照 vs E:最终执行)】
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

    exec_parts = []
    if bought_logs:
        exec_parts.append(f"已成交 {len(bought_logs)} 只: {', '.join(bought_logs)}")
    if pending_logs:
        exec_parts.append(f"已挂买一被动低吸单 {len(pending_logs)} 笔(14:48复核补单): {', '.join(pending_logs[:6])}")
    if not exec_parts:
        exec_parts.append("本次未新开仓")

    stage_next = "等待14:48低吸复核补单" if pending_logs else "等待14:54现金归集"
    msg = f"【14:35 尾盘AI投决建仓】 AI复核结论: {ai_reason} | " + "；".join(exec_parts)
    _set_stage_flag(stage_next, col_flag="done_tail_buy", add_buys=len(bought_logs))
    add_autopilot_log(
        "14:35 尾盘建仓",
        msg,
        tone="bull" if (bought_logs or pending_logs) else "info",
        ai_tokens=used_tokens,
    )
    return {
        "ok": True,
        "msg": msg,
        "bought": bought_logs,
        "pending": pending_logs,
        "ai_tokens": used_tokens,
    }


def run_stage_tail_followup(force: bool = False) -> dict:
    """
    Stage 3b (14:48 尾盘被动低吸单超时复核与防诱多补单，0 Token)：
      - 先触发一次实时撮合，让已触及买一价的被动挂单自然零冲击成交；
      - 对仍处于 PENDING 的『AI尾盘低吸:』买单逐笔复检 14:48 最新分时结构：
        * 若尾盘跳水跌破 VWAP*0.994、跌幅<=-3.0% 或主力大单翻空(<=-10%) -> 立即撤单弃买，精准躲避 14:45 尾盘偷袭杀跌！
        * 若尾盘脉冲拉高超限 (>+4.6% 或超低吸价 2.8%) -> 撤单不追高；
        * 若形态稳健站在 VWAP 之上 -> 撤销原被动单，改以卖一可成交限价(ask1*1.001)补单成交，确保 14:54 前建齐目标槽位！
    """
    if not _try_claim_stage_lock("done_tail_followup", force=force):
        return {"skipped": True, "msg": "今日14:48尾盘低吸补单已执行"}

    st_ap = get_autopilot_status(log_limit=1)
    hz = int(st_ap.get("horizon") or 60)
    today_s = _today_str()
    try:
        pb.poll_and_match()
    except Exception:
        pass

    with db.get_conn() as conn:
        pend_rows = conn.execute(
            """
            SELECT order_id, code, name, order_price, order_qty, stop_loss, take_profit
            FROM paper_orders
            WHERE status='PENDING' AND direction='BUY' AND reason LIKE 'AI尾盘低吸:%'
            ORDER BY order_id ASC
            """
        ).fetchall()
        passive_filled_cnt = int(
            (
                conn.execute(
                    """
                    SELECT COUNT(*) FROM paper_orders
                    WHERE status='FILLED' AND direction='BUY' AND reason LIKE 'AI尾盘低吸:%' AND order_time >= ?
                    """,
                    (f"{today_s} 00:00:00",),
                ).fetchone()
                or [0]
            )[0]
        )

    swept_logs = []
    aborted_logs = []
    if pend_rows:
        q_map = pb.fetch_quotes_batch([str(r[1]) for r in pend_rows])
        for o_id, code, nm, o_price, o_qty, sl_p, tp_p in pend_rows:
            code = str(code)
            nm = str(nm or code)
            o_price = float(o_price or 0.0)
            o_qty = int(o_qty or 0)
            q = q_map.get(code) or pb.fetch_quote_fast(code)
            live_p = float(q.get("price") or o_price)
            chg_p = float(q.get("chg_pct") or 0.0)
            big_net = float(q.get("big_net_pct") or 0.0)
            vol_sh = float(q.get("volume") or 0.0)
            amt_v = float(q.get("amount") or 0.0)
            vwap_v = float(q.get("vwap") or 0.0) or ((amt_v / vol_sh) if (vol_sh > 0 and amt_v > 0) else live_p)

            # 先撤销未成交被动单以释放冻结现金
            c_res = pb.cancel_order(int(o_id))
            if not c_res.get("ok"):
                continue

            if (vwap_v > 0 and live_p < vwap_v * 0.994) or chg_p <= -3.0 or big_net <= -10.0:
                aborted_logs.append(f"{code} {nm}[破VWAP/转弱撤单]")
                continue
            if chg_p > 4.6 or (o_price > 0 and live_p > o_price * 1.028):
                aborted_logs.append(f"{code} {nm}[拉高超限弃追]")
                continue

            ask1_p = float(q.get("ask1") or 0.0)
            eff_buy_p = round((ask1_p if ask1_p > 0 else live_p) * 1.001, 2)
            acc_cur = pb.get_account_summary()
            avail_cash = float(acc_cur.get("cash") or 0.0)
            need_cash = eff_buy_p * o_qty * 1.0015
            adj_qty = o_qty
            if need_cash > avail_cash:
                # 若因微幅上涨导致尾款差几十~几百元，优先小额赎回1手短融ETF或自适应缩减100股
                short_c = need_cash - avail_cash
                for p_b in pb.get_positions():
                    if pb.is_bond_cash_etf(p_b["code"]) and int(p_b.get("avail_qty") or 0) >= 100 and short_c > 10.0:
                        lp_b = max(0.01, float(p_b.get("last_price") or 100.0))
                        red_lots = max(1, int(short_c // (lp_b * 100.0)) + 1)
                        red_q = min(int(p_b["avail_qty"]), red_lots * 100)
                        if pb.place_order(code=p_b["code"], direction="SELL", order_price=0.0, order_qty=red_q, order_type="MARKET", reason="14:48补单微调赎回").get("ok"):
                            avail_cash = float(pb.get_account_summary().get("cash") or 0.0)
                            break
                if eff_buy_p * adj_qty * 1.0015 > avail_cash:
                    adj_qty = int((avail_cash * 0.997) // (eff_buy_p * 100.0)) * 100
            if adj_qty < 100:
                aborted_logs.append(f"{code} {nm}[现金不足略过]")
                continue

            r_nb = pb.place_order(
                code=code,
                direction="BUY",
                order_price=eff_buy_p,
                order_qty=adj_qty,
                order_type="LIMIT",
                stop_loss=float(sl_p or 0.0),
                take_profit=float(tp_p or 0.0),
                reason="AI尾盘14:48稳健补单",
                name=nm,
                horizon=hz,
            )
            if r_nb.get("ok"):
                swept_logs.append(f"{code} {nm}({adj_qty}股@{eff_buy_p:.2f})")

    total_new_fills = passive_filled_cnt + len(swept_logs)
    if total_new_fills > 0 and hz >= 60:
        with _AP_LOCK, db.get_conn() as conn_tr:
            conn_tr.execute(
                "UPDATE autopilot_state SET last_tranche_date=?, open_mature_slot=0, updated_at=? WHERE id=1",
                (today_s, _now_str()),
            )

    _set_stage_flag("等待14:54现金归集", col_flag="done_tail_followup", add_buys=len(swept_logs))
    if pend_rows or passive_filled_cnt > 0:
        parts = []
        if passive_filled_cnt > 0:
            parts.append(f"买一被动自然吃单 {passive_filled_cnt} 笔(零冲击省滑点)")
        if swept_logs:
            parts.append(f"14:48形态稳健补单成交 {len(swept_logs)} 笔({', '.join(swept_logs[:5])})")
        if aborted_logs:
            parts.append(f"破VWAP/超限撤单保护 {len(aborted_logs)} 笔({', '.join(aborted_logs[:5])})")
        msg = "【14:48 尾盘低吸复核补单】 " + " | ".join(parts)
        add_autopilot_log("14:48 低吸复核", msg, tone="bull" if total_new_fills > 0 else "warn", ai_tokens=0)
        return {"ok": True, "msg": msg, "swept": swept_logs, "aborted": aborted_logs, "passive_filled": passive_filled_cnt}
    return {"ok": True, "msg": "", "swept": [], "aborted": [], "passive_filled": 0}


def run_stage_cash_sweep(force: bool = False) -> dict:
    """
    Stage 4 (14:54 尾盘闲置资金泊入 T+0 债券 ETF，0 Token)：
    将买完股票后剩余的闲置现金（保留 3% 机动金）自动买入 511360 短融 ETF 吃隔夜票息。
    """
    if not _try_claim_stage_lock("done_cash_sweep", force=force):
        return {"skipped": True, "msg": "今日尾盘现金归集已执行或正由另一进程执行"}
    st_ap = get_autopilot_status(log_limit=1)

    if not st_ap["auto_bond_sweep"]:
        _set_stage_flag("等待15:02收盘复盘", col_flag="done_cash_sweep")
        return {"skipped": True, "msg": "未开启闲置现金泊入债券ETF"}

    b_code = st_ap["bond_etf_code"] or "511360"
    res = pb.portfolio_attribution_and_sweep(
        action="sweep_idle_to_bond_etf",
        bond_etf_code=b_code,
        reserve_cash_pct=3.0,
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

    cancelled_eod = pb.cancel_expired_intraday_orders() if not force else []
    rep = pb.portfolio_attribution_and_sweep(action="report")
    nav_snap = pb.record_daily_nav_snapshot()
    ab_rep = pb.get_ab_attribution_report(horizon=0, refresh_live=True)
    acc = rep["account"]
    sec_exp = rep["sector_exposure_pct"]
    sec_str = " / ".join(f"{k}:{v:.1f}%" for k, v in list(sec_exp.items())[:5]) or "空仓"
    exp_note = f" | 收盘自动撤除日内未成交单{len(cancelled_eod)}笔" if cancelled_eod else ""

    msg = (
        f"【15:02 收盘值守日报】 总资产: {acc['total_asset']:,.2f}元 (累计 {acc['total_ret_pct']:+.2f}% | 今日 {acc.get('daily_ret_pct', 0.0):+.2f}% | 超额HS300 {nav_snap.get('excess_vs_hs300_pct', 0.0):+.2f}%) | "
        f"总仓位: {acc['pos_ratio_pct']:.1f}% ({acc['n_positions']}只) | 分布: [{sec_str}]{exp_note} | "
        f"今日累计消耗 AI 仅 {st_ap['ai_tokens_today']} Tokens"
    )
    _set_stage_flag("等待15:40盘后Tushare官方同步", col_flag="done_close_review")
    add_autopilot_log("15:02 收盘日报", msg, tone="bull" if acc["total_ret_pct"] >= 0 else "info", ai_tokens=0)
    return {"ok": True, "msg": msg, "report": rep, "nav_history": nav_snap, "ab_attribution": ab_rep}


def run_stage_postclose_tushare_sync(force: bool = False) -> dict:
    """
    Stage 6 (15:40 盘后 Tushare Pro 5000积分官方结算全量增量同步 · 0 Token)：
      - 自动拉取今日官方 daily + adj_factor + daily_basic + 8大指数 + ETF 含息前复权；
      - 自动侦测除权除息 -> 等比缩放历史 K 线并校准模拟盘持仓 avg_cost；
      - 同步最新 Tushare 排雷日历并刷新 v5_core_state.json 最新截面打分与硬排雷预警。
    """
    if not _try_claim_stage_lock("done_postclose_sync", force=force):
        return {"skipped": True, "msg": "今日盘后 Tushare 结算同步已完成或正在执行"}
    from app.data import tushare_source as _ts
    from app.strategy import v5_core

    if not _ts.is_tushare_configured():
        _set_stage_flag("今日值守已完成 (DONE)", col_flag="done_postclose_sync")
        return {"skipped": True, "msg": "未配置 TUSHARE_TOKEN，跳过盘后官方结算同步"}

    is_mon = datetime.date.today().weekday() == 0
    res = _ts.sync_daily_incremental_ts(refresh_meta=is_mon, include_today_force=force)
    rc_n = 0
    try:
        rc_n = _ts.sync_risk_calendar_ts()
    except Exception:
        pass

    pos_list = pb.get_positions()
    held_stocks = [
        str(p["code"]).zfill(6)
        for p in pos_list
        if int(p.get("total_qty") or 0) > 0 and (not pb.is_etf_code(p["code"]))
    ]
    v5_plan = v5_core.compute_v5_rebalance_plan(held_stocks, config=v5_core.DEFAULT_V5_MONTHLY)
    v5_cs = v5_core.score_v5_cross_section(config=v5_core.DEFAULT_V5_MONTHLY)

    st_json = v5_core.load_v5_state() or {}
    st_json["asof"] = v5_cs["asof"]
    st_json["last_daily_sync"] = _now_str()
    st_json["live_eligible_count"] = v5_cs["eligible_count"]
    st_json["live_target_top30"] = v5_cs["target_portfolio"]
    st_json["current_paper_audit"] = v5_plan["summary"]
    st_json["hard_exit_alerts"] = v5_plan["sell_hard"]
    v5_core.save_v5_state(st_json)

    synced = res.get("synced_dates") or []
    ex_n = sum(int(d.get("ex_div_rescaled") or 0) for d in (res.get("day_stats") or []))
    cal_n = sum(int(d.get("paper_calibrated") or 0) for d in (res.get("day_stats") or []))
    msg = (
        f"【15:40 盘后Tushare官方结算】 补齐交易日={synced or ['已最新']} (最新={res.get('new_max_date')}) | "
        f"除权缩放 {ex_n} 股 / 持仓成本校准 {cal_n} 只 | 排雷日历 {rc_n} 条 | "
        f"V5硬排雷预警 {len(v5_plan.get('sell_hard') or [])} 只 ({res.get('elapsed_sec', 0)}s)"
    )
    _set_stage_flag("今日值守已完成 (DONE)", col_flag="done_postclose_sync")
    add_autopilot_log("15:40 Tushare结算", msg, tone="warn" if v5_plan.get("sell_hard") else "bull", ai_tokens=0)
    return {"ok": True, "msg": msg, "sync_result": res, "hard_exit_alerts": v5_plan.get("sell_hard")}


_INAPP_SYNC_LOCK = threading.Lock()
_LAST_CATCHUP_CHECK_TS = 0.0
_LAST_CORP_SETTLE_DATE = ""


def check_and_run_inapp_tushare_sync(now_dt: Optional[datetime.datetime] = None) -> list[str]:
    """
    软件内置独立后台 Tushare 自动同步引擎（完全不依赖 Windows 计划任务，且与自动买卖开关 enabled 解耦）：
      1) 每个交易日 09:15 后（或软件首次启动）：优先结算当日除权现金红利与送转股（严格幂等），杜绝除权日盘中假回撤；
      2) 交易日 >= 15:40：若今日尚未完成官方盘后结算同步 (done_postclose_sync=0)，自动执行 Stage 6 全市场增量+除权+成本校准；
      3) 软件启动 / 漏跑补缺：任何时段检测到本地库落后于最新已收盘交易日（如前几天没开软件），自动静默补齐全部缺失交易日，
         且绝不误锁当日尚未到达的 15:40 盘后结算标记！
    """
    global _LAST_CATCHUP_CHECK_TS, _LAST_CORP_SETTLE_DATE
    if not _INAPP_SYNC_LOCK.acquire(blocking=False):
        return []
    try:
        from app.data import tushare_source as _ts
        from app.strategy import v5_core

        if not _ts.is_tushare_configured():
            return []

        now_dt = now_dt or datetime.datetime.now()
        today_iso = now_dt.strftime("%Y-%m-%d")
        sess = pb.get_trading_session_state(now_dt)
        hm = now_dt.hour * 100 + now_dt.minute
        st = get_autopilot_status(log_limit=1)
        out_msgs: list[str] = []

        # 分支 0：开盘前 / 盘中每日一次自动检查当日除权日分红派息与送转股（幂等，防止除权日盘中净值假跳水）
        if sess.get("is_trading_day") and hm >= 915 and _LAST_CORP_SETTLE_DATE != today_iso:
            _LAST_CORP_SETTLE_DATE = today_iso
            try:
                corp_pre = _ts.settle_paper_corporate_actions_standalone(asof_date=today_iso)
                if int(corp_pre.get("settled_count") or 0) > 0:
                    out_msgs.append(
                        f"【早盘除权到账】结算 {corp_pre['settled_count']} 只分红/送转，现金+{corp_pre['total_cash_credited']:,.2f}元 / 股数+{corp_pre['total_shares_added']}股"
                    )
            except Exception:
                pass

        # 分支 1：交易日 >= 15:40 的正式盘后官方结算同步（每日一次，受原子 CAS 锁保护）
        if sess.get("is_trading_day") and hm >= 1540 and not st.get("done_postclose_sync"):
            r6 = run_stage_postclose_tushare_sync(force=False)
            if r6.get("ok") and r6.get("msg"):
                out_msgs.append(str(r6["msg"]))
            return out_msgs

        # 分支 2：启动自动补缺（每 5 分钟最多探测一次，极速 SQLite <1ms；有缺失已收盘交易日才触发同步）
        now_m = time.monotonic()
        if _LAST_CATCHUP_CHECK_TS > 0 and (now_m - _LAST_CATCHUP_CHECK_TS) < 300.0:
            return out_msgs
        _LAST_CATCHUP_CHECK_TS = now_m

        missing = _ts.get_missing_closed_trading_days(include_today_force=False)
        if not missing:
            return out_msgs

        res = _ts.sync_daily_incremental_ts(refresh_meta=(now_dt.weekday() == 0))
        if not res.get("ok"):
            return out_msgs
        try:
            _ts.sync_risk_calendar_ts()
        except Exception:
            pass

        pos_list = pb.get_positions()
        held_stocks = [
            str(p["code"]).zfill(6)
            for p in pos_list
            if int(p.get("total_qty") or 0) > 0 and (not pb.is_etf_code(p["code"]))
        ]
        v5_plan = v5_core.compute_v5_rebalance_plan(held_stocks, config=v5_core.DEFAULT_V5_MONTHLY)
        v5_cs = v5_core.score_v5_cross_section(config=v5_core.DEFAULT_V5_MONTHLY)
        st_json = v5_core.load_v5_state() or {}
        st_json["asof"] = v5_cs["asof"]
        st_json["last_daily_sync"] = _now_str()
        st_json["live_eligible_count"] = v5_cs["eligible_count"]
        st_json["live_target_top30"] = v5_cs["target_portfolio"]
        st_json["current_paper_audit"] = v5_plan["summary"]
        st_json["hard_exit_alerts"] = v5_plan["sell_hard"]
        v5_core.save_v5_state(st_json)

        synced = res.get("synced_dates") or []
        ex_n = sum(int(d.get("ex_div_rescaled") or 0) for d in (res.get("day_stats") or []))
        cal_n = sum(int(d.get("paper_calibrated") or 0) for d in (res.get("day_stats") or []))
        msg = (
            f"【软件内置自动补缺】 Tushare 补齐缺失交易日 {synced} (最新={res.get('new_max_date')}) | "
            f"除权缩放 {ex_n} 股 / 持仓成本校准 {cal_n} 只 | V5硬排雷预警 {len(v5_plan.get('sell_hard') or [])} 只"
        )
        add_autopilot_log("自动数据补缺", msg, tone="warn" if v5_plan.get("sell_hard") else "bull", ai_tokens=0)
        out_msgs.append(msg)
        return out_msgs
    except Exception:
        return []
    finally:
        _INAPP_SYNC_LOCK.release()


def check_and_step_autopilot(now_dt: Optional[datetime.datetime] = None) -> list[str]:
    """
    由后台守护循环每 5 秒调用一次（平时 0 Token）：
    采用官方 Tushare trade_cal 判断开市日（自动过滤春节/国庆等法定节假日），
    按真实盘中时钟自动推进全天闭环（默认 V5_CORE 机构低换手模式 + 15:40 Tushare 官方盘后结算同步）：
      - 09:30 ~ 14:59 且未执行过 Stage 1   -> 早盘 Tushare 补齐 + V5 硬排雷巡检
      - 12:55 ~ 13:15 且未执行过 Stage 2b  -> 午间突发公告巡检
      - 09:30 ~ 15:00                      -> 盘中 0-Token 实时五档估值守护
      - 14:35 ~ 14:55 且未执行过 Stage 3a  -> 尾盘 V5 月度阶梯换仓 / 静默守仓
      - 14:54 ~ 14:59 且未执行过 Stage 4   -> 闲置现金泊入 511360 债券现金垫
      - >= 15:01 且未执行过 Stage 5        -> 收盘净值归因复盘日报
      - >= 15:40 且未执行过 Stage 6        -> 盘后 Tushare Pro 官方全市场日线/估值/除权同步
    """
    st = get_autopilot_status(log_limit=1)
    if not st["enabled"]:
        return []

    now_dt = now_dt or datetime.datetime.now()
    sess = pb.get_trading_session_state(now_dt)
    if not sess.get("is_trading_day"):
        return []
    hm = now_dt.hour * 100 + now_dt.minute
    is_v5 = str(st.get("strategy_mode") or "V5_CORE").upper() == "V5_CORE"
    triggered_msgs = []

    if 920 <= hm <= 1459 and not st["done_premarket"]:
        r1 = run_stage_premarket(force=False)
        if r1.get("msg"):
            triggered_msgs.append(r1["msg"])

    if 1255 <= hm <= 1315 and not st.get("done_midday_radar"):
        r2b = run_stage_midday_radar(force=False)
        if r2b.get("msg"):
            triggered_msgs.append(r2b["msg"])

    if 930 <= hm <= 1500:
        g_res = run_stage_intraday_guard()
        if g_res.get("regime_shift_msg"):
            triggered_msgs.append(g_res["regime_shift_msg"])

    if 1435 <= hm <= 1455 and not st["done_tail_buy"]:
        r3 = run_stage_tail_selection(force=False)
        if r3.get("msg"):
            triggered_msgs.append(r3["msg"])
        st = get_autopilot_status(log_limit=1)

    if (not is_v5) and 1448 <= hm <= 1455 and st["done_tail_buy"] and not st.get("done_tail_followup"):
        r3b = run_stage_tail_followup(force=False)
        if r3b.get("msg"):
            triggered_msgs.append(r3b["msg"])
        st = get_autopilot_status(log_limit=1)

    if 1454 <= hm <= 1459 and not st["done_cash_sweep"] and (is_v5 or hm >= 1456 or st.get("done_tail_followup") or not st["done_tail_buy"]):
        r4 = run_stage_cash_sweep(force=False)
        if r4.get("msg"):
            triggered_msgs.append(r4["msg"])

    if hm >= 1501 and not st["done_close_review"]:
        r5 = run_stage_close_review(force=False)
        if r5.get("msg"):
            triggered_msgs.append(r5["msg"])

    if hm >= 1540 and not st.get("done_postclose_sync"):
        r6 = run_stage_postclose_tushare_sync(force=False)
        if r6.get("msg"):
            triggered_msgs.append(r6["msg"])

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
        # Case 8: 10日短波段盘中动态转灯 (早盘黄灯 -> 午后普跌跳水转红灯) 自动锁死尾盘买股
        # ======================================================================
        with db.get_conn() as conn:
            conn.execute(
                "UPDATE paper_account SET init_capital=1000000, day_start_date=?, day_start_asset=1000000, cash=1000000, frozen_cash=0 WHERE id=1",
                (_today_str(),),
            )
        configure_autopilot(enabled=True, horizon=10, daily_loss_limit_pct=2.0, reset_today_flags=True)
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

        # ======================================================================
        # Case 17: V4.0 60日液态双因子平稳低吸过审 + 511110 自动迁出至 511360 短融ETF
        # ======================================================================
        v4_cands = [
            {
                "code": "601916", "name": "浙商银行", "close": 3.00, "signal_max_buy": 3.08,
                "stop_loss": 2.65, "take_profit": 4.20, "p_tb_calibrated": 0.52, "sc_blend": 0.042, "veto": False,
            }
        ]
        pb.fetch_quotes_batch = lambda codes, sync_kline=False: {
            "601916": {
                "code": "601916", "name": "浙商银行", "price": 2.95, "open": 2.99, "prev_close": 3.00,
                "high": 3.00, "low": 2.94, "vwap": 2.97, "chg_pct": -1.67,
                "volume": 35000000, "amount": 104000000, "big_net_pct": -1.5, "active_buy_imb_pct": -2.0,
            },
            "511110": {"code": "511110", "name": "公司债ETF易方达", "price": 101.10, "prev_close": 101.10, "is_live": True},
            "511360": {"code": "511360", "name": "短融ETF海富通", "price": 114.18, "prev_close": 114.17, "is_live": True},
        }
        pb.fetch_quote_fast = lambda code, sync_kline=False: {
            "code": str(code).zfill(6),
            "name": "短融ETF海富通" if str(code).zfill(6) == "511360" else "公司债ETF易方达",
            "price": 114.18 if str(code).zfill(6) == "511360" else 101.10,
            "prev_close": 114.17 if str(code).zfill(6) == "511360" else 101.10,
            "is_live": True,
        }
        plan_v4 = pb.build_one_click_plan(candidate_rows=v4_cands, horizon=60, max_buy_count=5, per_stock_pct=3.5, allow_pool_expansion=False)
        with db.get_conn() as conn:
            conn.execute("DELETE FROM paper_positions")
            conn.execute("UPDATE paper_account SET cash=50000, frozen_cash=0 WHERE id=1")
            conn.execute(
                """
                INSERT INTO paper_positions
                    (code, name, asset_type, total_qty, avail_qty, locked_today_qty, sell_frozen_qty,
                     avg_cost, last_price, stop_loss, take_profit, high_since_buy, entry_date, note, horizon, updated_at)
                VALUES ('511110', '公司债ETF易方达', 'etf', 1000, 1000, 0, 0, 101.20, 101.10, 0, 0, 101.80, '2026-10-30', '旧债基', 10, ?)
                """,
                (_now_str(),),
            )
        swp_v4 = pb.portfolio_attribution_and_sweep(action="sweep_idle_to_bond_etf", bond_etf_code="511360", reserve_cash_pct=10.0)
        pos_after_swp = {p["code"]: p for p in pb.get_positions()}
        c17_pass = (
            len(plan_v4.get("buy_plan") or []) == 1
            and int((plan_v4["buy_plan"][0]).get("horizon") or 0) == 60
            and ("511360" in pos_after_swp)
            and ("511110" not in pos_after_swp)
        )
        results.append({
            "id": "CASE_17_V4_60D_LIQUID_AND_511360_SWEEP",
            "title": "V4.0 60日液态双因子平稳低吸过审 + 旧511110平滑迁出至511360短融ETF",
            "passed": c17_pass,
            "detail": f"60日回踩买单数={len(plan_v4.get('buy_plan') or [])} | 泊车迁移后持仓={list(pos_after_swp.keys())}",
        })

        # ======================================================================
        # Case 18: 全链路防坑核验（现金ETF免疫误杀 + 买一卖一价差可成交限价 + 60日满期轮动 + 90%总敞口通行）
        # ======================================================================
        pb.get_trading_session_state = lambda dt=None: {
            "phase": "CONTINUOUS_PM", "phase_cn": "下午连续竞价", "is_trading_day": True, "can_match_live": True
        }
        with db.get_conn() as conn:
            conn.execute("DELETE FROM paper_positions")
            conn.execute("DELETE FROM paper_orders")
            conn.execute("UPDATE paper_account SET init_capital=1000000, cash=140000, frozen_cash=0 WHERE id=1")
            # 1) 插入短融 ETF (模拟现价略低于成本 4 个 tick，验证绝不会被 build_one_click_plan 误判为破位股清退！)
            # 2) 插入一只已持满 >60 交易日的旧槽位股票 (2026-07-01 建仓，且不在当前前25主选池 -> 验证自动识别为满期轮动调出！)
            # 3) 插入另一只占比 84% 的既有持仓，验证新买 4% (合计 88% > 旧85%硬上限) 能正常成交且不被卡在 bid1！
            conn.execute(
                """
                INSERT INTO paper_positions
                    (code, name, asset_type, total_qty, avail_qty, locked_today_qty, sell_frozen_qty,
                     avg_cost, last_price, stop_loss, take_profit, high_since_buy, entry_date, note, horizon, updated_at)
                VALUES
                    ('511360', '短融ETF海富通', 'etf', 200, 200, 0, 0, 114.25, 114.15, 0, 0, 114.25, '2026-07-01', '现金ETF', 60, ?),
                    ('600009', '上海机场', 'stock', 1000, 1000, 0, 0, 32.00, 32.50, 27.00, 45.00, 33.00, '2026-07-01', '60日旧槽', 60, ?),
                    ('600519', '贵州茅台', 'stock', 500, 500, 0, 0, 1620.00, 1620.00, 1400.00, 2100.00, 1630.00, '2026-11-02', '底仓', 60, ?)
                """,
                (_now_str(), _now_str(), _now_str()),
            )
        spread_cand = [{
            "code": "601098", "name": "中南传媒", "close": 11.50, "signal_max_buy": 11.75,
            "stop_loss": 9.95, "take_profit": 16.50, "p_tb_calibrated": 0.52, "sc_blend": 0.035, "veto": False,
        }]
        # 模拟真实盘口价差：最新成交打在买一 (price = bid1 = 11.50 < ask1 = 11.52)
        q_map_18 = {
            "511360": {"code": "511360", "name": "短融ETF海富通", "price": 114.15, "prev_close": 114.20, "open": 114.18, "high": 114.20, "low": 114.14, "bid1": 114.15, "ask1": 114.16, "is_live": True},
            "600009": {"code": "600009", "name": "上海机场", "price": 32.50, "prev_close": 32.40, "open": 32.40, "high": 32.60, "low": 32.30, "bid1": 32.49, "ask1": 32.50, "is_live": True},
            "600519": {"code": "600519", "name": "贵州茅台", "price": 1620.00, "prev_close": 1615.00, "open": 1615.00, "high": 1625.00, "low": 1610.00, "bid1": 1619.00, "ask1": 1620.00, "is_live": True},
            "601098": {
                "code": "601098", "name": "中南传媒", "price": 11.50, "prev_close": 11.48,
                "open": 11.48, "high": 11.55, "low": 11.45, "vwap": 11.50, "chg_pct": 0.17,
                "bid1": 11.50, "ask1": 11.52,
                "bids": [{"level": 1, "price": 11.50, "vol_lots": 80}],
                "asks": [{"level": 1, "price": 11.52, "vol_lots": 90}],
                "volume": 9000000, "amount": 103500000, "big_net_pct": 2.0, "active_buy_imb_pct": 3.0, "is_live": True,
            },
        }
        pb.fetch_quotes_batch = lambda codes, sync_kline=False: {k: v for k, v in q_map_18.items() if k in set(codes)}
        pb.fetch_quote_fast = lambda code, sync_kline=False: q_map_18.get(str(code).zfill(6), q_map_18["601098"])
        plan_18 = pb.build_one_click_plan(
            candidate_rows=spread_cand, horizon=60, max_buy_count=5, per_stock_pct=3.5,
            strict_regime_gate=False, regime_pos_cap_pct=92.0, allow_pool_expansion=False,
        )
        sell_codes_18 = {s["code"] for s in (plan_18.get("sell_plan") or [])}
        buy_18 = (plan_18.get("buy_plan") or [None])[0]
        r_fill_18 = (
            pb.place_order(
                buy_18["code"], "BUY", float(buy_18["order_price"]), int(buy_18["order_qty"]),
                order_type="LIMIT", stop_loss=buy_18["stop_loss"], take_profit=buy_18["take_profit"],
                horizon=60, max_total_stock_pct=93.0,
            )
            if buy_18 else {}
        )
        c18_pass = (
            ("511360" not in sell_codes_18)
            and ("600009" in sell_codes_18)
            and (buy_18 is not None and float(buy_18["order_price"]) >= 11.52)
            and (r_fill_18.get("status") == "FILLED")
        )
        results.append({
            "id": "CASE_18_FULL_LINK_V4_SAFEGUARDS",
            "title": "现金ETF免清退 + 跨买一卖一价差即时成交 + 60日满期调出 + 88%高仓位通行",
            "passed": c18_pass,
            "detail": f"卖出计划={sorted(sell_codes_18)}(不含511360) | 挂买价={buy_18['order_price'] if buy_18 else 0}>=卖一11.52 | 88%敞口成交状态={r_fill_18.get('status')}",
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


def upgrade_autopilot_to_v4(enable_autopilot: bool = True) -> dict:
    """
    无损迁移 autopilot_state 至 V4.0『60日液态双因子慢轮动 + 511360短融ETF』默认参数，
    100% 完整保留原有的模拟盘账户余额、持仓、成交流水、净值曲线与 A/B 对照记录。
    """
    st = configure_autopilot(
        enabled=enable_autopilot,
        horizon=60,
        max_total_pos_pct=90.0,
        per_stock_pct=2.2,
        max_daily_buys=14,
        daily_loss_limit_pct=2.5,
        auto_bond_sweep=True,
        bond_etf_code="511360",
        stock_query="",
        reset_today_flags=False,
    )
    add_autopilot_log(
        "升级V4.0核心",
        "[√] 已无损切换至 V4.0『60日液态低估低波双因子核心』：3槽20交易日慢轮动(每槽14只×2.2%) | 成交>=5000万 | PIT ROE>3% | 泊车升级为511360短融ETF",
        tone="bull",
    )
    return st

