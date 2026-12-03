"""
UI 层 - 全真模拟实盘交易中心 & 快捷下单弹窗 (Paper Trading Desk & Quick Order Modal)
====================================================================================
提供与真实券商客户端 (中信证券信e投 / 迅投 QMT) 一致的交易体验：
  1. 顶部 6 格账户资金 HUD 看板：总资产、可用现金、持仓市值(仓位%)、浮动盈亏、已实现盈亏、总收益率%；
  2. 委托下单台：代码自动询价(显示买一/卖一/涨跌停价)、限价/市价切换、1/4仓~全仓及AI建议仓位快捷键、预设ATR止损止盈；
  3. 三大实盘表：
     - 当前持仓表 (支持一键平仓、加仓、点代码看K线买卖点、T+1锁仓/可卖状态显示)
     - 今日/历史委托挂单表 (待成交挂单支持一键『撤单』，盘中触价自动成交)
     - 历史成交与交割单流水 (记录每一笔买入B/卖出S的价格、税费与实现盈亏)
  4. 全局快捷下单弹窗 `open_quick_order(code, direction, ...)`：
     在作战台、K线页、ETF中心任意位置点『买入/卖出』均可秒开下单窗并自动回填量化参数。
"""
from __future__ import annotations

import math
import threading
import time
from typing import Callable, Optional

import dearpygui.dearpygui as dpg

from app.trade import paper_broker as pb
from app.trade import autopilot as ap
from app.ui import ui_icons

RED = (235, 70, 70, 255)
GREEN = (50, 200, 115, 255)
GOLD = (255, 210, 110, 255)
BLUE = (130, 195, 255, 255)
GRAY = (160, 165, 175, 255)

_ON_PICK_CODE: Optional[Callable] = None
_ON_TRADE_CHANGED: Optional[Callable] = None
_POST_UI: Optional[Callable] = None
_GET_QUANT_INFO: Optional[Callable] = None

_POLL_RUNNING = False
_POLL_THREAD: Optional[threading.Thread] = None
_AUTO_POLL_ENABLED: bool = True
_IS_PAPER_TAB_ACTIVE: bool = True
_ANA_CUR_PARAMS: tuple[str, int, int] = ("paper_account", 2026, 11)
_CUR_QUOTE: dict = {}
_CUR_OC_PLAN: list[dict] = []
_POS_SORT_KEY: Optional[str] = None
_POS_SORT_ASC: bool = False
_POS_SKIP_SORT_ONCE: bool = False
_POS_RENDERED_ORDER: tuple[str, ...] = ()
_POS_ROW_REFS: dict[str, dict] = {}
_SUBTABLE_SIGS: dict[str, object] = {}
_PENDING_SHOW_REFRESH: bool = False

# (列标题, 排序字段名, 宽度权重或固定像素, 是否固定宽度)
_POS_COL_SPECS: list[tuple[str, Optional[str], float, bool]] = [
    ("代码", "code", 0.62, False),
    ("名称", None, 0.78, False),
    ("持仓总数", "total_qty", 0.66, False),
    ("今日可卖(T+1)", "avail_qty", 0.84, False),
    ("成本均价", "avg_cost", 0.64, False),
    ("最新现价", "last_price", 0.64, False),
    ("持仓市值", "market_value", 0.80, False),
    ("浮动盈亏(元)", "unrealized_pnl", 0.80, False),
    ("盈亏比例%", "pnl_pct", 0.72, False),
    ("今日盈亏%", "today_pnl_pct", 0.74, False),
    ("止损线", "stop_loss", 0.60, False),
    ("目标止盈", "take_profit", 0.64, False),
    ("建仓日/策略备注", "entry_date", 1.32, False),
    ("快捷操作", None, 148.0, True),
]


def _on_pos_table_sort(sender, app_data):
    global _POS_SORT_KEY, _POS_SORT_ASC, _POS_SKIP_SORT_ONCE
    if _POS_SKIP_SORT_ONCE or not app_data:
        _POS_SKIP_SORT_ONCE = False
        return
    col_id = app_data[0][0]
    if not dpg.does_item_exist(col_id):
        return
    ud = dpg.get_item_user_data(col_id)
    if not ud or not ud[1]:
        return
    _, s_key = ud
    if _POS_SORT_KEY == s_key:
        _POS_SORT_ASC = not _POS_SORT_ASC
    else:
        _POS_SORT_KEY = s_key
        _POS_SORT_ASC = (s_key in ("code", "entry_date"))
    refresh_ui()


def _dispatch_ui(fn):
    if _POST_UI is not None:
        _POST_UI(fn)
    else:
        fn()


def mount(
    on_pick_code: Optional[Callable] = None,
    on_trade_changed: Optional[Callable] = None,
    post_ui: Optional[Callable] = None,
    get_quant_info: Optional[Callable] = None,
    section_heights: Optional[dict] = None,
    add_drag_handle: Optional[Callable] = None,
    on_reset_layout: Optional[Callable] = None,
):
    """在主界面『模拟实盘交易』标签页内挂载完整模拟交易工作台。"""
    global _ON_PICK_CODE, _ON_TRADE_CHANGED, _POST_UI, _GET_QUANT_INFO
    _ON_PICK_CODE = on_pick_code
    _ON_TRADE_CHANGED = on_trade_changed
    _POST_UI = post_ui
    _GET_QUANT_INFO = get_quant_info
    sh = section_heights if isinstance(section_heights, dict) else {}

    acc = pb.get_account_summary()

    # ---- 1. 顶栏：操作控制与模式说明 ----
    with dpg.group(horizontal=True):
        ui_icons.add_icon("bank", size=18)
        dpg.add_text("交易通道:", color=GOLD)
        dpg.add_text("[全真模拟撮合引擎 · A股T+1 / 债券ETF T+0 · 真实印花税与佣金]", color=(140, 220, 175))
        ui_icons.add_icon("bolt", size=18)
        dpg.add_button(
            label="★ 一键按系统建议买卖", width=156, height=26,
            callback=lambda: open_one_click_modal(),
        )
        ui_icons.add_icon("refresh", size=18)
        dpg.add_button(
            label="刷新行情 & 撮合挂单", width=148, height=26,
            callback=lambda: trigger_poll_and_refresh(manual=True),
        )
        dpg.add_checkbox(
            label="盘中自动盯盘撮合(每5秒)", tag="pt_auto_poll_cb",
            default_value=True, callback=_on_toggle_auto_poll,
        )
        dpg.add_checkbox(
            label="触及止损/止盈线自动平仓", tag="pt_auto_sltp_cb",
            default_value=bool(acc.get("auto_sl_tp", True)),
            callback=lambda s, a: pb.set_auto_sl_tp(bool(a)),
        )
        dpg.add_button(
            label="模拟跨日解锁T+1", width=132, height=26,
            callback=_on_unlock_t1,
        )
        dpg.add_text(" 初始本金:")
        dpg.add_combo(
            ["50万", "100万", "300万", "500万"],
            default_value="100万" if abs(acc["init_capital"] - 1e6) < 1 else (
                "300万" if abs(acc["init_capital"] - 3e6) < 1 else f"{acc['init_capital']/1e4:.0f}万"
            ),
            width=78, tag="pt_init_cap_combo",
        )
        dpg.add_button(
            label="重置账户", width=72, height=26,
            callback=_on_reset_account,
        )

    ap_st = ap.get_autopilot_status(log_limit=1)
    with dpg.group(horizontal=True):
        ui_icons.add_icon("ai", size=18)
        dpg.add_checkbox(
            label="开启全天AI自动值守(09:28~15:02)",
            tag="pt_ap_enable_cb",
            default_value=bool(ap_st.get("enabled", False)),
            callback=lambda s, a: (ap.configure_autopilot(enabled=bool(a)), refresh_ui()),
        )
        ui_icons.add_icon("bolt", size=18)
        dpg.add_button(
            label="★ 立即演练全天5阶段自动流程",
            tag="pt_ap_run_now_btn",
            width=198, height=24,
            callback=lambda: _on_run_autopilot_now(),
        )
        ui_icons.add_icon("shield", size=18)
        dpg.add_button(
            label="18大实盘验收自检",
            tag="pt_ap_chaos_btn",
            width=134, height=24,
            callback=lambda: _on_run_chaos_selftest(),
        )
        dpg.add_text("", tag="pt_ap_stage_badge", color=(130, 220, 175))

    dpg.add_text(
        "提示：在『今日作战台』『K线页』『基金&ETF中心』点任意标的的【买入/卖出】均可直接带入参数下单；成交后K线图将自动标出 [B买入] / [S卖出] / [持仓成本] / [挂单线]。",
        tag="pt_status_bar", color=GOLD,
    )

    # ---- 2. 账户资金 6 格 HUD 看板 ----
    with dpg.child_window(height=68, border=True):
        with dpg.table(
            header_row=False, policy=dpg.mvTable_SizingStretchProp,
            borders_innerV=True, borders_outerH=False, borders_outerV=False,
        ):
            for _ in range(6):
                dpg.add_table_column()
            with dpg.table_row():
                with dpg.group():
                    dpg.add_text("① 账户总资产 (元)", color=GRAY)
                    dpg.add_text("—", tag="pt_hud_total_asset", color=GOLD)
                with dpg.group():
                    dpg.add_text("② 可用现金 / 挂单冻结", color=GRAY)
                    dpg.add_text("—", tag="pt_hud_cash", color=BLUE)
                with dpg.group():
                    dpg.add_text("③ 持仓总市值 (仓位%)", color=GRAY)
                    dpg.add_text("—", tag="pt_hud_mkt_val", color=(220, 225, 235))
                with dpg.group():
                    dpg.add_text("④ 当前持仓浮动盈亏", color=GRAY)
                    dpg.add_text("—", tag="pt_hud_unreal_pnl")
                with dpg.group():
                    dpg.add_text("⑤ 累计已实现平仓净利", color=GRAY)
                    dpg.add_text("—", tag="pt_hud_real_pnl")
                with dpg.group():
                    dpg.add_text("⑥ 账户总盈亏 (总收益率)", color=GRAY)
                    dpg.add_text("—", tag="pt_hud_total_ret")

    # ---- 3. 实时五档盘口监控与安全下单入口 (价格/股数/半仓全仓/确认下单全部收敛至二级弹窗，彻底杜绝主页误触！) ----
    with dpg.child_window(height=68, border=True):
        with dpg.group(horizontal=True):
            ui_icons.add_icon("target", size=18)
            dpg.add_text("五档盘口监控", color=(130, 210, 255))
            dpg.add_text(" 代码:")
            dpg.add_input_text(
                tag="pt_in_code", width=85, hint="6位代码",
                on_enter=True, callback=lambda s, a: load_symbol_into_ticket(a),
            )
            dpg.add_button(
                label="实时询价", width=78, height=24,
                callback=lambda: load_symbol_into_ticket(dpg.get_value("pt_in_code")),
            )
            ui_icons.add_icon("buy", size=18)
            dpg.add_button(
                label="手动买入 (打开二级委托窗)...", tag="pt_btn_buy",
                width=182, height=24,
                callback=lambda: open_quick_order(
                    dpg.get_value("pt_in_code") or str(_CUR_QUOTE.get("code") or ""),
                    "BUY", reason="手动委托买入",
                ),
            )
            ui_icons.add_icon("sell", size=18)
            dpg.add_button(
                label="手动卖出 (打开二级委托窗)...", tag="pt_btn_sell",
                width=182, height=24,
                callback=lambda: open_quick_order(
                    dpg.get_value("pt_in_code") or str(_CUR_QUOTE.get("code") or ""),
                    "SELL", reason="手动委托卖出",
                ),
            )
            dpg.add_text(
                "点击下方持仓行可看五档盘口；点『手动买入/卖出』弹出二级界面填写价格/数量/半仓全仓，防误触！",
                tag="pt_ticket_quote_lbl", color=GOLD,
            )

        with dpg.group(horizontal=True):
            ui_icons.add_icon("chart_up", size=18)
            dpg.add_text("五档盘口与主力博弈: 暂无数据", tag="pt_orderbook_detail_lbl", color=(155, 215, 255))

    # ---- 4. 持仓表 (支持上下拖拽分隔条自由调整高度 + 点击表头排序 + 实时今日盈亏比例) + 委托挂单/历史成交 Tab ----
    with dpg.group(horizontal=True):
        ui_icons.add_icon("coin", size=18)
        dpg.add_text("当前模拟持仓 (单击代码查看K线买卖点标记 B/S · 上下拖动列表底部横条可调整列表高度)", color=(130, 220, 165))
        dpg.add_text("", tag="pt_pos_today_summary_lbl", color=GOLD)
        if on_reset_layout is not None:
            dpg.add_button(
                label="恢复默认高度", width=88, height=20,
                callback=on_reset_layout,
            )
    with dpg.table(
        tag="pt_pos_table", header_row=True, resizable=True,
        policy=dpg.mvTable_SizingStretchProp,
        height=int(sh.get("pt_pos_table", 285)),
        scrollY=True, freeze_rows=1,
        sortable=True, sort_tristate=False, callback=_on_pos_table_sort,
    ):
        for idx_c, (col_lbl, s_key, col_w, is_fixed) in enumerate(_POS_COL_SPECS):
            if is_fixed:
                dpg.add_table_column(
                    label=col_lbl, tag=f"pt_pos_col_{idx_c}",
                    width_fixed=True, init_width_or_weight=col_w,
                    no_sort=True, user_data=(col_lbl, None),
                )
            else:
                dpg.add_table_column(
                    label=col_lbl, tag=f"pt_pos_col_{idx_c}",
                    width_stretch=True, init_width_or_weight=col_w,
                    no_sort=(s_key is None), user_data=(col_lbl, s_key),
                )
    if add_drag_handle is not None:
        add_drag_handle("pt_pos_table")

    with dpg.tab_bar(tag="pt_bottom_tabs"):
        with dpg.tab(label="委托与挂单记录 (支持撤单与盘中自动撮合)", tag="pt_tab_orders"):
            with dpg.table(
                tag="pt_order_table", header_row=True, resizable=True,
                policy=dpg.mvTable_SizingStretchProp, height=-1, scrollY=True, freeze_rows=1,
            ):
                for col in (
                    "委托号", "委托时间", "代码", "名称", "方向", "类型",
                    "委托价", "委托数量", "成交价", "手续费", "状态", "策略/原因", "操作",
                ):
                    dpg.add_table_column(label=col)

        with dpg.tab(label="历史成交与交割流水 (对应K线 B/S 买卖点)", tag="pt_tab_trades"):
            with dpg.table(
                tag="pt_trade_table", header_row=True, resizable=True,
                policy=dpg.mvTable_SizingStretchProp, height=-1, scrollY=True, freeze_rows=1,
            ):
                for col in (
                    "成交号", "成交时间", "代码", "名称", "买卖标志", "成交均价",
                    "成交数量", "成交金额", "交易规费(佣金+印花税)", "本笔平仓净盈亏", "关联策略/触发原因", "看K线",
                ):
                    dpg.add_table_column(label=col)

        with dpg.tab(label="AI全天自动值守日志 (5阶段状态机 · 零Token浪费)", tag="pt_tab_autopilot"):
            with dpg.table(
                tag="pt_ap_log_table", header_row=True, resizable=True,
                policy=dpg.mvTable_SizingStretchProp, height=-1, scrollY=True, freeze_rows=1,
            ):
                dpg.add_table_column(label="时间", width_fixed=True, init_width_or_weight=135)
                dpg.add_table_column(label="值守阶段", width_fixed=True, init_width_or_weight=125)
                dpg.add_table_column(label="AI消耗Tokens", width_fixed=True, init_width_or_weight=95)
                dpg.add_table_column(label="全自动决策与执行详情", width_stretch=True, init_width_or_weight=1.0)

        with dpg.tab(label="账户分析报告 (收益走势曲线 · 日历图 · 月历图 · 年历图)", tag="pt_tab_analysis"):
            with dpg.group(horizontal=True):
                ui_icons.add_icon("chart_up", size=18)
                dpg.add_text("账本源:", color=GOLD)
                dpg.add_combo(
                    [
                        "当前模拟实盘账户 (自建仓日起)",
                        "60日V4策略全历史复盘 (2021~2026 · 100万映射)",
                        "10日量化策略全历史复盘 (2021~2026 · 100万映射)",
                    ],
                    default_value="当前模拟实盘账户 (自建仓日起)",
                    width=285,
                    tag="pt_ana_src_combo",
                    callback=lambda s, a: _render_account_analysis_panel(),
                )
                dpg.add_text(" 视图:")
                dpg.add_radio_button(
                    ["曲线图", "日历图", "月历图", "年历图"],
                    default_value="曲线图",
                    horizontal=True,
                    tag="pt_ana_view_radio",
                    callback=lambda s, a: _render_account_analysis_panel(),
                )
                dpg.add_text(" 单位:")
                dpg.add_radio_button(
                    ["金额(元)", "收益率(%)"],
                    default_value="金额(元)",
                    horizontal=True,
                    tag="pt_ana_unit_radio",
                    callback=lambda s, a: _render_account_analysis_panel(),
                )
                dpg.add_text(" 日期:")
                dpg.add_button(label="上一月", width=52, height=22, callback=lambda: _step_ana_month(-1))
                dpg.add_combo(
                    ["2021年", "2022年", "2023年", "2024年", "2025年", "2026年"],
                    default_value="2026年",
                    width=72,
                    tag="pt_ana_year_combo",
                    callback=lambda s, a: _render_account_analysis_panel(),
                )
                dpg.add_combo(
                    [f"{m}月" for m in range(1, 13)],
                    default_value="11月",
                    width=58,
                    tag="pt_ana_month_combo",
                    callback=lambda s, a: _render_account_analysis_panel(),
                )
                dpg.add_button(label="下一月", width=52, height=22, callback=lambda: _step_ana_month(1))
                dpg.add_button(label="重置缩放", width=64, height=22, callback=lambda: _render_account_analysis_panel(force_rebuild=True))

            with dpg.table(
                header_row=False, policy=dpg.mvTable_SizingStretchProp,
                borders_innerV=True, height=-1,
            ):
                dpg.add_table_column(init_width_or_weight=0.35)
                dpg.add_table_column(init_width_or_weight=0.65)
                with dpg.table_row():
                    # 左侧：中信证券式『我的收益率 + 我的收益拆解 + 资产变动』汇总面板
                    with dpg.child_window(border=False, tag="pt_ana_left_box"):
                        dpg.add_text("【我的收益率】", color=GOLD)
                        dpg.add_text("—", tag="pt_ana_headline_lbl", color=RED)
                        with dpg.table(header_row=False, policy=dpg.mvTable_SizingStretchProp, borders_innerH=True):
                            dpg.add_table_column(init_width_or_weight=0.52)
                            dpg.add_table_column(init_width_or_weight=0.48)
                            with dpg.table_row():
                                dpg.add_text("我的收益率", color=GRAY)
                                dpg.add_text("—", tag="pt_ana_my_ret_lbl", color=RED)
                            with dpg.table_row():
                                dpg.add_text("上证指数涨跌幅", color=GRAY)
                                dpg.add_text("—", tag="pt_ana_sh_ret_lbl", color=BLUE)
                            with dpg.table_row():
                                dpg.add_text("沪深300涨跌幅", color=GRAY)
                                dpg.add_text("—", tag="pt_ana_hs300_ret_lbl", color=BLUE)

                        dpg.add_spacer(height=4)
                        dpg.add_text("【我的收益拆解 (单位: 元)】", color=GOLD)
                        with dpg.table(header_row=False, policy=dpg.mvTable_SizingStretchProp, borders_innerH=True):
                            dpg.add_table_column(init_width_or_weight=0.32)
                            dpg.add_table_column(init_width_or_weight=0.36)
                            dpg.add_table_column(init_width_or_weight=0.32)
                            with dpg.table_row():
                                dpg.add_text("股票收益", color=GRAY)
                                dpg.add_progress_bar(default_value=0.5, width=-1, tag="pt_ana_bar_stock")
                                dpg.add_text("—", tag="pt_ana_stock_pnl_lbl")
                            with dpg.table_row():
                                dpg.add_text("理财/债基收益", color=GRAY)
                                dpg.add_progress_bar(default_value=0.5, width=-1, tag="pt_ana_bar_bond")
                                dpg.add_text("—", tag="pt_ana_bond_pnl_lbl")
                            with dpg.table_row():
                                dpg.add_text("账户累计盈亏", color=GRAY)
                                dpg.add_text("期初→期末", color=GRAY)
                                dpg.add_text("—", tag="pt_ana_tot_pnl_lbl")

                        dpg.add_spacer(height=2)
                        dpg.add_text("—", tag="pt_ana_asset_span_lbl", color=GRAY)

                    # 右侧：动态可视化主画布（曲线图 / 日历图 / 月历图 / 年历图）
                    with dpg.child_window(border=False, tag="pt_ana_right_canvas"):
                        pass

        with dpg.tab(label="净值明细 & A/B四组前向归因对照 (验证盘口/AI真实增益)", tag="pt_tab_ab_nav"):
            with dpg.group(horizontal=True):
                ui_icons.add_icon("chart_up", size=18)
                dpg.add_button(
                    label="立即同步今日净值快照 & 结算A/B四组归因",
                    tag="pt_ab_sync_btn",
                    width=270, height=24,
                    callback=lambda: _on_sync_nav_and_ab(),
                )
                dpg.add_text("对比 B:裸量化 vs C:VWAP盘口过审 vs D:被拒对照组 vs E:最终执行组", tag="pt_ab_nav_summary_lbl", color=GOLD)
            with dpg.table(
                header_row=False, policy=dpg.mvTable_SizingStretchProp,
                borders_innerV=True, height=-1,
            ):
                dpg.add_table_column(init_width_or_weight=0.48)
                dpg.add_table_column(init_width_or_weight=0.52)
                with dpg.table_row():
                    with dpg.child_window(border=False):
                        dpg.add_text("① 模拟账户逐日净值 vs 沪深300 vs 股债基准 (paper_nav_history)", color=BLUE)
                        with dpg.table(
                            tag="pt_nav_hist_table", header_row=True, resizable=True,
                            policy=dpg.mvTable_SizingStretchProp, height=-1, scrollY=True, freeze_rows=1,
                        ):
                            for col in ("日期", "总资产(万)", "账户净值", "沪深300净值", "超额HS300", "股/债市值(万)", "当日红绿灯"):
                                dpg.add_table_column(label=col)
                    with dpg.child_window(border=False):
                        dpg.add_text("② 前向 A0/B/C/D/E 五组归因对照 & 3种退出路径 MFE/MAE 对比", color=BLUE)
                        with dpg.table(
                            tag="pt_ab_group_table", header_row=True, resizable=True,
                            policy=dpg.mvTable_SizingStretchProp, height=125, scrollY=True,
                        ):
                            for col in ("前向对照试验组", "样本数", "前向胜率%", "平均净收益%", "相对B组增益"):
                                dpg.add_table_column(label=col)
                        with dpg.table(
                            tag="pt_ab_detail_table", header_row=True, resizable=True,
                            policy=dpg.mvTable_SizingStretchProp, height=-1, scrollY=True, freeze_rows=1,
                        ):
                            for col in ("信号日", "组别", "代码", "名称", "入场价", "最新价", "净收益%", "MFE/MAE%", "归因/状态"):
                                dpg.add_table_column(label=col)

    _ensure_quick_modal()
    _ensure_one_click_modal()
    refresh_ui()
    _start_auto_poll_if_needed()
    pos_init = pb.get_positions()
    if pos_init:
        load_symbol_into_ticket(pos_init[0]["code"])


def _ensure_quick_modal():
    """创建全局可呼出的手动委托二级确认窗口 (所有委托价格、股数、半仓/全仓、止损止盈与确认买卖均在此二级窗口内完成，彻底防误触)。"""
    if dpg.does_item_exist("pt_quick_win"):
        return
    with dpg.window(
        label="模拟实盘手动委托二级确认柜台 (支持五档盘口核对 · 快捷仓位计算 · ATR止损止盈)",
        tag="pt_quick_win",
        width=690, height=395,
        pos=(320, 180),
        show=False,
        modal=False,
        no_collapse=True,
    ):
        with dpg.group(horizontal=True):
            ui_icons.add_icon("target", size=18)
            dpg.add_text("委托代码:", color=GOLD)
            dpg.add_input_text(
                tag="pt_qw_code", width=90, hint="6位代码",
                on_enter=True,
                callback=lambda s, a: load_symbol_into_ticket(a, direction=("SELL" if "SELL" in str(dpg.get_value("pt_qw_dir") or "") else "BUY")),
            )
            dpg.add_button(
                label="实时询价 & 带入ATR止损止盈", width=185, height=24,
                callback=lambda: load_symbol_into_ticket(
                    dpg.get_value("pt_qw_code") or dpg.get_value("pt_in_code"),
                    direction=("SELL" if "SELL" in str(dpg.get_value("pt_qw_dir") or "") else "BUY"),
                ),
            )
            dpg.add_text("", tag="pt_qw_header", color=GOLD)

        dpg.add_text("", tag="pt_qw_quote", color=BLUE, wrap=660)
        dpg.add_text("", tag="pt_qw_orderbook", color=(155, 215, 255), wrap=660)
        dpg.add_separator()

        with dpg.group(horizontal=True):
            dpg.add_text("委托方向:")
            dpg.add_radio_button(
                ["BUY (买入)", "SELL (卖出)"],
                tag="pt_qw_dir", default_value="BUY (买入)", horizontal=True,
                callback=lambda s, a: _update_qw_est(),
            )
            dpg.add_text("   委托方式:")
            dpg.add_combo(
                ["限价委托 (LIMIT)", "市价即成 (MARKET)"],
                default_value="限价委托 (LIMIT)", width=150, tag="pt_qw_type",
            )

        with dpg.group(horizontal=True):
            dpg.add_text("委托价格:")
            dpg.add_input_float(
                tag="pt_qw_price", width=130, default_value=0.0, step=0.01, format="%.3f",
                callback=lambda s, a: _update_qw_est(),
            )
            dpg.add_text("   数量(股/份):")
            dpg.add_input_int(
                tag="pt_qw_qty", width=130, default_value=100, step=100, min_value=100, min_clamped=True,
                callback=lambda s, a: _update_qw_est(),
            )

        with dpg.group(horizontal=True):
            dpg.add_text("快捷仓位:")
            for lbl, frac in (("AI建议仓", -1.0), ("1/4仓", 0.25), ("1/3仓", 0.333), ("半仓", 0.50), ("全仓 / 全卖", 1.0)):
                dpg.add_button(
                    label=lbl, width=82, height=25, user_data=frac,
                    callback=lambda s, a, u: _apply_qw_fraction(u),
                )

        with dpg.group(horizontal=True):
            ui_icons.add_icon("shield", size=18)
            dpg.add_text("预设止损价:")
            dpg.add_input_float(tag="pt_qw_sl", width=110, default_value=0.0, step=0.01, format="%.2f")
            ui_icons.add_icon("target", size=18)
            dpg.add_text("  预设止盈价:")
            dpg.add_input_float(tag="pt_qw_tp", width=110, default_value=0.0, step=0.01, format="%.2f")

        with dpg.group(horizontal=True):
            dpg.add_text("备注/策略:")
            dpg.add_input_text(tag="pt_qw_reason", width=480, default_value="手动委托")

        dpg.add_text("", tag="pt_qw_est", color=(185, 225, 195))
        dpg.add_text("", tag="pt_qw_result", color=GOLD, wrap=650)
        dpg.add_separator()

        with dpg.group(horizontal=True):
            ui_icons.add_icon("buy", size=18)
            dpg.add_button(
                label="确认买入 / 挂买单 (BUY)", width=178, height=32,
                callback=lambda: _submit_quick_modal("BUY"),
            )
            ui_icons.add_icon("sell", size=18)
            dpg.add_button(
                label="确认卖出 / 挂卖单 (SELL)", width=182, height=32,
                callback=lambda: _submit_quick_modal("SELL"),
            )
            dpg.add_button(
                label="跳转至交易中心", width=122, height=32,
                callback=lambda: (
                    dpg.configure_item("pt_quick_win", show=False),
                    dpg.set_value("main_tabs", "tab_paper_trade") if dpg.does_item_exist("main_tabs") and dpg.does_item_exist("tab_paper_trade") else None,
                ),
            )
            dpg.add_button(
                label="取消 / 关闭", width=98, height=32,
                callback=lambda: dpg.configure_item("pt_quick_win", show=False),
            )


def open_quick_order(
    code: str,
    direction: str = "BUY",
    price: float = 0.0,
    stop_loss: float = 0.0,
    take_profit: float = 0.0,
    pos_pct: float = 10.0,
    reason: str = "量化信号委托",
    name: str = "",
):
    """在任何界面一键呼出快捷下单弹窗，并自动拉取实时盘口与计算建议股数。"""
    _ensure_quick_modal()
    code = str(code).strip().zfill(6)
    # 同步填主交易台输入框
    load_symbol_into_ticket(
        code, direction=direction, override_price=price,
        stop_loss=stop_loss, take_profit=take_profit,
        pos_pct=pos_pct, reason=reason, name=name,
    )
    dpg.configure_item("pt_quick_win", show=True)
    dpg.focus_item("pt_quick_win")


def load_symbol_into_ticket(
    code: str,
    direction: str = "BUY",
    override_price: float = 0.0,
    stop_loss: float = 0.0,
    take_profit: float = 0.0,
    pos_pct: float = 10.0,
    reason: str = "",
    name: str = "",
):
    """
    强制从腾讯盘口实时拉取该股最新价格，并自动将该股今日最新K线增量落库到 daily_kline，
    用最新实时价重算 ATR 止损/止盈与建议股数，同时回填到主交易台和快捷弹窗。
    """
    global _CUR_QUOTE
    code = str(code or "").strip().zfill(6)
    if not code or not code.isdigit():
        return

    q_quant = _GET_QUANT_INFO(code) if _GET_QUANT_INFO else None
    horizon = 10
    old_local_close = float(override_price or 0.0)
    if q_quant:
        horizon = int(q_quant.get("horizon") or 10)
        if old_local_close <= 0:
            old_local_close = float(q_quant.get("close") or 0.0)
        if not name:
            name = q_quant.get("name") or ""
        if pos_pct <= 0 or pos_pct == 10.0:
            pos_pct = float(q_quant.get("pos_pct") or 10.0) or 10.0
        if not reason:
            st_list = [s for s in (q_quant.get("setups") or []) if "红灯仅观察" not in s]
            reason = ("/".join(st_list[:2])) if st_list else "作战台量化委托"

    if dpg.does_item_exist("pt_ticket_quote_lbl"):
        dpg.set_value("pt_ticket_quote_lbl", f"正在实时拉取 【{code} {name}】 最新盘口价并增量更新K线...")
    if dpg.does_item_exist("pt_qw_quote"):
        dpg.set_value("pt_qw_quote", f"正在实时拉取 【{code} {name}】 最新盘口价并增量更新K线...")

    def worker():
        global _CUR_QUOTE
        q = pb.fetch_quote_fast(code, sync_kline=True)
        if name and not q.get("name"):
            q["name"] = name
        q["pos_pct"] = pos_pct if pos_pct > 0 else 10.0
        _CUR_QUOTE = q
        cur_p = float(q.get("price") or 0.0)
        # 始终优先使用最新实时盘口价 cur_p，不再使用本地滞后的旧收盘价 override_price
        use_p = cur_p if cur_p > 0 else float(old_local_close or 0.0)
        sug = pb.calc_suggested_order(code, use_p, pos_pct=q["pos_pct"], horizon=horizon)
        # 围绕实时现价与增量更新后的最新日线动态重算 ATR 止损/止盈
        sl_v = sug["stop_loss"] if sug["stop_loss"] > 0 else stop_loss
        tp_v = sug["take_profit"] if sug["take_profit"] > 0 else take_profit

        # 同步把作战台表格中这只股票的旧收盘价与止损止盈更新为最新实时值
        if cur_p > 0:
            try:
                from app.ui import probability_desk
                _dispatch_ui(
                    lambda c=code, lp=cur_p, mb=sug["max_buy"], sl=sl_v, tp=tp_v: probability_desk.update_single_row_live(
                        c, lp, mb, sl, tp
                    )
                )
            except Exception:
                pass

        # 若为卖出，默认数量设为当前可卖股数
        pos_list = pb.get_positions()
        held = next((p for p in pos_list if p["code"] == code), None)
        avail_sell = int(held["avail_qty"]) if held else 0
        tot_held = int(held["total_qty"]) if held else 0
        use_qty = (avail_sell if avail_sell >= 100 else (tot_held or 100)) if direction.upper() == "SELL" else sug["suggested_qty"]

        def _apply():
            nm = q.get("name") or name or code
            chg = float(q.get("chg_pct") or 0.0)
            up_l = q.get("up_limit")
            dn_l = q.get("down_limit")
            lim_s = f" | 涨停 {up_l:.2f} 跌停 {dn_l:.2f}" if (up_l and dn_l) else ""
            pos_s = f" | 当前持仓 {tot_held}股(可卖 {avail_sell}股)" if tot_held > 0 else ""
            p_s = f"{use_p:.3f}" if pb.is_etf_code(code) else f"{use_p:.2f}"
            b1_v = q["bids"][0]["vol_lots"] if q.get("bids") else 0
            a1_v = q["asks"][0]["vol_lots"] if q.get("asks") else 0
            ob_s = (
                f" | 买一 {q.get('bid1', use_p):.2f}({b1_v}手)/卖一 {q.get('ask1', use_p):.2f}({a1_v}手)"
                f" 委比{q.get('committee_ratio_pct', 0):+.1f}% | {q.get('orderbook_verdict', '')}"
                if q.get("bids")
                else ""
            )
            q_txt = f"【{code} {nm}】 实时 {p_s} ({chg:+.2f}%) | 可买 {sug['max_qty']}股{pos_s}{ob_s}"

            if dpg.does_item_exist("pt_in_code"):
                dpg.set_value("pt_in_code", code)
            if dpg.does_item_exist("pt_qw_code"):
                dpg.set_value("pt_qw_code", code)
            if dpg.does_item_exist("pt_ticket_quote_lbl"):
                dpg.set_value("pt_ticket_quote_lbl", q_txt)
            ob_full = "五档盘口与主力博弈: 暂无实时五档明细"
            if q.get("bids"):
                b_s = "  ".join(f"买{x['level']}:{x['price']:.2f}({x['vol_lots']}手)" for x in q["bids"][:5])
                a_s = "  ".join(f"卖{x['level']}:{x['price']:.2f}({x['vol_lots']}手)" for x in q["asks"][:5])
                ob_full = (
                    f"五档买盘[{b_s}]  |  五档卖盘[{a_s}]  |  "
                    f"外盘:{q.get('outer_vol_lots',0)}手 / 内盘:{q.get('inner_vol_lots',0)}手  |  "
                    f"主力大单买:{q.get('big_buy_pct',0):.1f}% vs 卖:{q.get('big_sell_pct',0):.1f}% (净流{q.get('net_inflow_yi',0):+.2f}亿)"
                )
            if dpg.does_item_exist("pt_orderbook_detail_lbl"):
                dpg.set_value("pt_orderbook_detail_lbl", ob_full)
            if dpg.does_item_exist("pt_qw_orderbook"):
                dpg.set_value("pt_qw_orderbook", ob_full)

            # 同步更新二级委托确认弹窗
            if dpg.does_item_exist("pt_qw_header"):
                dpg.set_value("pt_qw_header", f"【{code} {nm}】  (可用现金: {pb.get_account_summary()['cash']:,.2f} 元)")
                dpg.set_value("pt_qw_quote", q_txt)
                dpg.set_value("pt_qw_dir", "SELL (卖出)" if direction.upper() == "SELL" else "BUY (买入)")
                dpg.set_value("pt_qw_price", round(use_p, 3 if pb.is_etf_code(code) else 2))
                dpg.set_value("pt_qw_qty", int(max(100, use_qty)))
                dpg.set_value("pt_qw_sl", round(float(sl_v), 2))
                dpg.set_value("pt_qw_tp", round(float(tp_v), 2))
                if reason:
                    dpg.set_value("pt_qw_reason", reason[:28])
                dpg.set_value("pt_qw_result", "")
                _update_qw_est()

        _dispatch_ui(_apply)

    threading.Thread(target=worker, daemon=True).start()


def _update_ticket_est():
    if not dpg.does_item_exist("pt_in_price") or not dpg.does_item_exist("pt_in_qty"):
        return
    code = (dpg.get_value("pt_in_code") or "").strip().zfill(6)
    p = float(dpg.get_value("pt_in_price") or 0.0)
    q = int(dpg.get_value("pt_in_qty") or 0)
    amt = p * q
    fee_b = pb.calc_trade_fee(code, "BUY", p, q)
    acc = pb.get_account_summary()
    pct = (amt / acc["total_asset"] * 100.0) if acc["total_asset"] > 0 else 0.0
    if dpg.does_item_exist("pt_ticket_est_lbl"):
        dpg.set_value("pt_ticket_est_lbl", f"预估金额: {amt:,.2f} 元 (占总资产 {pct:.1f}% · 预估佣金 {fee_b:.2f} 元)")


def _update_qw_est():
    if not dpg.does_item_exist("pt_qw_price") or not dpg.does_item_exist("pt_qw_qty"):
        return
    code = str(_CUR_QUOTE.get("code") or dpg.get_value("pt_in_code") or "").zfill(6)
    d_str = dpg.get_value("pt_qw_dir") or "BUY"
    direction = "SELL" if "SELL" in d_str else "BUY"
    p = float(dpg.get_value("pt_qw_price") or 0.0)
    q = int(dpg.get_value("pt_qw_qty") or 0)
    amt = p * q
    fee = pb.calc_trade_fee(code, direction, p, q)
    acc = pb.get_account_summary()
    pct = (amt / acc["total_asset"] * 100.0) if acc["total_asset"] > 0 else 0.0
    if dpg.does_item_exist("pt_qw_est"):
        dpg.set_value("pt_qw_est", f"委托金额: {amt:,.2f} 元 (占总资产 {pct:.1f}%)  |  预估交易规费: {fee:.2f} 元")


def _apply_quick_fraction(frac: float):
    code = (dpg.get_value("pt_in_code") or "").strip().zfill(6)
    p = float(dpg.get_value("pt_in_price") or 0.0)
    if p <= 0:
        return
    acc = pb.get_account_summary()
    if frac < 0:
        pos_pct = float(_CUR_QUOTE.get("pos_pct") or 10.0)
        sug = pb.calc_suggested_order(code, p, pos_pct=pos_pct)
        qty = sug["suggested_qty"]
    else:
        avail = float(acc["cash"]) * 0.999
        lots = int(math.floor((avail * float(frac)) / (p * 100.0)))
        qty = max(100, lots * 100)
    dpg.set_value("pt_in_qty", int(qty))
    _update_ticket_est()


def _apply_qw_fraction(frac: float):
    code = str(_CUR_QUOTE.get("code") or dpg.get_value("pt_in_code") or "").zfill(6)
    d_str = dpg.get_value("pt_qw_dir") or "BUY"
    direction = "SELL" if "SELL" in d_str else "BUY"
    p = float(dpg.get_value("pt_qw_price") or 0.0)
    if p <= 0:
        return
    if direction == "SELL":
        held = next((x for x in pb.get_positions() if x["code"] == code), None)
        avail_q = int(held["avail_qty"]) if held else 0
        if avail_q <= 0:
            return
        if frac < 0 or frac >= 0.99:
            qty = avail_q
        else:
            qty = max(100, int(math.floor(avail_q * frac / 100.0)) * 100)
    else:
        acc = pb.get_account_summary()
        if frac < 0:
            pos_pct = float(_CUR_QUOTE.get("pos_pct") or 10.0)
            qty = pb.calc_suggested_order(code, p, pos_pct=pos_pct)["suggested_qty"]
        else:
            avail = float(acc["cash"]) * 0.999
            lots = int(math.floor((avail * float(frac)) / (p * 100.0)))
            qty = max(100, lots * 100)
    dpg.set_value("pt_qw_qty", int(qty))
    _update_qw_est()


def _submit_ticket(direction: str):
    code = (dpg.get_value("pt_in_code") or "").strip().zfill(6)
    if not code or not code.isdigit():
        if dpg.does_item_exist("pt_status_bar"):
            dpg.set_value("pt_status_bar", "[!]  请先输入 6 位股票或场内 ETF 代码")
        return
    otype_raw = dpg.get_value("pt_in_type") or "限价委托"
    otype = "MARKET" if "MARKET" in otype_raw else "LIMIT"
    price = float(dpg.get_value("pt_in_price") or 0.0)
    qty = int(dpg.get_value("pt_in_qty") or 0)
    sl = float(dpg.get_value("pt_in_sl") or 0.0)
    tp = float(dpg.get_value("pt_in_tp") or 0.0)
    reason = (dpg.get_value("pt_in_reason") or "手动委托").strip()

    res = pb.place_order(
        code=code, direction=direction, order_price=price, order_qty=qty,
        order_type=otype, stop_loss=sl, take_profit=tp, reason=reason,
    )
    if dpg.does_item_exist("pt_status_bar"):
        dpg.set_value("pt_status_bar", res.get("msg", ""))
    refresh_ui()
    if _ON_TRADE_CHANGED:
        try:
            _ON_TRADE_CHANGED(code)
        except Exception:
            pass


def _submit_quick_modal(override_dir: Optional[str] = None):
    code = str(dpg.get_value("pt_qw_code") or _CUR_QUOTE.get("code") or dpg.get_value("pt_in_code") or "").strip().zfill(6)
    if override_dir in ("BUY", "SELL"):
        direction = override_dir
        if dpg.does_item_exist("pt_qw_dir"):
            dpg.set_value("pt_qw_dir", "SELL (卖出)" if direction == "SELL" else "BUY (买入)")
    else:
        d_str = dpg.get_value("pt_qw_dir") or "BUY"
        direction = "SELL" if "SELL" in d_str else "BUY"
    otype_raw = dpg.get_value("pt_qw_type") or "限价委托"
    otype = "MARKET" if "MARKET" in otype_raw else "LIMIT"
    price = float(dpg.get_value("pt_qw_price") or 0.0)
    qty = int(dpg.get_value("pt_qw_qty") or 0)
    sl = float(dpg.get_value("pt_qw_sl") or 0.0)
    tp = float(dpg.get_value("pt_qw_tp") or 0.0)
    reason = (dpg.get_value("pt_qw_reason") or "手动委托").strip()

    res = pb.place_order(
        code=code, direction=direction, order_price=price, order_qty=qty,
        order_type=otype, stop_loss=sl, take_profit=tp, reason=reason,
        name=str(_CUR_QUOTE.get("name") or ""),
    )
    if dpg.does_item_exist("pt_qw_result"):
        dpg.set_value("pt_qw_result", res.get("msg", ""))
    if dpg.does_item_exist("pt_status_bar"):
        dpg.set_value("pt_status_bar", res.get("msg", ""))
    refresh_ui()
    if _ON_TRADE_CHANGED:
        try:
            _ON_TRADE_CHANGED(code)
        except Exception:
            pass


def _on_cancel_order(sender, app_data, user_data):
    oid = int(user_data)
    res = pb.cancel_order(oid)
    if dpg.does_item_exist("pt_status_bar"):
        dpg.set_value("pt_status_bar", res.get("msg", ""))
    refresh_ui()
    if _ON_TRADE_CHANGED:
        try:
            _ON_TRADE_CHANGED(None)
        except Exception:
            pass


def _on_unlock_t1():
    n = pb.unlock_t1_for_test()
    if dpg.does_item_exist("pt_status_bar"):
        dpg.set_value("pt_status_bar", f"已将 {n} 只持仓的今日新买锁仓份额模拟跨日解锁为『可卖』状态，现在可直接测试卖出与K线 [S] 点！")
    refresh_ui()


def _on_reset_account():
    val_s = dpg.get_value("pt_init_cap_combo") if dpg.does_item_exist("pt_init_cap_combo") else "100万"
    cap = {
        "50万": 500_000.0,
        "100万": 1_000_000.0,
        "300万": 3_000_000.0,
        "500万": 5_000_000.0,
    }.get(val_s, 1_000_000.0)
    pb.reset_paper_account(cap)
    if dpg.does_item_exist("pt_status_bar"):
        dpg.set_value("pt_status_bar", f"[√] 模拟账户已重置！初始本金设定为 {cap:,.2f} 元，持仓与历史委托已清空。")
    refresh_ui()
    if _ON_TRADE_CHANGED:
        try:
            _ON_TRADE_CHANGED(None)
        except Exception:
            pass


def _on_toggle_auto_poll(sender, app_data):
    global _AUTO_POLL_ENABLED
    _AUTO_POLL_ENABLED = bool(app_data)
    if _AUTO_POLL_ENABLED:
        _start_auto_poll_if_needed()


def set_tab_active(is_active: bool):
    """由主窗口标签切换回调在主线程更新当前是否处于『模拟实盘交易』页（后台轮询线程零 DPG 调用读取）。"""
    global _IS_PAPER_TAB_ACTIVE, _PENDING_SHOW_REFRESH
    _IS_PAPER_TAB_ACTIVE = bool(is_active)
    if _IS_PAPER_TAB_ACTIVE and _PENDING_SHOW_REFRESH:
        _PENDING_SHOW_REFRESH = False
        threading.Thread(
            target=lambda: _dispatch_ui(lambda snap=_collect_ui_payload(): refresh_ui(payload=snap)),
            daemon=True,
        ).start()


def on_tab_activated():
    set_tab_active(True)


def _read_ana_ui_params() -> tuple[str, int, int]:
    """读取主线程同步缓存的账户分析报告参数（纯 Python 读取，零跨线程 DPG C++ 调用）。"""
    return _ANA_CUR_PARAMS


def _collect_ui_payload() -> dict:
    """在后台工作线程一次性完成全部 SQLite 查询与分析报表聚合，彻底解放 DearPyGui 主渲染线程！"""
    positions = pb.get_positions()
    acc = pb.get_account_summary(positions=positions)
    orders = pb.get_orders(limit=100)
    trades = pb.get_trades(limit=500)
    try:
        ap_st = ap.get_autopilot_status(log_limit=40)
    except Exception:
        ap_st = None
    try:
        nav_res = pb.get_nav_history_records(limit=60)
        ab_res = pb.get_ab_attribution_report(horizon=0, refresh_live=False)
    except Exception:
        nav_res, ab_res = None, None
    try:
        src_mode, yr, mo = _read_ana_ui_params()
        ana_rep = pb.get_account_analysis_report(
            source_mode=src_mode, year=yr, month=mo,
            acc=acc, positions=positions, trades=trades,
        )
        ana_params = (src_mode, yr, mo)
    except Exception:
        ana_rep, ana_params = None, None
    return {
        "positions": positions,
        "acc": acc,
        "orders": orders,
        "trades": trades[:120],
        "ap_st": ap_st,
        "nav_res": nav_res,
        "ab_res": ab_res,
        "ana_rep": ana_rep,
        "ana_params": ana_params,
    }


def _start_auto_poll_if_needed():
    global _POLL_RUNNING, _POLL_THREAD
    if _POLL_RUNNING:
        return
    _POLL_RUNNING = True

    def loop():
        global _POLL_RUNNING, _PENDING_SHOW_REFRESH
        last_ver = pb.get_state_version()
        last_quote_poll = time.monotonic()
        while True:
            time.sleep(1.2)
            try:
                # 1) 秒级感知外部 MCP / Agent 进程写入的交易状态变更，后台预取数据后投递 UI
                cur_ver = pb.get_state_version()
                if cur_ver != last_ver:
                    last_ver = cur_ver
                    snap = _collect_ui_payload()

                    def _sync_ext(s=snap):
                        refresh_ui(payload=s)
                        if _ON_TRADE_CHANGED:
                            _ON_TRADE_CHANGED(None)

                    _dispatch_ui(_sync_ext)

                # 2) 每 4.8 秒执行一次腾讯盘口实时拉取、限价挂单撮合、盘中条件单触发与 ATR 自动止损/止盈
                now_m = time.monotonic()
                if (now_m - last_quote_poll) >= 4.8:
                    last_quote_poll = now_m
                    if not _AUTO_POLL_ENABLED:
                        continue
                    evs = pb.poll_and_match()
                    ap_evs = ap.check_and_step_autopilot()
                    all_evs = list(evs or []) + list(ap_evs or [])
                    last_ver = pb.get_state_version()
                    if all_evs:
                        snap = _collect_ui_payload()

                        def _notify(msgs=all_evs, s=snap):
                            if dpg.does_item_exist("pt_status_bar"):
                                dpg.set_value("pt_status_bar", "  |  ".join(msgs))
                            refresh_ui(payload=s)
                            if _ON_TRADE_CHANGED:
                                _ON_TRADE_CHANGED(None)

                        _dispatch_ui(_notify)
                    elif _IS_PAPER_TAB_ACTIVE:
                        snap = _collect_ui_payload()
                        _dispatch_ui(lambda s=snap: refresh_ui(payload=s))
                    else:
                        _PENDING_SHOW_REFRESH = True
            except Exception:
                pass

    _POLL_THREAD = threading.Thread(target=loop, daemon=True)
    _POLL_THREAD.start()

    # 独立轻量 Tushare 自动同步守护线程（启动3秒自动补缺 + 每日15:40自动盘后结算，与自动买卖开关解耦，且不阻塞4.8秒盘口撮合）
    def _tushare_sync_loop():
        time.sleep(2.5)
        while True:
            try:
                sync_msgs = ap.check_and_run_inapp_tushare_sync()
                if sync_msgs:
                    snap = _collect_ui_payload()

                    def _notify_sync(msgs=sync_msgs, s=snap):
                        if dpg.does_item_exist("pt_status_bar"):
                            dpg.set_value("pt_status_bar", "  |  ".join(msgs))
                        refresh_ui(payload=s)
                        if _ON_TRADE_CHANGED:
                            _ON_TRADE_CHANGED(None)

                    _dispatch_ui(_notify_sync)
            except Exception:
                pass
            time.sleep(60.0)

    threading.Thread(target=_tushare_sync_loop, daemon=True).start()


def trigger_poll_and_refresh(manual: bool = False):
    """后台立即执行一次盘口刷新与挂单撮合，并在后台预组装数据后无阻塞刷新面板。"""
    def worker():
        evs = pb.poll_and_match()
        snap = _collect_ui_payload()

        def _done(s=snap):
            if evs and dpg.does_item_exist("pt_status_bar"):
                dpg.set_value("pt_status_bar", "  |  ".join(evs))
            elif manual and dpg.does_item_exist("pt_status_bar"):
                dpg.set_value("pt_status_bar", f"[√] 已同步最新实时盘口并完成挂单撮合巡检 ({time.strftime('%H:%M:%S')})")
            refresh_ui(payload=s)
            if evs and _ON_TRADE_CHANGED:
                _ON_TRADE_CHANGED(None)

        _dispatch_ui(_done)

    threading.Thread(target=worker, daemon=True).start()


def refresh_ui(payload: Optional[dict] = None):
    """
    零卡顿刷新模拟账户 HUD、持仓表、委托挂单表、历史流水与分析报告：
      1) 定时轮询数据全部在后台线程预取 (payload)，主渲染线程 0 数据库/文件 IO；
      2) 持仓表在标的顺序未变时原地 set_value 更新单元格（0 控件销毁重建，不打断滚动/悬停/点击）；
      3) 委托/成交/值守日志/净值归因等大表按内容签名增量比对，无变动时 0ms 跳过重建。
    """
    global _POS_SKIP_SORT_ONCE, _POS_RENDERED_ORDER
    if not dpg.does_item_exist("pt_hud_total_asset"):
        return

    if payload is None:
        positions = pb.get_positions()
        acc = pb.get_account_summary(positions=positions)
        orders = pb.get_orders(limit=100)
        trades = pb.get_trades(limit=120)
        ap_st = None
        nav_res = None
        ab_res = None
        ana_rep = None
        ana_params = None
    else:
        positions = payload["positions"]
        acc = payload["acc"]
        orders = payload["orders"]
        trades = payload["trades"]
        ap_st = payload.get("ap_st")
        nav_res = payload.get("nav_res")
        ab_res = payload.get("ab_res")
        ana_rep = payload.get("ana_rep")
        ana_params = payload.get("ana_params")

    # 1) 更新 HUD 6 格看板
    dpg.set_value("pt_hud_total_asset", f"{acc['total_asset']:,.2f} 元  (本金 {acc['init_capital']/1e4:.0f}万)")
    dpg.set_value("pt_hud_cash", f"{acc['cash']:,.2f} 元  (冻结 {acc['frozen_cash']:,.0f})")
    dpg.set_value("pt_hud_mkt_val", f"{acc['market_value']:,.2f} 元  (仓位 {acc['pos_ratio_pct']:.1f}% · {acc['n_positions']}只)")

    u_pnl = acc["unrealized_pnl"]
    r_pnl = acc["realized_pnl"]
    t_pnl = acc["total_pnl"]
    t_ret = acc["total_ret_pct"]

    dpg.set_value("pt_hud_unreal_pnl", f"{u_pnl:+,.2f} 元")
    dpg.configure_item("pt_hud_unreal_pnl", color=RED if u_pnl > 0 else (GREEN if u_pnl < 0 else GRAY))

    dpg.set_value("pt_hud_real_pnl", f"{r_pnl:+,.2f} 元  (规费 {acc['total_fee']:.1f})")
    dpg.configure_item("pt_hud_real_pnl", color=RED if r_pnl > 0 else (GREEN if r_pnl < 0 else GRAY))

    d_ret = acc.get("daily_ret_pct", 0.0)
    dpg.set_value("pt_hud_total_ret", f"{t_pnl:+,.0f} ({t_ret:+.2f}% | 今日 {d_ret:+.2f}%)")
    dpg.configure_item("pt_hud_total_ret", color=RED if t_pnl > 0 else (GREEN if t_pnl < 0 else GRAY))

    # 2) 渲染当前持仓表（支持原地无闪烁更新单元格 + 表头排序）
    if dpg.does_item_exist("pt_pos_today_summary_lbl"):
        tot_td_pnl = sum(float(p.get("today_pnl", 0.0)) for p in positions)
        tot_mkt_v = sum(float(p.get("market_value", 0.0)) for p in positions)
        tot_td_base = tot_mkt_v - tot_td_pnl
        tot_td_pct = (tot_td_pnl / tot_td_base * 100.0) if tot_td_base > 0 else 0.0
        td_sum_col = RED if tot_td_pnl > 0 else (GREEN if tot_td_pnl < 0 else GRAY)
        dpg.set_value(
            "pt_pos_today_summary_lbl",
            f"  |  今日持仓盈亏: {tot_td_pnl:+,.2f} 元 ({tot_td_pct:+.2f}%)" if positions else "",
        )
        dpg.configure_item("pt_pos_today_summary_lbl", color=td_sum_col)

    if dpg.does_item_exist("pt_pos_table"):
        sort_sig = (_POS_SORT_KEY, _POS_SORT_ASC)
        if _SUBTABLE_SIGS.get("pos_sort_hdr") != sort_sig:
            _SUBTABLE_SIGS["pos_sort_hdr"] = sort_sig
            _POS_SKIP_SORT_ONCE = True
            for idx_c, (col_lbl, s_key, _, _) in enumerate(_POS_COL_SPECS):
                ctag = f"pt_pos_col_{idx_c}"
                if dpg.does_item_exist(ctag):
                    arrow = (" ▲" if _POS_SORT_ASC else " ▼") if (_POS_SORT_KEY and s_key == _POS_SORT_KEY) else ""
                    dpg.configure_item(ctag, label=col_lbl + arrow)
            _POS_SKIP_SORT_ONCE = False

        pos_sorted = list(positions)
        if _POS_SORT_KEY:
            pos_sorted.sort(
                key=lambda x: (x.get(_POS_SORT_KEY) is None, x.get(_POS_SORT_KEY, 0)),
                reverse=not _POS_SORT_ASC,
            )

        new_order = tuple(p["code"] for p in pos_sorted)
        existing_rows = dpg.get_item_children("pt_pos_table", 1) or []
        can_reuse_pos = (
            new_order == _POS_RENDERED_ORDER
            and len(existing_rows) == len(pos_sorted)
            and all(c in _POS_ROW_REFS and dpg.does_item_exist(_POS_ROW_REFS[c]["last_price"]) for c in new_order)
        )

        if not can_reuse_pos:
            for r_id in existing_rows:
                dpg.delete_item(r_id)
            _POS_ROW_REFS.clear()
            for p in pos_sorted:
                code = p["code"]
                nm = p["name"]
                is_etf = p["asset_type"] == "etf"
                p_fmt = ".3f" if is_etf else ".2f"
                upnl = p["unrealized_pnl"]
                ppct = p["pnl_pct"]
                td_pnl = float(p.get("today_pnl", 0.0))
                td_pct = float(p.get("today_pnl_pct", 0.0))
                prev_c = float(p.get("prev_close", 0.0))
                p_col = RED if upnl > 0 else (GREEN if upnl < 0 else GRAY)
                td_col = RED if td_pct > 0 else (GREEN if td_pct < 0 else (RED if td_pnl > 0 else (GREEN if td_pnl < 0 else GRAY)))
                t1_tag = "T+0可卖" if pb.is_t0_etf(code) else (
                    f"{p['avail_qty']} (锁{p['locked_today_qty']})" if p["locked_today_qty"] > 0 else str(p["avail_qty"])
                )
                with dpg.table_row(parent="pt_pos_table"):
                    sel = dpg.add_selectable(
                        label=code, span_columns=False, user_data=code,
                        callback=lambda s, a, u: load_symbol_into_ticket(u),
                    )
                    dpg.bind_item_theme(sel, "row_hover")
                    sel_nm = dpg.add_selectable(
                        label=nm[:10], span_columns=False, user_data=code,
                        callback=lambda s, a, u: load_symbol_into_ticket(u),
                    )
                    dpg.bind_item_theme(sel_nm, "row_hover")
                    w_qty = dpg.add_text(f"{p['total_qty']:,}")
                    w_t1 = dpg.add_text(t1_tag, color=GOLD if p["locked_today_qty"] > 0 else BLUE)
                    w_cost = dpg.add_text(f"{p['avg_cost']:{p_fmt}}")
                    w_lp = dpg.add_text(f"{p['last_price']:{p_fmt}}", color=td_col if prev_c > 0 else p_col)
                    w_mv = dpg.add_text(f"{p['market_value']:,.2f}")
                    w_upnl = dpg.add_text(f"{upnl:+,.2f}", color=p_col)
                    w_ppct = dpg.add_text(f"{ppct:+.2f}%", color=p_col)
                    w_tdpct = dpg.add_text(f"{td_pct:+.2f}%", color=td_col)
                    with dpg.tooltip(w_tdpct):
                        w_tdtip = dpg.add_text(
                            f"【{code} {nm}】今日盈亏明细\n"
                            f"· 今日盈亏比例: {td_pct:+.2f}%\n"
                            f"· 今日盈亏金额: {td_pnl:+,.2f} 元\n"
                            f"· 昨收基准价: {prev_c:{p_fmt}}  →  最新现价: {p['last_price']:{p_fmt}}"
                        )
                    w_sl = dpg.add_text(f"{p['stop_loss']:.2f}" if p["stop_loss"] > 0 else "—", color=GREEN)
                    w_tp = dpg.add_text(f"{p['take_profit']:.2f}" if p["take_profit"] > 0 else "—", color=RED)
                    w_note = dpg.add_text(f"{p['entry_date']} {p['note'][:12]}", color=GRAY)
                    with dpg.group(horizontal=True):
                        dpg.add_button(
                            label="看K线", width=46, height=22, user_data=code,
                            callback=lambda s, a, u: _ON_PICK_CODE(u) if _ON_PICK_CODE else None,
                        )
                        b_add = dpg.add_button(
                            label="加仓", width=42, height=22, user_data=(code, nm, p["last_price"], p["stop_loss"], p["take_profit"]),
                            callback=lambda s, a, u: open_quick_order(u[0], "BUY", price=u[2], stop_loss=u[3], take_profit=u[4], name=u[1], reason="持仓加仓"),
                        )
                        b_sell = dpg.add_button(
                            label="卖出", width=42, height=22, user_data=(code, nm, p["last_price"]),
                            callback=lambda s, a, u: open_quick_order(u[0], "SELL", price=u[2], name=u[1], reason="手动平仓"),
                        )
                    _POS_ROW_REFS[code] = {
                        "nm": sel_nm, "qty": w_qty, "t1": w_t1, "cost": w_cost,
                        "last_price": w_lp, "mv": w_mv, "upnl": w_upnl, "ppct": w_ppct,
                        "tdpct": w_tdpct, "tdtip": w_tdtip, "sl": w_sl, "tp": w_tp,
                        "note": w_note, "b_add": b_add, "b_sell": b_sell,
                    }
            _POS_RENDERED_ORDER = new_order
        else:
            for p in pos_sorted:
                code = p["code"]
                rf = _POS_ROW_REFS[code]
                nm = p["name"]
                is_etf = p["asset_type"] == "etf"
                p_fmt = ".3f" if is_etf else ".2f"
                upnl = p["unrealized_pnl"]
                ppct = p["pnl_pct"]
                td_pnl = float(p.get("today_pnl", 0.0))
                td_pct = float(p.get("today_pnl_pct", 0.0))
                prev_c = float(p.get("prev_close", 0.0))
                p_col = RED if upnl > 0 else (GREEN if upnl < 0 else GRAY)
                td_col = RED if td_pct > 0 else (GREEN if td_pct < 0 else (RED if td_pnl > 0 else (GREEN if td_pnl < 0 else GRAY)))
                t1_tag = "T+0可卖" if pb.is_t0_etf(code) else (
                    f"{p['avail_qty']} (锁{p['locked_today_qty']})" if p["locked_today_qty"] > 0 else str(p["avail_qty"])
                )
                dpg.set_value(rf["qty"], f"{p['total_qty']:,}")
                dpg.set_value(rf["t1"], t1_tag)
                dpg.configure_item(rf["t1"], color=GOLD if p["locked_today_qty"] > 0 else BLUE)
                dpg.set_value(rf["cost"], f"{p['avg_cost']:{p_fmt}}")
                dpg.set_value(rf["last_price"], f"{p['last_price']:{p_fmt}}")
                dpg.configure_item(rf["last_price"], color=td_col if prev_c > 0 else p_col)
                dpg.set_value(rf["mv"], f"{p['market_value']:,.2f}")
                dpg.set_value(rf["upnl"], f"{upnl:+,.2f}")
                dpg.configure_item(rf["upnl"], color=p_col)
                dpg.set_value(rf["ppct"], f"{ppct:+.2f}%")
                dpg.configure_item(rf["ppct"], color=p_col)
                dpg.set_value(rf["tdpct"], f"{td_pct:+.2f}%")
                dpg.configure_item(rf["tdpct"], color=td_col)
                dpg.set_value(
                    rf["tdtip"],
                    f"【{code} {nm}】今日盈亏明细\n"
                    f"· 今日盈亏比例: {td_pct:+.2f}%\n"
                    f"· 今日盈亏金额: {td_pnl:+,.2f} 元\n"
                    f"· 昨收基准价: {prev_c:{p_fmt}}  →  最新现价: {p['last_price']:{p_fmt}}",
                )
                dpg.set_value(rf["sl"], f"{p['stop_loss']:.2f}" if p["stop_loss"] > 0 else "—")
                dpg.set_value(rf["tp"], f"{p['take_profit']:.2f}" if p["take_profit"] > 0 else "—")
                dpg.set_value(rf["note"], f"{p['entry_date']} {p['note'][:12]}")
                dpg.configure_item(rf["b_add"], user_data=(code, nm, p["last_price"], p["stop_loss"], p["take_profit"]))
                dpg.configure_item(rf["b_sell"], user_data=(code, nm, p["last_price"]))

    # 3) 渲染委托与挂单表（签名未变时 0ms 跳过重建）
    if dpg.does_item_exist("pt_order_table"):
        ord_sig = tuple((o["order_id"], o["status"], o["filled_qty"], o["filled_price"]) for o in orders)
        has_ord_dom = bool(dpg.get_item_children("pt_order_table", 1)) or not orders
        if _SUBTABLE_SIGS.get("orders") != ord_sig or not has_ord_dom:
            _SUBTABLE_SIGS["orders"] = ord_sig
            for r_id in dpg.get_item_children("pt_order_table", 1) or []:
                dpg.delete_item(r_id)
            for o in orders:
                oid = o["order_id"]
                code = o["code"]
                is_buy = o["direction"] == "BUY"
                st = o["status"]
                st_lbl = {"PENDING": "已报待成交", "FILLED": "[√]已成交", "CANCELLED": "[×]已撤单"}.get(st, st)
                st_col = GOLD if st == "PENDING" else (RED if st == "FILLED" else GRAY)
                with dpg.table_row(parent="pt_order_table"):
                    dpg.add_text(f"#{oid}")
                    dpg.add_text(o["order_time"][5:])
                    sel = dpg.add_selectable(
                        label=code, span_columns=False, user_data=code,
                        callback=lambda s, a, u: _ON_PICK_CODE(u) if _ON_PICK_CODE else None,
                    )
                    dpg.bind_item_theme(sel, "row_hover")
                    dpg.add_text(o["name"][:10])
                    with dpg.group(horizontal=True):
                        ui_icons.add_icon("buy" if is_buy else "sell", size=16)
                        dpg.add_text("买入" if is_buy else "卖出", color=RED if is_buy else GREEN)
                    dpg.add_text("限价" if o["order_type"] == "LIMIT" else "市价")
                    dpg.add_text(f"{o['order_price']:.2f}")
                    dpg.add_text(f"{o['order_qty']:,}")
                    dpg.add_text(f"{o['filled_price']:.2f}" if o["filled_price"] > 0 else "—")
                    dpg.add_text(f"{o['fee']:.2f}" if o["fee"] > 0 else "—")
                    dpg.add_text(st_lbl, color=st_col)
                    dpg.add_text(o["reason"][:16], color=GRAY)
                    if st == "PENDING":
                        dpg.add_button(
                            label="撤单", width=48, height=22, user_data=oid,
                            callback=_on_cancel_order,
                        )
                    else:
                        dpg.add_text("—", color=GRAY)

    # 4) 渲染历史成交与交割流水表（签名未变时 0ms 跳过重建）
    if dpg.does_item_exist("pt_trade_table"):
        tr_sig = (len(trades), trades[0]["trade_id"] if trades else 0)
        has_tr_dom = bool(dpg.get_item_children("pt_trade_table", 1)) or not trades
        if _SUBTABLE_SIGS.get("trades") != tr_sig or not has_tr_dom:
            _SUBTABLE_SIGS["trades"] = tr_sig
            for r_id in dpg.get_item_children("pt_trade_table", 1) or []:
                dpg.delete_item(r_id)
            for t in trades:
                code = t["code"]
                is_buy = t["direction"] == "BUY"
                rpnl = t["realized_pnl"]
                with dpg.table_row(parent="pt_trade_table"):
                    dpg.add_text(f"#{t['trade_id']}")
                    dpg.add_text(t["trade_time"][5:])
                    sel = dpg.add_selectable(
                        label=code, span_columns=False, user_data=code,
                        callback=lambda s, a, u: _ON_PICK_CODE(u) if _ON_PICK_CODE else None,
                    )
                    dpg.bind_item_theme(sel, "row_hover")
                    dpg.add_text(t["name"][:10])
                    with dpg.group(horizontal=True):
                        ui_icons.add_icon("buy" if is_buy else "sell", size=16)
                        dpg.add_text("买入 [B]" if is_buy else "卖出 [S]", color=RED if is_buy else GREEN)
                    dpg.add_text(f"{t['price']:.3f}" if t["asset_type"] == "etf" else f"{t['price']:.2f}")
                    dpg.add_text(f"{t['qty']:,}")
                    dpg.add_text(f"{t['amount']:,.2f}")
                    dpg.add_text(f"{t['fee']:.2f}")
                    if not is_buy:
                        dpg.add_text(
                            f"{rpnl:+,.2f} 元",
                            color=RED if rpnl > 0 else (GREEN if rpnl < 0 else GRAY),
                        )
                    else:
                        dpg.add_text("建仓/加仓", color=GRAY)
                    btag_s = "[演练] " if t.get("book_tag") == "DRILL_REHEARSAL" else "[正式] "
                    dpg.add_text((btag_s + t["reason"])[:20], color=GOLD if t.get("book_tag") == "DRILL_REHEARSAL" else BLUE)
                    dpg.add_button(
                        label="看K线买卖点", width=86, height=22, user_data=code,
                        callback=lambda s, a, u: _ON_PICK_CODE(u) if _ON_PICK_CODE else None,
                    )

    # 5) 渲染 AI 全天自动值守状态徽章与日志表（日志表签名未变时 0ms 跳过重建）
    try:
        if ap_st is None:
            ap_st = ap.get_autopilot_status(log_limit=40)
        if dpg.does_item_exist("pt_ap_enable_cb"):
            dpg.set_value("pt_ap_enable_cb", bool(ap_st.get("enabled", False)))
        if dpg.does_item_exist("pt_ap_stage_badge"):
            s1 = "[√]09:28早盘" if ap_st["done_premarket"] else "[ ]09:28早盘"
            s3 = "[√]14:40建仓" if ap_st["done_tail_buy"] else "[ ]14:40建仓"
            s4 = "[√]14:54归集" if ap_st["done_cash_sweep"] else "[ ]14:54归集"
            s5 = "[√]15:02日报" if ap_st["done_close_review"] else "[ ]15:02日报"
            ph = acc.get("protection_health") or {}
            hb_lbl = "守护在线" if ph.get("is_online") else "守护待命"
            dpg.set_value(
                "pt_ap_stage_badge",
                f"[{hb_lbl}] 阶段: {ap_st['current_stage']} | {s1}->{s3}->{s4}->{s5} | 今日AI: {ap_st['ai_tokens_today']}T",
            )
        if dpg.does_item_exist("pt_ap_log_table"):
            ap_logs = ap_st.get("logs") or []
            ap_sig = (len(ap_logs), ap_logs[0]["log_time"] if ap_logs else "", ap_logs[0]["summary"] if ap_logs else "")
            has_ap_dom = bool(dpg.get_item_children("pt_ap_log_table", 1)) or not ap_logs
            if _SUBTABLE_SIGS.get("ap_logs") != ap_sig or not has_ap_dom:
                _SUBTABLE_SIGS["ap_logs"] = ap_sig
                for r_id in dpg.get_item_children("pt_ap_log_table", 1) or []:
                    dpg.delete_item(r_id)
                for lg in ap_logs:
                    t_col = GREEN if lg["tone"] == "bull" else (GOLD if lg["tone"] == "warn" else BLUE)
                    with dpg.table_row(parent="pt_ap_log_table"):
                        dpg.add_text(lg["log_time"][5:], color=GRAY)
                        dpg.add_text(lg["stage"], color=t_col)
                        dpg.add_text(f"{lg['ai_tokens']} T" if lg["ai_tokens"] > 0 else "0 (本地)", color=GOLD if lg["ai_tokens"] > 0 else GRAY)
                        dpg.add_text(lg["summary"], color=(230, 235, 240))
    except Exception:
        pass

    # 6) 渲染每日净值曲线表与前向 A/B 四组归因对照表（签名未变时 0ms 跳过重建）
    try:
        if nav_res is None:
            nav_res = pb.get_nav_history_records(limit=60)
        if ab_res is None:
            ab_res = pb.get_ab_attribution_report(horizon=0, refresh_live=False)
        if dpg.does_item_exist("pt_ab_nav_summary_lbl"):
            ex_cmp = ab_res.get("exit_rule_comparison") or {}
            dpg.set_value(
                "pt_ab_nav_summary_lbl",
                f"净值:{nav_res['latest_nav']:.4f}(超额HS300:{nav_res['excess_vs_hs300_pct']:+.2f}%) | "
                f"同批信号3种退出对照: [1.5%推保本:{ex_cmp.get('be15_breakeven_avg_pct',0):+.2f}% vs 固定ATR屏障:{ex_cmp.get('tb_fixed_barrier_avg_pct',0):+.2f}% vs 结构回撤:{ex_cmp.get('ma5_structure_trail_avg_pct',0):+.2f}%]",
            )
        nav_recs = nav_res.get("records") or []
        nav_sig = (len(nav_recs), nav_recs[0]["date"] if nav_recs else "", round(float(nav_res.get("latest_nav") or 0.0), 4))
        if dpg.does_item_exist("pt_nav_hist_table"):
            has_nav_dom = bool(dpg.get_item_children("pt_nav_hist_table", 1)) or not nav_recs
            if _SUBTABLE_SIGS.get("nav_hist") != nav_sig or not has_nav_dom:
                _SUBTABLE_SIGS["nav_hist"] = nav_sig
                for r_id in dpg.get_item_children("pt_nav_hist_table", 1) or []:
                    dpg.delete_item(r_id)
                for nr in nav_recs:
                    ex_v = nr["excess_vs_hs300_pct"]
                    ex_col = RED if ex_v > 0 else (GREEN if ex_v < 0 else GRAY)
                    with dpg.table_row(parent="pt_nav_hist_table"):
                        dpg.add_text(nr["date"])
                        dpg.add_text(f"{nr['total_asset']/1e4:.2f}万")
                        dpg.add_text(f"{nr['cum_nav']:.4f}", color=GOLD)
                        dpg.add_text(f"{nr['hs300_nav']:.4f}")
                        dpg.add_text(f"{ex_v:+.2f}%", color=ex_col)
                        dpg.add_text(f"股{nr['stock_mv']/1e4:.1f}/债{nr['bond_mv']/1e4:.1f}")
                        dpg.add_text(nr["regime"][:10], color=BLUE)

        ab_gs = ab_res.get("group_summary") or []
        ab_dt = (ab_res.get("details") or [])[:45]
        ab_sig = (
            tuple((g["group_id"], g["sample_count"], round(float(g["avg_ret_pct"]), 2)) for g in ab_gs),
            len(ab_dt),
            round(float(ab_dt[0]["ret_pct"]), 2) if ab_dt else 0.0,
        )
        if dpg.does_item_exist("pt_ab_group_table") and dpg.does_item_exist("pt_ab_detail_table"):
            has_ab_dom = bool(dpg.get_item_children("pt_ab_group_table", 1)) or not ab_gs
            if _SUBTABLE_SIGS.get("ab_tables") != ab_sig or not has_ab_dom:
                _SUBTABLE_SIGS["ab_tables"] = ab_sig
                for r_id in dpg.get_item_children("pt_ab_group_table", 1) or []:
                    dpg.delete_item(r_id)
                for gs in ab_gs:
                    ar = gs["avg_ret_pct"]
                    eg = gs["edge_vs_raw_pct"]
                    c_ar = RED if ar > 0 else (GREEN if ar < 0 else GRAY)
                    c_eg = RED if eg > 0 else (GREEN if eg < 0 else GRAY)
                    with dpg.table_row(parent="pt_ab_group_table"):
                        dpg.add_text(gs["group_name"][:22], color=GOLD if gs["group_id"] == "E_FINAL_EXEC" else (220, 225, 235))
                        dpg.add_text(str(gs["sample_count"]))
                        dpg.add_text(f"{gs['win_rate_pct']:.1f}%")
                        dpg.add_text(f"{ar:+.2f}%", color=c_ar)
                        dpg.add_text(f"{eg:+.2f}%", color=c_eg)
                for r_id in dpg.get_item_children("pt_ab_detail_table", 1) or []:
                    dpg.delete_item(r_id)
                for dt in ab_dt:
                    rv = dt["ret_pct"]
                    c_rv = RED if rv > 0 else (GREEN if rv < 0 else GRAY)
                    g_short = dt["group_id"].split("_")[0] + "组"
                    mfe_s = f"+{dt.get('mfe_pct',0):.1f}/{dt.get('mae_pct',0):.1f}"
                    with dpg.table_row(parent="pt_ab_detail_table"):
                        dpg.add_text(dt["signal_date"][5:], color=GRAY)
                        dpg.add_text(g_short, color=GOLD if g_short == "E组" else BLUE)
                        dpg.add_text(dt["code"])
                        dpg.add_text(dt["name"][:8])
                        dpg.add_text(f"{dt['entry_ref_price']:.2f}")
                        dpg.add_text(f"{dt['cur_price']:.2f}", color=c_rv)
                        dpg.add_text(f"{rv:+.2f}%", color=c_rv)
                        dpg.add_text(mfe_s, color=BLUE)
                        dpg.add_text(dt["note"][:18], color=GRAY)
    except Exception:
        pass

    # 7) 渲染中信证券式『账户分析报告』（复用后台线程已算好的 ana_rep，主线程 0 查库！）
    try:
        _render_account_analysis_panel(
            force_rebuild=False,
            preloaded_rep=ana_rep,
            preloaded_params=ana_params,
        )
    except Exception:
        pass


_LAST_ANA_CANVAS_SIG: Optional[tuple] = None


def _step_ana_month(delta: int):
    if not dpg.does_item_exist("pt_ana_year_combo") or not dpg.does_item_exist("pt_ana_month_combo"):
        return
    y_str = str(dpg.get_value("pt_ana_year_combo") or "2026年").replace("年", "")
    m_str = str(dpg.get_value("pt_ana_month_combo") or "11月").replace("月", "")
    y = int(y_str) if y_str.isdigit() else 2026
    m = int(m_str) if m_str.isdigit() else 11
    m += int(delta)
    if m < 1:
        m = 12
        y = max(2021, y - 1)
    elif m > 12:
        m = 1
        y = min(2026, y + 1)
    dpg.set_value("pt_ana_year_combo", f"{y}年")
    dpg.set_value("pt_ana_month_combo", f"{m}月")
    _render_account_analysis_panel(force_rebuild=True)


def _on_click_cal_Jump(sender, app_data, user_data):
    target_view, y_val, m_val = user_data
    if y_val and dpg.does_item_exist("pt_ana_year_combo"):
        dpg.set_value("pt_ana_year_combo", f"{int(y_val)}年")
    if m_val and dpg.does_item_exist("pt_ana_month_combo"):
        dpg.set_value("pt_ana_month_combo", f"{int(m_val)}月")
    if target_view and dpg.does_item_exist("pt_ana_view_radio"):
        dpg.set_value("pt_ana_view_radio", target_view)
    _render_account_analysis_panel(force_rebuild=True)


def _ensure_ana_plot_themes():
    if not dpg.does_item_exist("theme_line_my_red"):
        with dpg.theme(tag="theme_line_my_red"):
            with dpg.theme_component(dpg.mvLineSeries):
                dpg.add_theme_color(dpg.mvPlotCol_Line, (245, 80, 85, 255), category=dpg.mvThemeCat_Plots)
    if not dpg.does_item_exist("theme_line_sh_blue"):
        with dpg.theme(tag="theme_line_sh_blue"):
            with dpg.theme_component(dpg.mvLineSeries):
                dpg.add_theme_color(dpg.mvPlotCol_Line, (85, 165, 255, 255), category=dpg.mvThemeCat_Plots)
    if not dpg.does_item_exist("theme_line_hs_gold"):
        with dpg.theme(tag="theme_line_hs_gold"):
            with dpg.theme_component(dpg.mvLineSeries):
                dpg.add_theme_color(dpg.mvPlotCol_Line, (255, 205, 95, 230), category=dpg.mvThemeCat_Plots)


def _render_account_analysis_panel(
    force_rebuild: bool = True,
    preloaded_rep: Optional[dict] = None,
    preloaded_params: Optional[tuple] = None,
):
    global _LAST_ANA_CANVAS_SIG, _ANA_CUR_PARAMS
    if not dpg.does_item_exist("pt_ana_right_canvas"):
        return
    _ensure_ana_plot_themes()

    src_lbl = str(dpg.get_value("pt_ana_src_combo") or "")
    source_mode = "strategy_60d" if "60日" in src_lbl else ("strategy_10d" if "10日量化" in src_lbl else "paper_account")
    view_mode = str(dpg.get_value("pt_ana_view_radio") or "曲线图")
    unit_lbl = str(dpg.get_value("pt_ana_unit_radio") or "金额(元)")
    use_pct = "收益率" in unit_lbl

    y_str = str(dpg.get_value("pt_ana_year_combo") or "2026年").replace("年", "")
    m_str = str(dpg.get_value("pt_ana_month_combo") or "11月").replace("月", "")
    yr = int(y_str) if y_str.isdigit() else 2026
    mo = int(m_str) if m_str.isdigit() else 11
    _ANA_CUR_PARAMS = (source_mode, yr, mo)

    if preloaded_rep is not None and preloaded_params == (source_mode, yr, mo):
        rep = preloaded_rep
    else:
        rep = pb.get_account_analysis_report(source_mode=source_mode, year=yr, month=mo)
    kpi = rep["kpi"]

    # 1) 更新左侧中信证券式 KPI 与分项收益看板 (移除无同行真实数据支撑的固定公式超越百分比，仅展示真实指数超额对比)
    ex_sh = kpi["excess_sh_pct"]
    ex_hs = kpi["excess_hs300_pct"]
    head_txt = (
        f"跑赢上证 {ex_sh:+.2f}%  |  较沪深300 {ex_hs:+.2f}%"
        if ex_sh >= 0
        else f"较上证指数 {ex_sh:+.2f}%  |  较沪深300 {ex_hs:+.2f}%"
    )
    dpg.set_value("pt_ana_headline_lbl", head_txt)
    dpg.configure_item("pt_ana_headline_lbl", color=RED if ex_sh >= 0 else GREEN)

    my_r = kpi["my_ret_pct"]
    sh_r = kpi["sh_ret_pct"]
    hs_r = kpi["hs300_ret_pct"]
    dpg.set_value("pt_ana_my_ret_lbl", f"{my_r:+.2f}%")
    dpg.configure_item("pt_ana_my_ret_lbl", color=RED if my_r >= 0 else GREEN)
    dpg.set_value("pt_ana_sh_ret_lbl", f"{sh_r:+.2f}%")
    dpg.configure_item("pt_ana_sh_ret_lbl", color=RED if sh_r >= 0 else GREEN)
    dpg.set_value("pt_ana_hs300_ret_lbl", f"{hs_r:+.2f}%")
    dpg.configure_item("pt_ana_hs300_ret_lbl", color=RED if hs_r >= 0 else GREEN)

    eq_pnl = kpi["equity_pnl_yuan"]
    bd_pnl = kpi["bond_pnl_yuan"]
    tot_pnl = kpi["total_pnl_yuan"]
    max_abs = max(1.0, abs(eq_pnl) + abs(bd_pnl))
    dpg.set_value("pt_ana_bar_stock", min(1.0, abs(eq_pnl) / max_abs))
    dpg.set_value("pt_ana_bar_bond", min(1.0, abs(bd_pnl) / max_abs))
    dpg.set_value("pt_ana_stock_pnl_lbl", f"{eq_pnl:+,.2f}")
    dpg.configure_item("pt_ana_stock_pnl_lbl", color=RED if eq_pnl > 0 else (GREEN if eq_pnl < 0 else GRAY))
    dpg.set_value("pt_ana_bond_pnl_lbl", f"{bd_pnl:+,.2f}")
    dpg.configure_item("pt_ana_bond_pnl_lbl", color=RED if bd_pnl > 0 else (GREEN if bd_pnl < 0 else GRAY))
    dpg.set_value("pt_ana_tot_pnl_lbl", f"{tot_pnl:+,.2f}")
    dpg.configure_item("pt_ana_tot_pnl_lbl", color=RED if tot_pnl > 0 else (GREEN if tot_pnl < 0 else GRAY))
    dpg.set_value(
        "pt_ana_asset_span_lbl",
        f"期初资产: {kpi['init_asset']:,.2f} 元  ->  当前资产: {kpi['end_asset']:,.2f} 元",
    )

    # 2) 检查右侧画布是否需要重建：
    # 若是后台 5 秒定时轮询 (force_rebuild=False) 且当前视图与日期维度未变：
    #   - 曲线图模式下直接就地更新线条点集 (保留用户的鼠标滚轮缩放与拖拽视野！)
    #   - 日历/月历/年历模式下若数据未变则直接跳过重建
    cv = rep["curve"]
    dates = cv["dates"]
    canvas_sig = (source_mode, view_mode, use_pct, yr, mo, tuple(dates), round(tot_pnl, 1))
    has_children = bool(dpg.get_item_children("pt_ana_right_canvas", 1))

    if not force_rebuild and has_children:
        if view_mode == "曲线图" and _LAST_ANA_CANVAS_SIG and _LAST_ANA_CANVAS_SIG[:6] == canvas_sig[:6]:
            if dpg.does_item_exist("pt_ana_series_my"):
                xs = list(range(len(dates)))
                dpg.set_value("pt_ana_series_my", [xs, cv["my_ret_pct"]])
                dpg.set_value("pt_ana_series_sh", [xs, cv["sh_ret_pct"]])
                dpg.set_value("pt_ana_series_hs", [xs, cv["hs300_ret_pct"]])
            return
        if canvas_sig == _LAST_ANA_CANVAS_SIG:
            return

    _LAST_ANA_CANVAS_SIG = canvas_sig

    # 3) 渲染右侧主画布
    dpg.delete_item("pt_ana_right_canvas", children_only=True)
    CELL_BG_POS = (88, 30, 38, 195)   # 盈利暖红背景
    CELL_BG_NEG = (22, 72, 52, 195)   # 亏损冷绿背景
    CELL_BG_EMPTY = (36, 40, 48, 120)

    if view_mode == "曲线图":
        xs = list(range(len(dates)))
        my_ys = cv["my_ret_pct"]
        sh_ys = cv["sh_ret_pct"]
        hs_ys = cv["hs300_ret_pct"]
        with dpg.plot(
            label="收益率走势对比 (红线:我的账户 vs 蓝线:上证指数 vs 金线:沪深300)",
            height=-1, width=-1, parent="pt_ana_right_canvas",
        ):
            dpg.add_plot_legend()
            xa = dpg.add_plot_axis(dpg.mvXAxis, label="")
            if dates:
                step_t = max(1, len(dates) // 7)
                ticks = tuple((dates[i][-5:], float(i)) for i in range(0, len(dates), step_t))
                if (len(dates) - 1) % step_t != 0:
                    ticks = ticks + ((dates[-1][-5:], float(len(dates) - 1)),)
                dpg.set_axis_ticks(xa, ticks)
            with dpg.plot_axis(dpg.mvYAxis, label="累计收益率 (%)") as ya:
                s1 = dpg.add_line_series(xs, my_ys, label="我的账户收益率%", parent=ya, tag="pt_ana_series_my")
                s2 = dpg.add_line_series(xs, sh_ys, label="上证指数涨跌幅%", parent=ya, tag="pt_ana_series_sh")
                s3 = dpg.add_line_series(xs, hs_ys, label="沪深300涨跌幅%", parent=ya, tag="pt_ana_series_hs")
                dpg.bind_item_theme(s1, "theme_line_my_red")
                dpg.bind_item_theme(s2, "theme_line_sh_blue")
                dpg.bind_item_theme(s3, "theme_line_hs_gold")

    elif view_mode == "日历图":
        dpg.add_text(
            f"【{yr}年{mo:02d}月 每日收益日历图】 (单位: {'收益率%' if use_pct else '人民币元'} · 红底为正收益日 / 绿底为负收益日)",
            color=BLUE, parent="pt_ana_right_canvas",
        )
        grid = rep["daily_calendar"]
        with dpg.table(
            header_row=True, policy=dpg.mvTable_SizingStretchSame,
            borders_innerH=True, borders_innerV=True, borders_outerH=True, borders_outerV=True,
            height=-1, parent="pt_ana_right_canvas", tag="pt_cal_daily_tbl",
        ):
            for wd_lbl in ("周一", "周二", "周三", "周四", "周五", "周六", "周日"):
                dpg.add_table_column(label=wd_lbl)
            for r_idx, wk_row in enumerate(grid):
                with dpg.table_row():
                    for c_idx, cell in enumerate(wk_row):
                        d_num = cell.get("day", 0)
                        if d_num == 0:
                            dpg.add_text("")
                            continue
                        if cell.get("has_data"):
                            val = cell["ret_pct"] if use_pct else cell["pnl_yuan"]
                            v_str = f"{val:+.2f}%" if use_pct else f"{val:+,.2f}"
                            v_col = (255, 120, 120, 255) if val > 0 else ((95, 235, 155, 255) if val < 0 else GRAY)
                            with dpg.group():
                                dpg.add_text(f"{d_num:02d}日", color=(220, 225, 235))
                                dpg.add_text(v_str, color=v_col)
                            bg = CELL_BG_POS if val > 0 else (CELL_BG_NEG if val < 0 else CELL_BG_EMPTY)
                            dpg.highlight_table_cell("pt_cal_daily_tbl", r_idx, c_idx, bg)
                        else:
                            with dpg.group():
                                dpg.add_text(f"{d_num:02d}日", color=(110, 115, 125))
                                dpg.add_text("--", color=(85, 90, 100))

    elif view_mode == "月历图":
        dpg.add_text(
            f"【{yr}年 1月~12月 月度投资账单日历】 (点击任意月份可下钻查看当月每日日历图)",
            color=BLUE, parent="pt_ana_right_canvas",
        )
        m_cards = rep["monthly_calendar"]
        with dpg.table(
            header_row=False, policy=dpg.mvTable_SizingStretchSame,
            borders_innerH=True, borders_innerV=True, borders_outerH=True, borders_outerV=True,
            height=-1, parent="pt_ana_right_canvas", tag="pt_cal_monthly_tbl",
        ):
            for _ in range(4):
                dpg.add_table_column()
            for r_idx in range(3):
                with dpg.table_row():
                    for c_idx in range(4):
                        mc = m_cards[r_idx * 4 + c_idx]
                        m_num = mc["month"]
                        if mc["has_data"]:
                            val = mc["ret_pct"] if use_pct else mc["pnl_yuan"]
                            v_str = f"{val:+.2f}%" if use_pct else f"{val:+,.2f}"
                            sub_s = f"({mc['pnl_yuan']:+,.0f}元)" if use_pct else f"({mc['ret_pct']:+.2f}%·赢{mc['win_days']}天)"
                            v_col = (255, 120, 120, 255) if val > 0 else ((95, 235, 155, 255) if val < 0 else GRAY)
                            with dpg.group():
                                dpg.add_button(
                                    label=f"{m_num}月  [看日历]", width=-1, height=20,
                                    user_data=("日历图", yr, m_num),
                                    callback=_on_click_cal_Jump,
                                )
                                dpg.add_text(f" {v_str}", color=v_col)
                                dpg.add_text(f" {sub_s}", color=GRAY)
                            bg = CELL_BG_POS if val > 0 else (CELL_BG_NEG if val < 0 else CELL_BG_EMPTY)
                            dpg.highlight_table_cell("pt_cal_monthly_tbl", r_idx, c_idx, bg)
                        else:
                            with dpg.group():
                                dpg.add_text(f" {m_num}月", color=GRAY)
                                dpg.add_text(" --", color=(100, 105, 115))
                            dpg.highlight_table_cell("pt_cal_monthly_tbl", r_idx, c_idx, CELL_BG_EMPTY)

    elif view_mode == "年历图":
        dpg.add_text(
            "【2021年~2026年 年度收益账单总览】 (点击任意年份可下钻查看当年 1~12 月月历图)",
            color=BLUE, parent="pt_ana_right_canvas",
        )
        y_cards = rep["yearly_calendar"]
        n_cols = 3
        n_rows = max(1, (len(y_cards) + n_cols - 1) // n_cols)
        with dpg.table(
            header_row=False, policy=dpg.mvTable_SizingStretchSame,
            borders_innerH=True, borders_innerV=True, borders_outerH=True, borders_outerV=True,
            height=-1, parent="pt_ana_right_canvas", tag="pt_cal_yearly_tbl",
        ):
            for _ in range(n_cols):
                dpg.add_table_column()
            for r_idx in range(n_rows):
                with dpg.table_row():
                    for c_idx in range(n_cols):
                        idx = r_idx * n_cols + c_idx
                        if idx >= len(y_cards):
                            dpg.add_text("")
                            continue
                        yc = y_cards[idx]
                        y_num = yc["year"]
                        if yc["has_data"]:
                            val = yc["ret_pct"] if use_pct else yc["pnl_yuan"]
                            v_str = f"{val:+.2f}%" if use_pct else f"{val:+,.2f} 元"
                            sub_s = f"折合 {yc['pnl_yuan']:+,.0f} 元" if use_pct else f"收益率 {yc['ret_pct']:+.2f}% ({yc['n_days']}期)"
                            v_col = (255, 120, 120, 255) if val > 0 else ((95, 235, 155, 255) if val < 0 else GRAY)
                            with dpg.group():
                                dpg.add_button(
                                    label=f"{y_num}年  [看1~12月账单]", width=-1, height=22,
                                    user_data=("月历图", y_num, None),
                                    callback=_on_click_cal_Jump,
                                )
                                dpg.add_text(f" {v_str}", color=v_col)
                                dpg.add_text(f" {sub_s}", color=GRAY)
                            bg = CELL_BG_POS if val > 0 else (CELL_BG_NEG if val < 0 else CELL_BG_EMPTY)
                            dpg.highlight_table_cell("pt_cal_yearly_tbl", r_idx, c_idx, bg)
                        else:
                            with dpg.group():
                                dpg.add_text(f" {y_num}年", color=GRAY)
                                dpg.add_text(" -- (未开户/无数据)", color=(100, 105, 115))
                            dpg.highlight_table_cell("pt_cal_yearly_tbl", r_idx, c_idx, CELL_BG_EMPTY)


def _on_run_autopilot_now():
    """后台立即演练/执行今日全套 5 阶段 AI 自动值守流程，并在完成后切换到值守日志 Tab。"""
    if dpg.does_item_exist("pt_ap_run_now_btn"):
        dpg.configure_item("pt_ap_run_now_btn", enabled=False)
    if dpg.does_item_exist("pt_status_bar"):
        dpg.set_value("pt_status_bar", "正在执行全天 5 阶段 AI 自动值守演练 (09:28早盘清弱 -> 盘中保本锁利 -> 14:40尾盘AI证伪建仓 -> 14:54债券ETF归集 -> 15:02收盘日报)...")

    def worker():
        res = ap.run_full_cycle_now(unlock_t1_first=True)

        def _done():
            if dpg.does_item_exist("pt_ap_run_now_btn"):
                dpg.configure_item("pt_ap_run_now_btn", enabled=True)
            if dpg.does_item_exist("pt_status_bar"):
                dpg.set_value("pt_status_bar", f"[√] 全天 5 阶段 AI 自动值守执行完毕！{res.get('stage3_tail_buy', '')} | {res.get('stage5_close_review', '')}")
            if dpg.does_item_exist("pt_bottom_tabs") and dpg.does_item_exist("pt_tab_autopilot"):
                try:
                    dpg.set_value("pt_bottom_tabs", "pt_tab_autopilot")
                except Exception:
                    pass
            refresh_ui()
            if _ON_TRADE_CHANGED:
                _ON_TRADE_CHANGED(None)

        _dispatch_ui(_done)

    threading.Thread(target=worker, daemon=True).start()


def _on_run_chaos_selftest():
    """后台运行 7 大极端故障注入与防失控闸门压测（沙箱快照无损还原），并在值守日志与状态栏展示结果。"""
    if dpg.does_item_exist("pt_ap_chaos_btn"):
        dpg.configure_item("pt_ap_chaos_btn", enabled=False)
    if dpg.does_item_exist("pt_status_bar"):
        dpg.set_value("pt_status_bar", "正在运行 7 大极端故障注入自检 (断网/脏数据/15s幂等/8线程CAS/AI断连幻觉/水下飞刀/熔断)...")

    def worker():
        res = ap.run_chaos_failsafe_selftest()

        def _done():
            if dpg.does_item_exist("pt_ap_chaos_btn"):
                dpg.configure_item("pt_ap_chaos_btn", enabled=True)
            if dpg.does_item_exist("pt_status_bar"):
                dpg.set_value("pt_status_bar", res.get("summary", ""))
            if dpg.does_item_exist("pt_bottom_tabs") and dpg.does_item_exist("pt_tab_autopilot"):
                try:
                    dpg.set_value("pt_bottom_tabs", "pt_tab_autopilot")
                except Exception:
                    pass
            refresh_ui()

        _dispatch_ui(_done)

    threading.Thread(target=worker, daemon=True).start()


def _on_sync_nav_and_ab():
    """后台同步今日净值快照并实时拉取行情结算 A/B 四组前向归因对照表。"""
    if dpg.does_item_exist("pt_ab_sync_btn"):
        dpg.configure_item("pt_ab_sync_btn", enabled=False)
    if dpg.does_item_exist("pt_status_bar"):
        dpg.set_value("pt_status_bar", "正在同步今日模拟账户净值曲线并实时拉取行情结算 A/B 四组前向归因对照沙箱...")

    def worker():
        nav_r = pb.record_daily_nav_snapshot()
        cur_hz = int((ap.get_autopilot_status(log_limit=1) or {}).get("horizon") or 60)
        ab_r = pb.record_and_evaluate_ab_groups(horizon=cur_hz)

        def _done():
            if dpg.does_item_exist("pt_ab_sync_btn"):
                dpg.configure_item("pt_ab_sync_btn", enabled=True)
            if dpg.does_item_exist("pt_status_bar"):
                gs_str = " | ".join(f"{g['group_id'][0]}组:{g['avg_ret_pct']:+.2f}%" for g in (ab_r.get("group_summary") or []))
                dpg.set_value("pt_status_bar", f"[√] 净值快照与 A/B 四组归因已更新！最新净值={nav_r.get('latest_nav', 1.0):.4f} | {gs_str}")
            refresh_ui()

        _dispatch_ui(_done)

    threading.Thread(target=worker, daemon=True).start()


def _ensure_one_click_modal():
    """创建『★ 一键按系统建议买入/卖出』实时盘口核验与批量执行弹窗。"""
    if dpg.does_item_exist("pt_oneclick_win"):
        return
    with dpg.window(
        label="★ 今日系统建议一键买卖执行单 (实时盘口询价 + 自动增量同步K线)",
        tag="pt_oneclick_win",
        width=940, height=500,
        pos=(190, 140),
        show=False,
        modal=False,
        no_collapse=True,
    ):
        with dpg.group(horizontal=True):
            dpg.add_text("选股池来源:", color=GOLD)
            dpg.add_combo(
                ["自动(优先AI选股池,否则今日共振池)", "今日高胜率共振池", "当前AI智能选股结果池"],
                default_value="自动(优先AI选股池,否则今日共振池)",
                width=225, tag="pt_oc_source_combo",
                callback=lambda s, a: _refresh_one_click_plan(),
            )
            dpg.add_text(" 买入只数:")
            dpg.add_combo(
                ["前 3 只", "前 5 只", "前 8 只", "前 10 只", "前 14 只"],
                default_value="前 14 只", width=82, tag="pt_oc_cnt_combo",
                callback=lambda s, a: _refresh_one_click_plan(),
            )
            dpg.add_text(" 单只仓位:")
            dpg.add_combo(
                ["每只 2.2% 仓位(V4)", "每只 3.5% 仓位", "每只 10% 仓位", "每只 15% 仓位", "每只 20% 仓位"],
                default_value="每只 2.2% 仓位(V4)", width=132, tag="pt_oc_pct_combo",
                callback=lambda s, a: _refresh_one_click_plan(),
            )
            dpg.add_checkbox(
                label="严格受红灯0仓位限制", tag="pt_oc_strict_gate",
                default_value=False,
                callback=lambda s, a: _refresh_one_click_plan(),
            )
            dpg.add_button(
                label="重新实时询价", width=102, height=24,
                callback=lambda: _refresh_one_click_plan(),
            )

        dpg.add_text("正在实时拉取候选股与持仓股最新盘口价格并增量更新日线...", tag="pt_oc_summary_lbl", color=BLUE, wrap=910)
        dpg.add_text("", tag="pt_oc_gate_lbl", color=GOLD, wrap=910)

        with dpg.table(
            tag="pt_oc_table", header_row=True, resizable=True,
            policy=dpg.mvTable_SizingStretchProp, height=325, scrollY=True, freeze_rows=1,
        ):
            for col in (
                "执行", "方向", "代码", "名称", "本地旧价 → 实时最新价(涨跌%)",
                "委托实价", "委托股数", "预计金额(元)", "实时止损 / 止盈", "系统建议依据 / 命中形态",
            ):
                dpg.add_table_column(label=col)

        dpg.add_text("", tag="pt_oc_result_lbl", color=GOLD, wrap=910)
        dpg.add_separator()
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="★ 确认一键全部下单 (按实时价执行)", tag="pt_oc_exec_btn",
                width=245, height=32,
                callback=_execute_one_click_modal,
            )
            dpg.add_button(
                label="模拟跨日解锁T+1并重算卖出", width=185, height=32,
                callback=lambda: (pb.unlock_t1_for_test(), _refresh_one_click_plan(), refresh_ui()),
            )
            dpg.add_button(
                label="跳转至交易中心查看持仓", width=175, height=32,
                callback=lambda: (
                    dpg.configure_item("pt_oneclick_win", show=False),
                    dpg.set_value("main_tabs", "tab_paper_trade") if dpg.does_item_exist("main_tabs") and dpg.does_item_exist("tab_paper_trade") else None,
                    refresh_ui(),
                ),
            )
            dpg.add_button(
                label="关闭窗口", width=95, height=32,
                callback=lambda: dpg.configure_item("pt_oneclick_win", show=False),
            )


def open_one_click_modal():
    """弹出『★ 今日系统建议一键买卖执行单』窗口并立即拉取实时盘口生成买卖方案。"""
    _ensure_one_click_modal()
    dpg.configure_item("pt_oneclick_win", show=True)
    dpg.focus_item("pt_oneclick_win")
    _refresh_one_click_plan()


def _refresh_one_click_plan():
    """后台实时拉取持仓与候选池最新盘口价格、增量更新K线，并生成一键买卖预览表。"""
    global _CUR_OC_PLAN
    if not dpg.does_item_exist("pt_oneclick_win"):
        return

    src_raw = dpg.get_value("pt_oc_source_combo") if dpg.does_item_exist("pt_oc_source_combo") else "自动"
    src_mode = "ai" if "AI智能" in src_raw else ("picks" if "共振池" in src_raw and "自动" not in src_raw else "auto")

    cnt_raw = dpg.get_value("pt_oc_cnt_combo") if dpg.does_item_exist("pt_oc_cnt_combo") else "前 14 只"
    max_cnt = 14 if "14" in cnt_raw else (10 if "10" in cnt_raw else (8 if "8" in cnt_raw else (3 if "3" in cnt_raw else 5)))

    pct_raw = dpg.get_value("pt_oc_pct_combo") if dpg.does_item_exist("pt_oc_pct_combo") else "每只 2.2% 仓位(V4)"
    per_pct = 2.2 if "2.2" in pct_raw else (3.5 if "3.5" in pct_raw else (15.0 if "15" in pct_raw else (20.0 if "20" in pct_raw else 10.0)))

    strict_gate = bool(dpg.get_value("pt_oc_strict_gate")) if dpg.does_item_exist("pt_oc_strict_gate") else False

    from app.ui import probability_desk
    ctx = probability_desk.get_trade_plan_context(source=src_mode)
    cands = ctx["candidates"]
    pool_lbl = ctx["pool_label"]
    horizon = ctx["horizon"]
    pos_cap_pct = ctx["pos_cap_pct"]
    reg_cn = ctx["regime_cn"]

    if dpg.does_item_exist("pt_oc_summary_lbl"):
        dpg.set_value("pt_oc_summary_lbl", f"正在从腾讯实时盘口拉取【当前持仓 + {pool_lbl}】最新价格并增量同步本地K线...")
    if dpg.does_item_exist("pt_oc_result_lbl"):
        dpg.set_value("pt_oc_result_lbl", "")

    def worker():
        global _CUR_OC_PLAN
        plan = pb.build_one_click_plan(
            candidate_rows=cands,
            horizon=horizon,
            max_buy_count=max_cnt,
            per_stock_pct=per_pct,
            strict_regime_gate=strict_gate,
            regime_pos_cap_pct=pos_cap_pct,
        )
        all_items = list(plan.get("sell_plan") or []) + list(plan.get("buy_plan") or [])
        _CUR_OC_PLAN = all_items

        def _render():
            # 同步刷新作战台表格使更新后的实时价格立即可见
            try:
                for it in all_items:
                    if it["direction"] == "BUY":
                        probability_desk.update_single_row_live(
                            it["code"], it["live_price"], 0.0, it["stop_loss"], it["take_profit"]
                        )
            except Exception:
                pass

            n_sell = len(plan.get("sell_plan") or [])
            n_buy = len(plan.get("buy_plan") or [])
            dpg.set_value(
                "pt_oc_summary_lbl",
                f"[√] 已实时增量更新 {plan.get('quotes_synced', 0)} 只股票最新K线 | 来源: 【{pool_lbl}】 ({reg_cn}) | "
                f"建议卖出 {n_sell} 笔 (预计回笼 {plan['est_sell_cash']:,.2f} 元) | "
                f"建议买入 {n_buy} 笔 (预计动用 {plan['est_buy_cash']:,.2f} 元) | "
                f"执行后预计剩余可用现金: {plan['rem_cash']:,.2f} 元",
            )
            dpg.set_value("pt_oc_gate_lbl", plan.get("gate_note") or "")

            if dpg.does_item_exist("pt_oc_table"):
                for r_id in dpg.get_item_children("pt_oc_table", 1) or []:
                    dpg.delete_item(r_id)
                for idx, it in enumerate(all_items):
                    is_buy = it["direction"] == "BUY"
                    exec_ok = bool(it.get("executable", True))
                    old_p = float(it.get("old_price") or it["live_price"])
                    live_p = float(it["live_price"])
                    chg = float(it.get("chg_pct") or 0.0)
                    p_col = RED if chg > 0 else (GREEN if chg < 0 else GRAY)
                    cmp_s = (
                        f"{old_p:.2f} → {live_p:.2f} ({chg:+.2f}%)"
                        if abs(old_p - live_p) >= 0.01
                        else f"实时 {live_p:.2f} ({chg:+.2f}%)"
                    )
                    with dpg.table_row(parent="pt_oc_table"):
                        dpg.add_checkbox(
                            tag=f"pt_oc_chk_{idx}",
                            default_value=exec_ok,
                            enabled=exec_ok,
                        )
                        with dpg.group(horizontal=True):
                            ui_icons.add_icon("buy" if is_buy else "sell", size=16)
                            dpg.add_text("买入" if is_buy else "卖出", color=RED if is_buy else GREEN)
                        dpg.add_text(it["code"])
                        dpg.add_text(it["name"][:10])
                        dpg.add_text(cmp_s, color=p_col)
                        dpg.add_text(f"{it['order_price']:.2f}", color=GOLD)
                        dpg.add_text(f"{it['order_qty']:,}股")
                        dpg.add_text(f"{it['est_amount']:,.2f}")
                        sl_s = f"{it['stop_loss']:.2f}" if it.get("stop_loss", 0) > 0 else "—"
                        tp_s = f"{it['take_profit']:.2f}" if it.get("take_profit", 0) > 0 else "—"
                        dpg.add_text(f"损{sl_s} / 盈{tp_s}", color=BLUE)
                        dpg.add_text(it.get("reason", ""), color=RED if not is_buy else (180, 215, 255))

        _dispatch_ui(_render)

    threading.Thread(target=worker, daemon=True).start()


def _execute_one_click_modal():
    """读取用户在『一键买卖执行单』中勾选的指令，按实时价格一键批量下单并成交。"""
    global _CUR_OC_PLAN
    if not _CUR_OC_PLAN:
        if dpg.does_item_exist("pt_oc_result_lbl"):
            dpg.set_value("pt_oc_result_lbl", "[!] 当前没有可执行的建议委托单")
        return

    chosen = []
    for idx, it in enumerate(_CUR_OC_PLAN):
        chk_tag = f"pt_oc_chk_{idx}"
        is_checked = bool(dpg.get_value(chk_tag)) if dpg.does_item_exist(chk_tag) else bool(it.get("executable", True))
        if is_checked and it.get("executable", True):
            chosen.append(it)

    if not chosen:
        if dpg.does_item_exist("pt_oc_result_lbl"):
            dpg.set_value("pt_oc_result_lbl", "[!] 请至少勾选一笔要执行的买卖指令")
        return

    res = pb.execute_one_click_plan(chosen)
    summary_msg = f"[√] 一键执行完毕：成功成交/挂单 {res['filled']} 笔，失败 {res['failed']} 笔  |  " + " ； ".join(res["logs"][:3])
    if dpg.does_item_exist("pt_oc_result_lbl"):
        dpg.set_value("pt_oc_result_lbl", summary_msg)
    if dpg.does_item_exist("pt_status_bar"):
        dpg.set_value("pt_status_bar", summary_msg)

    refresh_ui()
    _refresh_one_click_plan()
    if _ON_TRADE_CHANGED:
        try:
            _ON_TRADE_CHANGED(None)
        except Exception:
            pass

