r"""
UI 层 - 全局系统设置中心 (System Settings Modal Dialog)
=========================================================
提供统一的可视化配置中心（持久化写入 G:\stock\config.json，保存即热生效）：
  1. 【AI 大模型与 API Key】：支持主流服务商一键预设(DeepSeek/OpenRouter/豆包/通义/硅基流动/GLM/OpenAI/本地Ollama)、
     API Key 明暗文切换、常用模型快捷选择与一键实测 AI 延迟；
  2. 【行情与付费数据源 (东财 / 腾讯 / Tushare / iFinD)】：
     支持切换主行情路由、绕过系统VPN代理开关、东方财富防限流 Cookie/Token、
     Tushare Pro 付费 Token、同花顺 iFinD 凭证，以及一键实测全数据源连通性与毫秒延迟；
  3. 【实盘/模拟交易通道与 Agent MCP】：
     支持切换全真模拟盘 vs 券商 QMT(xtquant) 实盘路径与账号、硬风控安全阀参数、以及一键注册 Agent MCP。
"""
from __future__ import annotations

import threading
from typing import Callable, Optional

import dearpygui.dearpygui as dpg

from app.ai import client as ai_client
from app.data import fetcher
from app.trade import paper_broker as pb
from app.ui import ui_icons

GOLD = (255, 210, 110, 255)
BLUE = (130, 200, 255, 255)
GREEN = (70, 215, 135, 255)
RED = (240, 85, 85, 255)
GRAY = (165, 170, 180, 255)

_POST_UI: Optional[Callable] = None
_ON_SAVED_CB: Optional[Callable] = None
_ONLINE_MODELS: list[str] = []


def _dispatch_ui(fn):
    if _POST_UI is not None:
        _POST_UI(fn)
    else:
        fn()


def init_settings_dialog(post_ui: Optional[Callable] = None, on_saved: Optional[Callable] = None):
    global _POST_UI, _ON_SAVED_CB
    _POST_UI = post_ui
    _ON_SAVED_CB = on_saved
    _ensure_dialog()


def open_settings_dialog(default_tab: Optional[str] = None):
    """打开顶部全局系统设置窗口，并从 config.json 加载最新值。"""
    _ensure_dialog()
    _load_values_into_ui()
    if default_tab and dpg.does_item_exist("cfg_tabs") and dpg.does_item_exist(default_tab):
        try:
            dpg.set_value("cfg_tabs", default_tab)
        except Exception:
            pass
    dpg.configure_item("sys_settings_win", show=True)
    dpg.focus_item("sys_settings_win")


def _ensure_dialog():
    if dpg.does_item_exist("sys_settings_win"):
        return

    preset_names = list(ai_client.AI_PROVIDER_PRESETS.keys())

    with dpg.window(
        label="系统设置中心 (AI 模型 API Key · 东财/付费数据源 · QMT实盘与风控)",
        tag="sys_settings_win",
        width=820,
        height=560,
        pos=(250, 120),
        show=False,
        modal=False,
        no_collapse=True,
    ):
        with dpg.group(horizontal=True):
            ui_icons.add_icon("settings", size=18)
            dpg.add_text("全局配置热更新中心 (修改后点击底部『保存并立即生效』自动写入 config.json，无需重启软件)", color=GOLD)

        with dpg.tab_bar(tag="cfg_tabs"):
            # ==================================================================
            # Tab 1: AI 大模型与 API Key 设置
            # ==================================================================
            with dpg.tab(label="AI 大模型与 API Key", tag="cfg_tab_ai"):
                dpg.add_spacer(height=4)
                with dpg.child_window(height=395, border=True):
                    with dpg.group(horizontal=True):
                        ui_icons.add_icon("ai", size=18)
                        dpg.add_text("1. 选择 AI 服务商预设 (自动填充接口地址与推荐模型)", color=BLUE)

                    with dpg.group(horizontal=True):
                        dpg.add_text("服务商预设:")
                        dpg.add_combo(
                            preset_names,
                            default_value="OpenRouter (聚合多模型)",
                            width=280,
                            tag="cfg_ai_provider",
                            callback=_on_ai_provider_change,
                        )
                        dpg.add_text("  请求超时(秒):")
                        dpg.add_input_int(
                            tag="cfg_ai_timeout", default_value=40, width=90, min_value=5, max_value=180, min_clamped=True, max_clamped=True,
                        )

                    dpg.add_spacer(height=4)
                    dpg.add_text("2. 接口地址 (Base URL，兼容所有 OpenAI /chat/completions 格式):", color=BLUE)
                    dpg.add_input_text(
                        tag="cfg_ai_base_url",
                        width=760,
                        hint="如 https://api.deepseek.com/v1 或 https://openrouter.ai/api/v1",
                    )

                    dpg.add_spacer(height=4)
                    with dpg.group(horizontal=True):
                        dpg.add_text("3. API Key 密钥 (保存在本地 config.json，绝不上传):", color=BLUE)
                        dpg.add_checkbox(
                            label="显示明文 Key",
                            tag="cfg_ai_show_key",
                            default_value=False,
                            callback=lambda s, a: dpg.configure_item("cfg_ai_api_key", password=not bool(a)),
                        )
                    dpg.add_input_text(
                        tag="cfg_ai_api_key",
                        width=760,
                        password=True,
                        hint="粘贴你的 sk-... API Key",
                    )

                    dpg.add_spacer(height=4)
                    with dpg.group(horizontal=True):
                        dpg.add_text("4. 模型选择 (支持手填、点热门标签、或从接口在线拉取 400+ 全量模型):", color=BLUE)
                        ui_icons.add_icon("refresh", size=16)
                        dpg.add_button(
                            label="从接口在线拉取全部可用模型",
                            tag="cfg_ai_fetch_models_btn",
                            width=195, height=22,
                            callback=lambda: _on_fetch_online_models(),
                        )
                        dpg.add_text("", tag="cfg_ai_models_cnt_lbl", color=GREEN)

                    with dpg.group(horizontal=True):
                        dpg.add_text("当前使用模型:")
                        dpg.add_input_text(
                            tag="cfg_ai_model",
                            width=300,
                            hint="如 deepseek/deepseek-chat",
                        )
                        dpg.add_text("  搜索/在线模型库:")
                        dpg.add_input_text(
                            tag="cfg_ai_model_filter",
                            width=125,
                            hint="搜 claude/qwen/free",
                            callback=lambda s, a: _filter_online_model_combo(a),
                        )
                        dpg.add_combo(
                            ["(点击上方『在线拉取』或直接展开选择)"],
                            default_value="(点击上方『在线拉取』或直接展开选择)",
                            width=225,
                            tag="cfg_ai_model_combo",
                            callback=lambda s, a: _on_pick_model_chip(s, a, a) if (a and not str(a).startswith("(")) else None,
                        )

                    with dpg.group(horizontal=True, tag="cfg_ai_model_chips"):
                        dpg.add_text("精选主力:", color=GRAY)
                    with dpg.group(horizontal=True, tag="cfg_ai_model_chips_2"):
                        dpg.add_text("更多热门:", color=GRAY)

                    dpg.add_spacer(height=8)
                    dpg.add_separator()
                    with dpg.group(horizontal=True):
                        ui_icons.add_icon("bolt", size=18)
                        dpg.add_button(
                            label="测试 AI 接口连通性与响应延迟",
                            tag="cfg_ai_test_btn",
                            width=220, height=28,
                            callback=_on_test_ai_conn,
                        )
                        dpg.add_text("点击测试验证当前 Key 与模型是否可用", tag="cfg_ai_test_lbl", color=GOLD, wrap=520)

            # ==================================================================
            # Tab 2: 行情与付费数据源设置 (东财 / 腾讯 / Tushare Pro / iFinD)
            # ==================================================================
            with dpg.tab(label="行情与付费数据源 (东财/Tushare)", tag="cfg_tab_ds"):
                dpg.add_spacer(height=4)
                with dpg.child_window(height=395, border=True):
                    with dpg.group(horizontal=True):
                        ui_icons.add_icon("chart_up", size=18)
                        dpg.add_text("1. 实时盘口、日线与基本面主数据源路由", color=BLUE)

                    with dpg.group(horizontal=True):
                        dpg.add_text("实时行情与K线主源:")
                        dpg.add_combo(
                            [
                                "腾讯财经 (qt.gtimg.cn · 极速推荐)",
                                "东方财富 (push2/datacenter · 需Cookie防限流)",
                                "Tushare Pro (付费专业高速源)",
                                "新浪财经 (hq.sinajs.cn · 备用源)",
                            ],
                            default_value="腾讯财经 (qt.gtimg.cn · 极速推荐)",
                            width=290,
                            tag="cfg_ds_quote_primary",
                        )
                        dpg.add_text("  财报与事件源:")
                        dpg.add_combo(
                            [
                                "东方财富数据中心 (datacenter · 深度季报)",
                                "Tushare Pro (付费专业财报源)",
                            ],
                            default_value="东方财富数据中心 (datacenter · 深度季报)",
                            width=260,
                            tag="cfg_ds_funda_primary",
                        )

                    with dpg.group(horizontal=True):
                        dpg.add_checkbox(
                            label="强制绕过系统 VPN/代理直连国内行情源 (强烈推荐勾选，防止开代理导致东财/腾讯断连)",
                            tag="cfg_ds_bypass_proxy",
                            default_value=True,
                        )
                        dpg.add_text("  并发线程:")
                        dpg.add_input_int(tag="cfg_ds_workers", default_value=10, width=75, min_value=2, max_value=24, min_clamped=True, max_clamped=True)

                    dpg.add_spacer(height=4)
                    dpg.add_separator()
                    with dpg.group(horizontal=True):
                        ui_icons.add_icon("star", size=18)
                        dpg.add_text("2. 东方财富 & 付费专业数据源凭证 (Tushare Pro / 同花顺 iFinD / 东财 Cookie)", color=BLUE)

                    with dpg.group(horizontal=True):
                        dpg.add_text("Tushare Pro Token :")
                        dpg.add_input_text(
                            tag="cfg_ds_tushare_token", width=480, password=True,
                            hint="填入 Tushare Pro 32位/64位 Token，开启无限制专业日线与财务指标",
                        )
                        dpg.add_checkbox(
                            label="显示", default_value=False,
                            callback=lambda s, a: dpg.configure_item("cfg_ds_tushare_token", password=not bool(a)),
                        )

                    with dpg.group(horizontal=True):
                        dpg.add_text("东方财富 Cookie   :")
                        dpg.add_input_text(
                            tag="cfg_ds_em_cookie", width=480,
                            hint="可选：填入浏览器登录东方财富网后的 Cookie，解除东财 push2 高频限流",
                        )

                    with dpg.group(horizontal=True):
                        dpg.add_text("同花顺 iFinD Token:")
                        dpg.add_input_text(
                            tag="cfg_ds_ifind_token", width=480, password=True,
                            hint="可选：填入同花顺 iFinD / 聚宽 JQData 机构或个人付费授权 Token",
                        )
                        dpg.add_checkbox(
                            label="显示", default_value=False,
                            callback=lambda s, a: dpg.configure_item("cfg_ds_ifind_token", password=not bool(a)),
                        )

                    dpg.add_spacer(height=4)
                    dpg.add_separator()
                    with dpg.group(horizontal=True):
                        ui_icons.add_icon("refresh", size=18)
                        dpg.add_button(
                            label="一键实测全部数据源连通性与延迟",
                            tag="cfg_ds_test_btn",
                            width=235, height=26,
                            callback=_on_test_ds_conn,
                        )
                        dpg.add_text("点击检测腾讯、东财、天天基金与付费源当前网络延迟", tag="cfg_ds_test_lbl", color=GOLD)

                    with dpg.table(
                        tag="cfg_ds_test_table", header_row=True, resizable=True,
                        policy=dpg.mvTable_SizingStretchProp, height=130, scrollY=True,
                    ):
                        dpg.add_table_column(label="数据源名称", width_stretch=True, init_width_or_weight=0.35)
                        dpg.add_table_column(label="延迟(ms)", width_stretch=True, init_width_or_weight=0.15)
                        dpg.add_table_column(label="实测状态与诊断说明", width_stretch=True, init_width_or_weight=0.50)

            # ==================================================================
            # Tab 3: 交易通道 (模拟盘 / 中信QMT实盘) 与风控设置
            # ==================================================================
            with dpg.tab(label="交易通道 (QMT实盘) 与风控安全阀", tag="cfg_tab_trade"):
                dpg.add_spacer(height=4)
                with dpg.child_window(height=395, border=True):
                    with dpg.group(horizontal=True):
                        ui_icons.add_icon("bank", size=18)
                        dpg.add_text("1. 交易执行柜台通道切换 (全真模拟盘 vs 券商 miniQMT 实盘)", color=BLUE)

                    with dpg.group(horizontal=True):
                        dpg.add_text("当前激活通道:")
                        dpg.add_combo(
                            [
                                "全真模拟撮合 (Paper Broker · 本地实时撮合)",
                                "实盘券商 QMT (xtquant miniQMT · 需开通QMT极简模式)",
                            ],
                            default_value="全真模拟撮合 (Paper Broker · 本地实时撮合)",
                            width=380,
                            tag="cfg_tr_mode",
                        )

                    with dpg.group(horizontal=True):
                        dpg.add_text("QMT userdata_mini 路径:")
                        dpg.add_input_text(
                            tag="cfg_tr_qmt_path", width=520,
                            hint=r"如 D:\中信证券QMT实盘\userdata_mini (开通QMT后填写)",
                        )
                    with dpg.group(horizontal=True):
                        dpg.add_text("实盘资金账号 (Account):")
                        dpg.add_input_text(
                            tag="cfg_tr_qmt_acc", width=260,
                            hint="如 8881234567",
                        )

                    dpg.add_spacer(height=6)
                    dpg.add_separator()
                    with dpg.group(horizontal=True):
                        ui_icons.add_icon("shield", size=18)
                        dpg.add_text("2. 全局硬风控安全阀 (同时约束手动下单与 AI Agent MCP 下单)", color=BLUE)

                    with dpg.group(horizontal=True):
                        dpg.add_text("单笔买入最大占总资产比例 (%):")
                        dpg.add_input_float(
                            tag="cfg_tr_max_pct", default_value=25.0, width=100, step=5.0, format="%.1f",
                        )
                    dpg.add_checkbox(
                        label="一票否决硬拦截：凡触发大股东大额减持(>=1.5%)、业绩首亏暴雷或退市风险的股票，严禁买入",
                        tag="cfg_tr_block_veto", default_value=True,
                    )
                    dpg.add_checkbox(
                        label="盘中自动止损/止盈守护：持仓跌破预设 ATR 止损线或触及目标止盈线时自动挂单平仓",
                        tag="cfg_tr_auto_sltp", default_value=True,
                    )

                    dpg.add_spacer(height=4)
                    dpg.add_separator()
                    with dpg.group(horizontal=True):
                        ui_icons.add_icon("bolt", size=18)
                        dpg.add_text("3. 盘中异动/止损/转灯/建仓实时手机推送 (支持飞书 / 钉钉 / 企业微信 / iOS Bark Webhook)", color=BLUE)
                    with dpg.group(horizontal=True):
                        dpg.add_checkbox(label="启用推送", tag="cfg_tr_webhook_en", default_value=True)
                        dpg.add_input_text(
                            tag="cfg_tr_webhook_url", width=445,
                            hint="填入飞书/钉钉/企微群机器人 Webhook URL 或 iOS Bark 推送地址",
                        )
                        dpg.add_button(
                            label="发送测试推送到手机",
                            tag="cfg_tr_webhook_test_btn",
                            width=142, height=24,
                            callback=lambda: _on_test_webhook_btn(),
                        )
                    dpg.add_text("", tag="cfg_tr_webhook_lbl", color=GOLD)

                    dpg.add_spacer(height=4)
                    dpg.add_separator()
                    with dpg.group(horizontal=True):
                        ui_icons.add_icon("ai", size=18)
                        dpg.add_text("4. 跨平台 AI Agent MCP 通道注册 (Cursor / Claude / Windsurf)", color=BLUE)
                    with dpg.group(horizontal=True):
                        dpg.add_button(
                            label="一键注册 / 修复 Agent MCP 配置",
                            width=230, height=28,
                            callback=_on_register_mcp_btn,
                        )
                        dpg.add_text("已内置 10 大量化与交易 MCP 工具 (ashare-quant-trader)", tag="cfg_tr_mcp_lbl", color=GREEN)

        dpg.add_spacer(height=4)
        dpg.add_text("", tag="cfg_save_status_lbl", color=GOLD)
        dpg.add_separator()
        with dpg.group(horizontal=True):
            ui_icons.add_icon("shield", size=18)
            dpg.add_button(
                label="保存设置并立即生效",
                width=180, height=32,
                callback=_on_save_all_settings,
            )
            dpg.add_button(
                label="重新读取 config.json",
                width=145, height=32,
                callback=lambda: _load_values_into_ui(),
            )
            dpg.add_button(
                label="关闭窗口",
                width=100, height=32,
                callback=lambda: dpg.configure_item("sys_settings_win", show=False),
            )


def _on_pick_model_chip(sender, app_data, user_data):
    b_url = (dpg.get_value("cfg_ai_base_url") or "").strip() if dpg.does_item_exist("cfg_ai_base_url") else ""
    m_norm = ai_client.normalize_model_for_base_url(b_url, str(user_data or ""))
    if dpg.does_item_exist("cfg_ai_model"):
        dpg.set_value("cfg_ai_model", m_norm)
    if dpg.does_item_exist("cfg_ai_test_lbl"):
        dpg.set_value("cfg_ai_test_lbl", f"已切换为 {m_norm}，可点击左侧按钮测试连通性或直接保存")
        dpg.configure_item("cfg_ai_test_lbl", color=GOLD)


def _rebuild_model_chips(prov: str):
    if not dpg.does_item_exist("cfg_ai_model_chips"):
        return
    preset = ai_client.AI_PROVIDER_PRESETS.get(prov)
    models = list(preset[1]) if (preset and preset[1]) else [
        "deepseek/deepseek-chat",
        "deepseek/deepseek-r1",
        "tencent/hunyuan-a13b-instruct",
        "qwen/qwen-2.5-72b-instruct",
        "google/gemini-2.5-flash",
        "google/gemini-2.5-pro",
        "anthropic/claude-3.7-sonnet",
        "openai/gpt-4o-mini",
        "openai/gpt-4.1-mini",
        "x-ai/grok-3-mini-beta",
        "moonshotai/kimi-k3.1-pro",
    ]
    row1 = models[:5]
    row2 = models[5:11]

    dpg.delete_item("cfg_ai_model_chips", children_only=True)
    dpg.add_text("精选主力:", color=GRAY, parent="cfg_ai_model_chips")
    for m_slug in row1:
        dpg.add_button(
            label=m_slug, height=22, user_data=m_slug, parent="cfg_ai_model_chips",
            callback=_on_pick_model_chip,
        )

    if dpg.does_item_exist("cfg_ai_model_chips_2"):
        dpg.delete_item("cfg_ai_model_chips_2", children_only=True)
        if row2:
            dpg.add_text("更多热门:", color=GRAY, parent="cfg_ai_model_chips_2")
            for m_slug in row2:
                dpg.add_button(
                    label=m_slug, height=22, user_data=m_slug, parent="cfg_ai_model_chips_2",
                    callback=_on_pick_model_chip,
                )


def _filter_online_model_combo(kw: str = ""):
    global _ONLINE_MODELS
    if not dpg.does_item_exist("cfg_ai_model_combo"):
        return
    kw_low = (kw or "").strip().lower()
    base_list = _ONLINE_MODELS if _ONLINE_MODELS else [
        "deepseek/deepseek-chat", "deepseek/deepseek-r1", "tencent/hunyuan-a13b-instruct",
        "qwen/qwen-2.5-72b-instruct", "google/gemini-2.5-flash", "google/gemini-2.5-pro",
        "anthropic/claude-3.7-sonnet", "openai/gpt-4o-mini", "openai/gpt-4.1-mini",
        "x-ai/grok-3-mini-beta", "moonshotai/kimi-k3.1-pro",
    ]
    matched = [m for m in base_list if kw_low in m.lower()] if kw_low else base_list
    if not matched:
        matched = [f"(未找到含 '{kw}' 的模型)"]
    dpg.configure_item("cfg_ai_model_combo", items=matched[:250])
    dpg.set_value("cfg_ai_model_combo", matched[0])
    if kw_low and not matched[0].startswith("(") and dpg.does_item_exist("cfg_ai_models_cnt_lbl"):
        dpg.set_value("cfg_ai_models_cnt_lbl", f"匹配 {len(matched)}/{len(base_list)} 个模型")


def _on_fetch_online_models():
    """后台在线调用当前 Base URL 的 /models 接口，拉取全部 400+ 可用模型填充到下拉搜索框。"""
    if not dpg.does_item_exist("cfg_ai_base_url"):
        return
    b_url = (dpg.get_value("cfg_ai_base_url") or "").strip()
    a_key = (dpg.get_value("cfg_ai_api_key") or "").strip()
    if not b_url:
        return
    if dpg.does_item_exist("cfg_ai_models_cnt_lbl"):
        dpg.set_value("cfg_ai_models_cnt_lbl", "正在在线拉取模型列表...")

    def worker():
        global _ONLINE_MODELS
        models = ai_client.fetch_available_models(base_url=b_url, api_key=a_key, timeout=8.0)

        def _done():
            global _ONLINE_MODELS
            if models:
                _ONLINE_MODELS = models
                kw = dpg.get_value("cfg_ai_model_filter") if dpg.does_item_exist("cfg_ai_model_filter") else ""
                _filter_online_model_combo(kw or "")
                if dpg.does_item_exist("cfg_ai_models_cnt_lbl"):
                    dpg.set_value("cfg_ai_models_cnt_lbl", f"[√] 已拉取 {len(models)} 个在线模型")
            else:
                if dpg.does_item_exist("cfg_ai_models_cnt_lbl"):
                    dpg.set_value("cfg_ai_models_cnt_lbl", "使用内置精选列表")

        _dispatch_ui(_done)

    threading.Thread(target=worker, daemon=True).start()


def _on_ai_provider_change(sender, app_data):
    preset = ai_client.AI_PROVIDER_PRESETS.get(app_data)
    if not preset:
        return
    b_url, models = preset
    if b_url and dpg.does_item_exist("cfg_ai_base_url"):
        dpg.set_value("cfg_ai_base_url", b_url)
    if models and dpg.does_item_exist("cfg_ai_model"):
        dpg.set_value("cfg_ai_model", models[0])
    _rebuild_model_chips(app_data)
    _on_fetch_online_models()
    if dpg.does_item_exist("cfg_ai_test_lbl"):
        dpg.set_value("cfg_ai_test_lbl", f"已切换预设【{app_data}】，请点击左侧按钮实测连通性")
        dpg.configure_item("cfg_ai_test_lbl", color=GOLD)


def _load_values_into_ui():
    cfg = ai_client.load_full_config()
    ai_c = cfg.get("ai") or {}
    ds_c = cfg.get("datasource") or {}
    tr_c = cfg.get("trading") or {}

    b_url = str(ai_c.get("base_url") or "")
    prov = str(ai_c.get("provider") or "")
    if not prov or prov not in ai_client.AI_PROVIDER_PRESETS:
        for k, (u, _) in ai_client.AI_PROVIDER_PRESETS.items():
            if u and u in b_url:
                prov = k
                break
        if not prov:
            prov = "自定义 OpenAI 兼容接口"

    if dpg.does_item_exist("cfg_ai_provider"):
        dpg.set_value("cfg_ai_provider", prov)
    _rebuild_model_chips(prov)
    if dpg.does_item_exist("cfg_ai_base_url"):
        dpg.set_value("cfg_ai_base_url", b_url)
    if dpg.does_item_exist("cfg_ai_api_key"):
        dpg.set_value("cfg_ai_api_key", str(ai_c.get("api_key") or ""))
    if dpg.does_item_exist("cfg_ai_model"):
        m_norm = ai_client.normalize_model_for_base_url(b_url, str(ai_c.get("model") or ""))
        dpg.set_value("cfg_ai_model", m_norm)
    if dpg.does_item_exist("cfg_ai_timeout"):
        dpg.set_value("cfg_ai_timeout", int(ai_c.get("timeout") or 40))
    if dpg.does_item_exist("cfg_ai_test_lbl"):
        dpg.set_value("cfg_ai_test_lbl", "点击左侧按钮验证当前 Key 与模型是否可用")
        dpg.configure_item("cfg_ai_test_lbl", color=GOLD)
    if not _ONLINE_MODELS:
        _on_fetch_online_models()

    if dpg.does_item_exist("cfg_ds_quote_primary"):
        dpg.set_value("cfg_ds_quote_primary", str(ds_c.get("quote_primary") or "腾讯财经 (qt.gtimg.cn · 极速推荐)"))
    if dpg.does_item_exist("cfg_ds_funda_primary"):
        dpg.set_value("cfg_ds_funda_primary", str(ds_c.get("funda_primary") or "东方财富数据中心 (datacenter · 深度季报)"))
    if dpg.does_item_exist("cfg_ds_bypass_proxy"):
        dpg.set_value("cfg_ds_bypass_proxy", bool(ds_c.get("bypass_system_proxy", True)))
    if dpg.does_item_exist("cfg_ds_workers"):
        dpg.set_value("cfg_ds_workers", int(ds_c.get("max_workers") or 10))
    if dpg.does_item_exist("cfg_ds_tushare_token"):
        dpg.set_value("cfg_ds_tushare_token", str(ds_c.get("tushare_token") or ""))
    if dpg.does_item_exist("cfg_ds_em_cookie"):
        dpg.set_value("cfg_ds_em_cookie", str(ds_c.get("eastmoney_cookie") or ""))
    if dpg.does_item_exist("cfg_ds_ifind_token"):
        dpg.set_value("cfg_ds_ifind_token", str(ds_c.get("ifind_token") or ""))

    if dpg.does_item_exist("cfg_tr_qmt_path"):
        dpg.set_value("cfg_tr_qmt_path", str(tr_c.get("qmt_userdata_path") or ""))
    if dpg.does_item_exist("cfg_tr_qmt_acc"):
        dpg.set_value("cfg_tr_qmt_acc", str(tr_c.get("qmt_account_id") or ""))
    if dpg.does_item_exist("cfg_tr_max_pct"):
        dpg.set_value("cfg_tr_max_pct", float(tr_c.get("max_single_order_pct") or 25.0))
    if dpg.does_item_exist("cfg_tr_block_veto"):
        dpg.set_value("cfg_tr_block_veto", bool(tr_c.get("block_veto_stocks", True)))
    if dpg.does_item_exist("cfg_tr_auto_sltp"):
        dpg.set_value("cfg_tr_auto_sltp", bool(tr_c.get("auto_sl_tp", True)))
    if dpg.does_item_exist("cfg_tr_webhook_en"):
        dpg.set_value("cfg_tr_webhook_en", bool(tr_c.get("webhook_enabled", True)))
    if dpg.does_item_exist("cfg_tr_webhook_url"):
        dpg.set_value("cfg_tr_webhook_url", str(tr_c.get("webhook_url") or ""))


def _collect_ui_config() -> dict:
    b_url = (dpg.get_value("cfg_ai_base_url") or "").strip()
    m_raw = (dpg.get_value("cfg_ai_model") or "").strip()
    m_norm = ai_client.normalize_model_for_base_url(b_url, m_raw)
    if dpg.does_item_exist("cfg_ai_model") and m_norm != m_raw:
        dpg.set_value("cfg_ai_model", m_norm)
    return {
        "ai": {
            "provider": dpg.get_value("cfg_ai_provider") if dpg.does_item_exist("cfg_ai_provider") else "",
            "base_url": b_url,
            "api_key": (dpg.get_value("cfg_ai_api_key") or "").strip(),
            "model": m_norm,
            "timeout": int(dpg.get_value("cfg_ai_timeout") or 40),
        },
        "datasource": {
            "quote_primary": dpg.get_value("cfg_ds_quote_primary") or "腾讯财经 (qt.gtimg.cn · 极速推荐)",
            "funda_primary": dpg.get_value("cfg_ds_funda_primary") or "东方财富数据中心 (datacenter · 深度季报)",
            "bypass_system_proxy": bool(dpg.get_value("cfg_ds_bypass_proxy")),
            "max_workers": int(dpg.get_value("cfg_ds_workers") or 10),
            "tushare_token": (dpg.get_value("cfg_ds_tushare_token") or "").strip(),
            "eastmoney_cookie": (dpg.get_value("cfg_ds_em_cookie") or "").strip(),
            "ifind_token": (dpg.get_value("cfg_ds_ifind_token") or "").strip(),
        },
        "trading": {
            "broker_mode": dpg.get_value("cfg_tr_mode") or "全真模拟撮合 (Paper Broker · 本地实时撮合)",
            "qmt_userdata_path": (dpg.get_value("cfg_tr_qmt_path") or "").strip(),
            "qmt_account_id": (dpg.get_value("cfg_tr_qmt_acc") or "").strip(),
            "max_single_order_pct": float(dpg.get_value("cfg_tr_max_pct") or 25.0),
            "block_veto_stocks": bool(dpg.get_value("cfg_tr_block_veto")),
            "auto_sl_tp": bool(dpg.get_value("cfg_tr_auto_sltp")),
            "webhook_enabled": bool(dpg.get_value("cfg_tr_webhook_en")) if dpg.does_item_exist("cfg_tr_webhook_en") else True,
            "webhook_url": (dpg.get_value("cfg_tr_webhook_url") or "").strip() if dpg.does_item_exist("cfg_tr_webhook_url") else "",
        },
    }


def _on_save_all_settings():
    new_cfg = _collect_ui_config()
    ok = ai_client.save_full_config(new_cfg)
    fetcher.reload_datasource_config()
    pb.set_auto_sl_tp(bool(new_cfg["trading"]["auto_sl_tp"]))
    if dpg.does_item_exist("cfg_save_status_lbl"):
        if ok:
            dpg.set_value(
                "cfg_save_status_lbl",
                f"[√] 设置已保存到 config.json 并立即热生效！(当前AI模型: {new_cfg['ai']['model']} | 主行情源: {new_cfg['datasource']['quote_primary'][:12]})",
            )
            dpg.configure_item("cfg_save_status_lbl", color=GREEN)
        else:
            dpg.set_value("cfg_save_status_lbl", "[!] 保存 config.json 失败，请检查文件权限")
            dpg.configure_item("cfg_save_status_lbl", color=RED)
    if _ON_SAVED_CB:
        try:
            _ON_SAVED_CB(new_cfg)
        except Exception:
            pass


def _on_test_ai_conn():
    if dpg.does_item_exist("cfg_ai_test_btn"):
        dpg.configure_item("cfg_ai_test_btn", enabled=False)
    if dpg.does_item_exist("cfg_ai_test_lbl"):
        dpg.set_value("cfg_ai_test_lbl", "正在向 AI 模型发送连通性探针请求...")
        dpg.configure_item("cfg_ai_test_lbl", color=GOLD)

    b_url = (dpg.get_value("cfg_ai_base_url") or "").strip()
    a_key = (dpg.get_value("cfg_ai_api_key") or "").strip()
    m_name = (dpg.get_value("cfg_ai_model") or "").strip()

    def worker():
        res = ai_client.test_ai_connection(base_url=b_url, api_key=a_key, model=m_name, timeout=15.0)

        def _done():
            if dpg.does_item_exist("cfg_ai_test_btn"):
                dpg.configure_item("cfg_ai_test_btn", enabled=True)
            if dpg.does_item_exist("cfg_ai_test_lbl"):
                dpg.set_value("cfg_ai_test_lbl", res.get("msg", ""))
                dpg.configure_item("cfg_ai_test_lbl", color=GREEN if res.get("ok") else RED)

        _dispatch_ui(_done)

    threading.Thread(target=worker, daemon=True).start()


def _on_test_ds_conn():
    if dpg.does_item_exist("cfg_ds_test_btn"):
        dpg.configure_item("cfg_ds_test_btn", enabled=False)
    if dpg.does_item_exist("cfg_ds_test_lbl"):
        dpg.set_value("cfg_ds_test_lbl", "正在并发实测腾讯、东财数据中心、东财Push2、天天基金及Tushare接口...")

    ds_cfg = _collect_ui_config().get("datasource") or {}

    def worker():
        rows = ai_client.test_datasource_connections(ds_cfg)

        def _done():
            if dpg.does_item_exist("cfg_ds_test_btn"):
                dpg.configure_item("cfg_ds_test_btn", enabled=True)
            ok_cnt = sum(1 for r in rows if r.get("ok"))
            if dpg.does_item_exist("cfg_ds_test_lbl"):
                dpg.set_value("cfg_ds_test_lbl", f"测速完成：{ok_cnt}/{len(rows)} 个数据源连通正常")
            if dpg.does_item_exist("cfg_ds_test_table"):
                for rid in dpg.get_item_children("cfg_ds_test_table", 1) or []:
                    dpg.delete_item(rid)
                for r in rows:
                    col = GREEN if r.get("ok") else (GRAY if "未配置" in str(r.get("detail")) else RED)
                    with dpg.table_row(parent="cfg_ds_test_table"):
                        dpg.add_text(str(r.get("source") or ""))
                        dpg.add_text(f"{r.get('latency_ms', 0)} ms" if r.get("latency_ms") else "—", color=col)
                        dpg.add_text(str(r.get("detail") or ""), color=col)

        _dispatch_ui(_done)

    threading.Thread(target=worker, daemon=True).start()


def _on_register_mcp_btn():
    def worker():
        try:
            import register_mcp
            register_mcp.main()
            msg = "[√] 已成功将 ashare-quant-trader 注册到 Cursor / Claude / 通用配置模板！"
            ok = True
        except Exception as e:
            msg = f"[!] 注册异常: {e}"
            ok = False

        def _done():
            if dpg.does_item_exist("cfg_tr_mcp_lbl"):
                dpg.set_value("cfg_tr_mcp_lbl", msg)
                dpg.configure_item("cfg_tr_mcp_lbl", color=GREEN if ok else RED)

        _dispatch_ui(_done)

    threading.Thread(target=worker, daemon=True).start()


def _on_test_webhook_btn():
    url = (dpg.get_value("cfg_tr_webhook_url") or "").strip() if dpg.does_item_exist("cfg_tr_webhook_url") else ""
    if not url:
        if dpg.does_item_exist("cfg_tr_webhook_lbl"):
            dpg.set_value("cfg_tr_webhook_lbl", "[!] 请先输入飞书 / 钉钉 / 企业微信 / Bark 的 Webhook 地址")
            dpg.configure_item("cfg_tr_webhook_lbl", color=RED)
        return
    if dpg.does_item_exist("cfg_tr_webhook_lbl"):
        dpg.set_value("cfg_tr_webhook_lbl", "正在发送测试推送消息到手机...")
        dpg.configure_item("cfg_tr_webhook_lbl", color=GOLD)

    def worker():
        res = ai_client.send_webhook_notification(
            title="连通性测试",
            content="恭喜！您的 A-Share Probability 盘中实时止损、动态转灯与尾盘建仓手机推送通道已打通。",
            webhook_url=url,
            async_send=False,
        )

        def _done():
            if dpg.does_item_exist("cfg_tr_webhook_lbl"):
                dpg.set_value("cfg_tr_webhook_lbl", res.get("msg", ""))
                dpg.configure_item("cfg_tr_webhook_lbl", color=GREEN if res.get("ok") else RED)

        _dispatch_ui(_done)

    threading.Thread(target=worker, daemon=True).start()

