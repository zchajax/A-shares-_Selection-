#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
A-Share Probability 通用量化与交易 MCP Server (Universal Model Context Protocol Server)
========================================================================================
兼容所有主流 AI Agent 客户端（零第三方 MCP SDK 依赖，纯标准库 JSON-RPC 2.0 实现）：
  - Cursor IDE / Cursor Agent
  - Claude Desktop / Claude Code CLI
  - Windsurf / Codeium
  - Cline / Roo Code / Continue / Cherry Studio / Trae / OpenCode
  - 任意仅支持终端命令的 Agent (通过 `--cli <tool_name> '<json_args>'` 直接调用)

核心能力（10 大工具）：
  1. quant_market_overview        : 实时大盘指数、沪深京涨跌家数、涨跌停、三周期红绿灯闸门与领涨板块
  2. quant_portfolio_status       : 模拟实盘账户资产、可用现金、持仓实时盈亏、委托挂单、盘中条件单
  3. quant_screen_stocks          : 21维量化+基本面(PE/PB历史分位/ROE/分红)+股东增持回购选股
  4. quant_screen_funds           : 场内ETF与20000+场外公募基金多维筛选(夏普/最大回撤/规模/机构占比)
  5. quant_diagnose_symbol        : 单只股票/ETF实时盘口+增量更新K线+四层量化胜率+股东增减持/回购诊断
  6. quant_generate_daily_plan    : 一键生成今日系统建议买卖调仓草案(实时询价+增量同步K线)
  7. quant_place_order            : 提交买入/卖出委托(限价挂单/市价即成，带硬风控安全阀，1秒同步桌面UI与K线B/S点)
  8. quant_execute_batch_plan     : 一键批量执行今日买卖调仓方案(先卖后买)
  9. quant_cancel_or_manage       : 撤单 / 模拟跨日解锁T+1 / 设定初始资金重置账户
 10. quant_manage_intraday_rules  : 部署/查询/撤销盘中高频条件触发单(由本地Python循环高速盯盘自动触发)
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from typing import Any

# 将 stdout 保存给 MCP 协议帧输出，把业务模块内部可能出现的 print 重定向到 stderr，严防污染 JSON-RPC 流
_REAL_STDOUT = sys.stdout
sys.stdout = sys.stderr

_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from app.data import database as db
from app.data import fetcher
from app.data import market as market_data
from app.strategy import cockpit as ck
from app.ai import fund_screener as fs
from app.trade import paper_broker as pb
from app.trade import autopilot as ap

SERVER_NAME = "ashare-quant-trader"
SERVER_VERSION = "2.0.0"

# ==============================================================================
# MCP 工具 Schema 定义 (符合 JSON Schema Draft-07 与 MCP 2024-11-05 / 2025-03-26 规范)
# ==============================================================================
TOOLS_SCHEMA = [
    {
        "name": "quant_market_overview",
        "description": "获取A股实时大盘全景状态：核心指数(上证/深成/创业板/科创50/北证50)、沪深京全市场涨跌家数与涨跌停对比、10日/60日/120日市场环境红绿灯闸门与建议总仓位上限、以及今日领涨行业板块。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "horizon": {
                    "type": "integer",
                    "description": "量化持有周期(天)：10(短波段·两周)、60(中线·一季度)、120(长线·半年)，默认 10",
                    "default": 10,
                }
            },
        },
    },
    {
        "name": "quant_portfolio_status",
        "description": "查询模拟实盘交易账户的最新资金、持仓明细(自动拉取最新实时盘口价计算浮盈与ATR止损距离)、未成交限价挂单、最近成交记录以及盘中高频条件监控单。调用此工具会自动触发一次挂单撮合巡检。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "refresh_quotes": {
                    "type": "boolean",
                    "description": "是否先实时拉取所有持仓与挂单的最新盘口价格并执行一次自动撮合，默认 true",
                    "default": True,
                }
            },
        },
    },
    {
        "name": "quant_screen_stocks",
        "description": "调用21维量化+基本面+股东增减持/回购选股引擎。支持自然语言查询（如：'有股东增持或股份回购计划、无减持排雷、市盈率历史百分位30%以下、业绩持续增长' 或 '持续稳定分红、股息率高于3%的大蓝筹'）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "自然语言选股条件，为空则返回当前周期今日高胜率过审共振池",
                    "default": "",
                },
                "horizon": {
                    "type": "integer",
                    "description": "持有周期：10 / 60 / 120，默认 10",
                    "default": 10,
                },
                "top_n": {
                    "type": "integer",
                    "description": "返回前 N 只股票，默认 15",
                    "default": 15,
                },
            },
        },
    },
    {
        "name": "quant_screen_funds",
        "description": "筛选场外开放式公募基金(20000+只)或场内ETF(1700+只)。支持自然语言条件（如：'成立5年以上、机构占比80%以下、近1年最大回撤1%以内、高夏普的纯债基金' 或 '债券ETF'）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "自然语言选基条件",
                },
                "top_n": {
                    "type": "integer",
                    "description": "返回前 N 只基金，默认 12",
                    "default": 12,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "quant_diagnose_symbol",
        "description": "深度诊断单只股票或场内ETF：实时拉取腾讯最新五档盘口并自动将该股今日K线增量写入本地数据库，返回最新实时价、涨跌停价、四层量化实战胜率、5年PE/PB历史分位、主力资金净流入、股东增减持/股份回购/限售解禁排雷、以及当前账户对该股的持仓与历史买卖点。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "6位股票或场内ETF代码，如 '601600' 或 '511110'",
                },
                "horizon": {
                    "type": "integer",
                    "description": "量化评估周期：10 / 60 / 120，默认 10",
                    "default": 10,
                },
            },
            "required": ["code"],
        },
    },
    {
        "name": "quant_generate_daily_plan",
        "description": "一键生成今日系统建议买卖调仓方案（实时拉取持仓与候选池最新盘口价格并自动增量更新本地K线）：自动扫描持仓中触及止损/止盈/排雷的卖出标的，并从高胜率共振池(或指定自然语言选股条件)中生成带实时价格、整手股数、ATR止损止盈的买入清单。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "stock_query": {
                    "type": "string",
                    "description": "可选：自定义买入池自然语言选股条件；不填则默认使用当前周期『今日高胜率共振池』",
                    "default": "",
                },
                "horizon": {
                    "type": "integer",
                    "description": "持有周期：10 / 60 / 120，默认 10",
                    "default": 10,
                },
                "max_buy_count": {
                    "type": "integer",
                    "description": "最多建议买入几只股票，默认 5",
                    "default": 5,
                },
                "per_stock_pct": {
                    "type": "number",
                    "description": "每只股票建议配置占总资产的百分比(%)，默认 10.0",
                    "default": 10.0,
                },
                "strict_regime_gate": {
                    "type": "boolean",
                    "description": "是否严格受红灯期 0% 仓位限制（默认 false 以便在模拟盘生成演练方案）",
                    "default": False,
                },
            },
        },
    },
    {
        "name": "quant_place_order",
        "description": "在模拟实盘系统中提交单笔买入(BUY)或卖出(SELL)委托。下单前自动实时拉取腾讯盘口最新价并增量同步该股K线。支持市价单(MARKET)或限价挂单(LIMIT)。成交或挂单后，用户桌面软件的持仓表、委托表和K线图[B买入]/[S卖出]标记会在1秒内自动同步刷新！",
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "6位股票或场内ETF代码，如 '000567' 或 '511110'",
                },
                "direction": {
                    "type": "string",
                    "enum": ["BUY", "SELL"],
                    "description": "交易方向：'BUY'(买入) 或 'SELL'(卖出)",
                },
                "order_qty": {
                    "type": "integer",
                    "description": "委托股数(买入必须为100的整数倍；若填 0 则按 pos_pct 自动计算整百股数)",
                    "default": 0,
                },
                "pos_pct": {
                    "type": "number",
                    "description": "当 order_qty=0 时，按总资产的多少百分比(%)自动计算买入股数，默认 10.0",
                    "default": 10.0,
                },
                "order_type": {
                    "type": "string",
                    "enum": ["MARKET", "LIMIT"],
                    "description": "'MARKET'(按最新实时价立即成交) 或 'LIMIT'(限价委托，未达现价则进入挂单队列盘中自动撮合)，默认 'MARKET'",
                    "default": "MARKET",
                },
                "order_price": {
                    "type": "number",
                    "description": "限价委托价格(当 order_type='LIMIT' 时有效；若填 0 则自动取当前实时盘口最新价)",
                    "default": 0.0,
                },
                "stop_loss": {
                    "type": "number",
                    "description": "预设止损价(填 0 则自动按最新实时K线计算 ATR 止损价)",
                    "default": 0.0,
                },
                "take_profit": {
                    "type": "number",
                    "description": "预设目标止盈价(填 0 则自动按最新实时K线计算 ATR 止盈价)",
                    "default": 0.0,
                },
                "reason": {
                    "type": "string",
                    "description": "交易策略或原因备注(将显示在桌面交割单与K线提示中)",
                    "default": "Agent MCP 委托",
                },
                "bypass_veto_guard": {
                    "type": "boolean",
                    "description": "是否绕过硬风控排雷拦截(默认 false，遇到大股东大额减持/业绩暴雷股自动拒绝买入)",
                    "default": False,
                },
            },
            "required": ["code", "direction"],
        },
    },
    {
        "name": "quant_execute_batch_plan",
        "description": "一键批量执行今日买卖调仓方案（先执行全部卖出单回笼资金，再按最新实时价格批量执行买入单）。可直接传入 plan_items 列表，或者不传参数直接自动生成并执行今日高胜率调仓方案。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "plan_items": {
                    "type": "array",
                    "description": "可选：由 quant_generate_daily_plan 生成的买卖项数组；若为空则自动生成今日方案并执行",
                    "items": {"type": "object"},
                },
                "stock_query": {
                    "type": "string",
                    "description": "当未传 plan_items 时，用于筛选买入池的自然语言条件(空则用今日共振池)",
                    "default": "",
                },
                "max_buy_count": {
                    "type": "integer",
                    "description": "最多买入几只，默认 5",
                    "default": 5,
                },
                "per_stock_pct": {
                    "type": "number",
                    "description": "每只买入占总资产百分比(%)，默认 10.0",
                    "default": 10.0,
                },
            },
        },
    },
    {
        "name": "quant_cancel_or_manage",
        "description": "管理模拟实盘账户：支持撤销未成交的限价挂单(cancel_order_id)、一键模拟跨日解锁T+1锁仓份额(unlock_t1)、开关盘中自动止损止盈(auto_sl_tp)、或重置模拟账户初始资金(reset_capital)。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["cancel_order", "unlock_t1", "set_auto_sl_tp", "reset_account"],
                    "description": "执行动作类型",
                },
                "order_id": {
                    "type": "integer",
                    "description": "当 action='cancel_order' 时，要撤销的委托单号",
                },
                "auto_sl_tp": {
                    "type": "boolean",
                    "description": "当 action='set_auto_sl_tp' 时，是否开启触及止损/止盈线自动平仓",
                },
                "init_capital": {
                    "type": "number",
                    "description": "当 action='reset_account' 时，设定的新初始资金(元)，如 1000000 或 3000000",
                    "default": 1000000.0,
                },
            },
            "required": ["action"],
        },
    },
    {
        "name": "quant_manage_intraday_rules",
        "description": "部署、查询或撤销【盘中高频/条件触发监控单】。用于将日内突破打板、回踩支撑低吸、日内急拉点火、移动止损等高频盯盘任务注入本地Python守护循环毫秒级自动触发执行。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["deploy", "list", "cancel"],
                    "description": "'deploy'(部署新条件单) / 'list'(查看所有条件单) / 'cancel'(撤销条件单)",
                    "default": "list",
                },
                "code": {
                    "type": "string",
                    "description": "部署时的6位代码",
                },
                "direction": {
                    "type": "string",
                    "enum": ["BUY", "SELL"],
                    "description": "触发后的执行方向：'BUY' 或 'SELL'",
                },
                "cond_type": {
                    "type": "string",
                    "enum": ["PRICE_GE", "PRICE_LE", "CHG_GE", "CHG_LE"],
                    "description": "触发条件：'PRICE_GE'(现价>=触发值) / 'PRICE_LE'(现价<=触发值) / 'CHG_GE'(当日涨幅%>=触发值) / 'CHG_LE'(当日涨幅%<=触发值)",
                },
                "trigger_val": {
                    "type": "number",
                    "description": "触发阈值(价格元 或 涨跌幅%)",
                },
                "order_qty": {
                    "type": "integer",
                    "description": "触发时下单股数(100整数倍)",
                    "default": 1000,
                },
                "stop_loss": {
                    "type": "number",
                    "description": "成交后附带的止损价",
                    "default": 0.0,
                },
                "take_profit": {
                    "type": "number",
                    "description": "成交后附带的止盈价",
                    "default": 0.0,
                },
                "reason": {
                    "type": "string",
                    "description": "条件单策略说明",
                    "default": "Agent盘中条件单",
                },
                "rule_id": {
                    "type": "integer",
                    "description": "当 action='cancel' 时要撤销的 rule_id",
                },
            },
            "required": ["action"],
        },
    },
    {
        "name": "quant_sync_and_recompute",
        "description": "检查本地量化数据库新鲜度，并按需同步【最新大股东增减持/股份回购/限售解禁/业绩预告日历】、【全市场主力大单资金流】、【指定股票/ETF最新K线】或重算最新交易日市场环境红绿灯。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sync_risk_calendar": {
                    "type": "boolean",
                    "description": "是否立即通过 Tushare Pro 官方接口同步最新限售解禁/业绩预告/股东增减持/股份回购日历，默认 false",
                    "default": False,
                },
                "sync_capital_flow": {
                    "type": "boolean",
                    "description": "是否立即同步全市场主力大单盘口资金流，默认 false",
                    "default": False,
                },
                "codes_kline": {
                    "type": "array",
                    "description": "可选：需要立即增量更新日线K线的6位代码列表",
                    "items": {"type": "string"},
                },
                "sync_tushare_daily": {
                    "type": "boolean",
                    "description": "是否调用 Tushare Pro 5000积分执行每日盘后增量同步(含不复权日线/官方复权因子/除权持仓校准/daily_basic/8大指数/核心ETF及V5.0持仓体检)，默认 false",
                    "default": False,
                },
                "refresh_meta": {
                    "type": "boolean",
                    "description": "配合 sync_tushare_daily 使用：是否同步刷新 stock_lifecycle 退市股列表与最新 ST 更名记录，默认 false",
                    "default": False,
                },
            },
        },
    },
    {
        "name": "quant_intraday_structure",
        "description": "深度分析单只股票或ETF的【当日1分钟分时结构 + 分时VWAP均价黄线 + 尾盘30分钟动量 + 五档买卖盘】：判断该股全天是『站稳分时均价线放量吸筹』还是『冲高回落钓鱼线派发』。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "6位股票或ETF代码，如 '000858' 或 '601600'",
                }
            },
            "required": ["code"],
        },
    },
    {
        "name": "quant_update_position_sltp",
        "description": "动态修改已有持仓的止损线(stop_loss)与目标止盈线(take_profit)：支持对单只持仓一键上移至『保本止损』(move_to_breakeven=true)，或对全组合所有浮盈持仓一键执行『ATR移动追踪止损锁利』(auto_trail_all=true)。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "auto_trail_all": {
                    "type": "boolean",
                    "description": "是否对当前全部浮盈持仓自动上移保本/移动追踪止损线，默认 false",
                    "default": False,
                },
                "code": {
                    "type": "string",
                    "description": "单只持仓代码(当 auto_trail_all=false 时必填)",
                    "default": "",
                },
                "move_to_breakeven": {
                    "type": "boolean",
                    "description": "是否将该持仓止损线直接上移至成本价+0.2%(保本止损)，默认 false",
                    "default": False,
                },
                "stop_loss": {
                    "type": "number",
                    "description": "手动指定的新止损价(填 0 则保持原值或按保本计算)",
                    "default": 0.0,
                },
                "take_profit": {
                    "type": "number",
                    "description": "手动指定的新目标止盈价(填 0 则保持原值)",
                    "default": 0.0,
                },
            },
        },
    },
    {
        "name": "quant_portfolio_attribution_and_cash_sweep",
        "description": "组合归因复盘与【股债双栖现金管理】：1) action='report' 输出历史平仓胜率、实现盈亏比、各行业仓位暴露占比；2) action='sweep_idle_to_bond_etf' 在大盘黄灯/红灯防守期将闲置现金一键买入场内T+0债券ETF(如511110公司债ETF)吃票息；3) action='redeem_bond_etf' 在大盘转绿灯时一键T+0卖光债券ETF释放100%买股资金。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["report", "sweep_idle_to_bond_etf", "redeem_bond_etf"],
                    "description": "执行动作：'report'(归因与行业暴露报告) / 'sweep_idle_to_bond_etf'(闲置现金买T+0债券ETF) / 'redeem_bond_etf'(T+0赎回债券ETF)",
                    "default": "report",
                },
                "bond_etf_code": {
                    "type": "string",
                    "description": "泊入的场内T+0债券ETF代码，默认 '511110'(公司债ETF易方达) 或 '511520'(政金债ETF)",
                    "default": "511110",
                },
                "reserve_cash_pct": {
                    "type": "number",
                    "description": "泊入债券ETF时保留多少百分比(%)总资产作为机动现金，默认 10.0",
                    "default": 10.0,
                },
            },
        },
    },
    {
        "name": "quant_autopilot_control",
        "description": "控制【0-Token 全天自动值守系统 (Autopilot · 默认 V5_CORE 机构级月度阶梯换仓 + Tushare Pro 5000积分)】：09:30 早盘Tushare增量补齐与V5硬排雷巡检 -> 盘中五档实时估值守护 -> 14:40 V5月度阶梯换仓/静默守仓 -> 14:54 闲置现金泊入511360债券现金垫 -> 15:02 收盘复盘日报 -> 15:40 盘后Tushare官方全市场日线/估值/除权同步。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["start", "stop", "status", "run_full_cycle_now"],
                    "description": "执行动作：'start'(开启全天值守) / 'stop'(暂停值守) / 'status'(查看进度与日志) / 'run_full_cycle_now'(立即演练全流程)",
                    "default": "status",
                },
                "strategy_mode": {
                    "type": "string",
                    "enum": ["V5_CORE", "LEGACY_V4"],
                    "description": "策略引擎：默认 'V5_CORE' (30只行业中性高息现金流月度阶梯换仓)；'LEGACY_V4' 仅用于旧版兼容",
                    "default": "V5_CORE",
                },
                "horizon": {
                    "type": "integer",
                    "description": "量化周期：10 / 60 / 120，默认 10",
                    "default": 10,
                },
                "max_total_pos_pct": {
                    "type": "number",
                    "description": "股票最大总仓位上限(%)，默认 40.0",
                    "default": 40.0,
                },
                "per_stock_pct": {
                    "type": "number",
                    "description": "单只股票建仓比例(%)，默认 10.0",
                    "default": 10.0,
                },
                "max_daily_buys": {
                    "type": "integer",
                    "description": "单日最多新买几只股票，默认 2",
                    "default": 2,
                },
                "auto_bond_sweep": {
                    "type": "boolean",
                    "description": "是否将闲置现金自动泊入 T+0 债券 ETF (511110)，默认 true",
                    "default": True,
                },
                "stock_query": {
                    "type": "string",
                    "description": "可选：自定义尾盘选股自然语言条件(为空则使用今日高胜率过审共振池)",
                    "default": "",
                },
            },
            "required": ["action"],
        },
    },
    {
        "name": "quant_watch_and_wait_event",
        "description": "【Agent对话挂起式0-Token盘中值守工具】：当用户要求 Agent 持续盯盘直到下一关键时间节点或收盘时调用。本工具会在本地 Python 内部阻塞循环每 3 秒扫描一次腾讯五档盘口、自动上移保本止损、撮合挂单并推进 Autopilot 状态机（期间 Agent 大模型处于等待工具返回的休眠态，消耗 0 Token！）。一旦触发成交/止损异动、到达关键时间点(09:28/14:40/14:54/15:02)或达到 max_wait_seconds 心跳上限时，立即返回最新事件唤醒 Agent。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "max_wait_seconds": {
                    "type": "integer",
                    "description": "单次本地阻塞盯盘最长等待秒数(建议 60 ~ 300 秒，防止客户端超时；若未收盘 Agent 收到心跳后可继续调用下一轮)，默认 120",
                    "default": 120,
                },
                "wake_on_stage": {
                    "type": "boolean",
                    "description": "遇到 09:28早盘 / 14:40尾盘选股 / 14:54现金归集 / 15:02收盘 阶段切换时是否立即返回唤醒 Agent，默认 true",
                    "default": True,
                },
            },
        },
    },
    {
        "name": "quant_v5_rebalance_plan",
        "description": "【V5.0 机构级行业中性红利现金流低波核心引擎】基于 Tushare Pro 5000积分零幸存者偏差底座(80%行业中性+20%全市场8维固定经济权重)，1.5秒内输出实时目标30强组合，并自动对照当前模拟盘个股持仓给出低换手秩缓冲调仓清单(KEEP保留/SELL_HARD硬止损清退/SELL_BUFFER跌出缓冲区调出/BUY新入)。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["quarterly", "monthly"],
                    "description": "'quarterly'(季频·缓冲Top160·11年+16.03%/OOS+25.81%) 或 'monthly'(月度阶梯·缓冲Top180·每月最多软换4股·零日期运气)",
                    "default": "quarterly",
                },
                "asof_date": {
                    "type": "string",
                    "description": "可选：指定历史或当日截面日期 YYYY-MM-DD（默认最新交易日）",
                    "default": "",
                },
                "include_top30": {
                    "type": "boolean",
                    "description": "是否附带返回完整目标30强列表，默认 true",
                    "default": True,
                },
            },
        },
    },
]


# ==============================================================================
# 工具业务实现
# ==============================================================================
def _get_horizon_cockpit(horizon: int = 10) -> tuple[dict, list[dict], list[dict]]:
    st = ck.load_cockpit_state() or {}
    h_map = st.get("horizons") or {}
    sub = h_map.get(str(int(horizon))) or h_map.get("10") or st
    all_rows = list(sub.get("stocks") or [])
    picks = list(sub.get("today_picks") or [])
    return sub, all_rows, picks


def _tool_market_overview(args: dict) -> dict:
    horizon = int(args.get("horizon") or 10)
    sub, _, picks = _get_horizon_cockpit(horizon)
    idx_df = market_data.fetch_index_spot()
    act = market_data.fetch_market_activity()
    boards = market_data.fetch_industry_board()

    indexes = []
    if idx_df is not None and not idx_df.empty:
        for r in idx_df.head(8).itertuples(index=False):
            indexes.append({
                "code": r.code,
                "name": r.name,
                "price": round(float(r.price), 2),
                "chg_pct": round(float(r.chg_pct), 2),
                "amount_yi": round(float(getattr(r, "amount", 0.0) or 0.0) / 1e8, 2),
            })

    top_boards = []
    if boards is not None and not boards.empty:
        for r in boards.head(6).itertuples(index=False):
            top_boards.append({
                "name": r.name,
                "chg_pct": round(float(r.chg_pct), 2),
                "leader": getattr(r, "leader", ""),
            })

    live_reg = ck.evaluate_live_intraday_regime(horizon=horizon, ttl_sec=5.0)
    return {
        "horizon": horizon,
        "today_regime": live_reg,
        "summary_headline": sub.get("summary_headline") or "",
        "market_activity": act,
        "core_indexes": indexes,
        "top_industry_boards": top_boards,
        "today_picks_count": len(picks),
        "top_5_picks_preview": [
            {
                "code": p["code"],
                "name": p.get("name"),
                "close": p.get("close"),
                "p_tb": p.get("p_tb"),
                "stop_loss": p.get("stop_loss"),
                "take_profit": p.get("take_profit"),
                "setups": p.get("setups", [])[:3],
            }
            for p in picks[:5]
        ],
    }


def _tool_portfolio_status(args: dict) -> dict:
    refresh_q = bool(args.get("refresh_quotes", True))
    trigger_match = bool(args.get("trigger_match", False))
    match_events = []
    if trigger_match:
        match_events = pb.poll_and_match()
    elif refresh_q:
        # 【修复 R21】：默认查询账户状态为纯只读操作，仅刷新持仓估值，绝不静默触发挂单撮合或保护性平仓！
        pb.refresh_positions_readonly()
    acc = pb.get_account_summary()
    positions = pb.get_positions()
    orders = pb.get_orders(limit=30)
    trades = pb.get_trades(limit=20)
    cond_rules = pb.get_cond_rules()
    return {
        "readonly_mode": not trigger_match,
        "account": acc,
        "match_events_triggered": match_events,
        "positions": positions,
        "pending_orders": [o for o in orders if o["status"] == "PENDING"],
        "recent_orders": orders[:10],
        "recent_trades": trades[:10],
        "intraday_cond_rules": cond_rules[:15],
    }


def _tool_screen_stocks(args: dict) -> dict:
    q = str(args.get("query") or "").strip()
    horizon = int(args.get("horizon") or 10)
    top_n = max(1, min(50, int(args.get("top_n") or 15)))
    _, all_rows, picks = _get_horizon_cockpit(horizon)

    if not q:
        rows = picks[:top_n]
        return {
            "mode": f"今日高胜率过审共振池 ({horizon}日周期)",
            "count": len(rows),
            "stocks": rows,
        }

    res = fs.run_ai_stock_screen(q, all_rows)
    rows = list(res.get("rows") or [])[:top_n]
    for r in rows:
        r.pop("_funda", None)
    return {
        "ok": res.get("ok", True),
        "query": q,
        "parsed_spec": res.get("spec") or {},
        "ai_summary": res.get("ai_summary") or "",
        "total_matched": res.get("total_matched", len(rows)),
        "stocks": rows,
    }


def _tool_screen_funds(args: dict) -> dict:
    q = str(args.get("query") or "").strip()
    top_n = max(1, min(40, int(args.get("top_n") or 12)))
    res = fs.run_ai_fund_screen(q)
    df = res.get("df")
    records = df.head(top_n).to_dict(orient="records") if (df is not None and not df.empty) else []
    return {
        "ok": res.get("ok", False),
        "fund_type": res.get("fund_type"),
        "parsed_spec": res.get("spec") or {},
        "ai_summary": res.get("ai_summary") or "",
        "funds": records,
    }


def _tool_diagnose_symbol(args: dict) -> dict:
    code = str(args.get("code") or "").strip().zfill(6)
    horizon = int(args.get("horizon") or 10)
    quote = pb.fetch_quote_fast(code, sync_kline=True)
    live_p = float(quote.get("price") or 0.0)
    _, all_rows, _ = _get_horizon_cockpit(horizon)
    q_row = next((dict(r) for r in all_rows if str(r.get("code")).zfill(6) == code), {})
    f_info = db.load_fundamental_map().get(code) or {}
    rc_evs = db.load_risk_calendar_map().get(code) or []
    cf_info = db.load_latest_capital_flow().get(code) or {}
    sug = pb.calc_suggested_order(code, live_p, pos_pct=float(q_row.get("pos_pct") or 10.0), horizon=horizon)
    marks = pb.get_symbol_chart_marks(code)

    return {
        "code": code,
        "name": quote.get("name") or q_row.get("name") or db.name_of(code),
        "live_quote": quote,
        "quant_4layer": {
            "horizon": horizon,
            "p_tb": q_row.get("p_tb"),
            "p_cond": q_row.get("p_cond"),
            "p_up": q_row.get("p_up"),
            "payoff": q_row.get("payoff"),
            "pos250": q_row.get("pos250"),
            "setups": q_row.get("setups"),
            "veto": q_row.get("veto"),
            "drivers": q_row.get("drivers"),
        },
        "live_execution_plan": sug,
        "fundamentals_21d": f_info,
        "capital_flow": cf_info,
        "shareholder_and_risk_events": rc_evs,
        "paper_holding_and_marks": marks,
    }


def _tool_generate_daily_plan(args: dict) -> dict:
    stock_query = str(args.get("stock_query") or "").strip()
    horizon = int(args.get("horizon") or 10)
    max_buy = int(args.get("max_buy_count") or 5)
    per_pct = float(args.get("per_stock_pct") or 10.0)
    strict_gate = bool(args.get("strict_regime_gate", False))

    sub, all_rows, picks = _get_horizon_cockpit(horizon)
    t_reg = sub.get("today_regime") or {}
    pos_cap_pct = float(t_reg.get("pos_cap", 0.4) or 0.0) * 100.0

    if stock_query:
        s_res = fs.run_ai_stock_screen(stock_query, all_rows)
        cands = list(s_res.get("rows") or [])
        source_lbl = f"AI自然语言选股({stock_query})"
    else:
        cands = picks
        source_lbl = f"今日高胜率过审共振池({horizon}日)"

    plan = pb.build_one_click_plan(
        candidate_rows=cands,
        horizon=horizon,
        max_buy_count=max_buy,
        per_stock_pct=per_pct,
        strict_regime_gate=strict_gate,
        regime_pos_cap_pct=pos_cap_pct,
    )
    plan["source_pool"] = source_lbl
    plan["market_regime"] = t_reg.get("regime_cn") or ""
    return plan


def _tool_place_order(args: dict) -> dict:
    code = str(args.get("code") or "").strip().zfill(6)
    direction = str(args.get("direction") or "BUY").strip().upper()
    order_qty = int(args.get("order_qty") or 0)
    pos_pct = float(args.get("pos_pct") or 10.0)
    order_type = str(args.get("order_type") or "MARKET").strip().upper()
    order_price = float(args.get("order_price") or 0.0)
    stop_loss = float(args.get("stop_loss") or 0.0)
    take_profit = float(args.get("take_profit") or 0.0)
    reason = str(args.get("reason") or "Agent MCP 委托").strip()
    bypass_veto = bool(args.get("bypass_veto_guard", False))

    # 1) 硬风控安全阀 (Safety Guard)：买单检查是否触发一票否决排雷 + 单笔不超过总资产 30%
    if direction == "BUY" and not bypass_veto and not pb.is_etf_code(code):
        evs = db.load_risk_calendar_map().get(code) or []
        veto_evs = [e["summary"] for e in evs if e.get("severity") == "veto"]
        _, all_rows, _ = _get_horizon_cockpit(10)
        q_row = next((r for r in all_rows if str(r.get("code")).zfill(6) == code), None)
        row_veto = (q_row.get("veto") or []) if q_row else []
        all_veto = list(dict.fromkeys(veto_evs + row_veto))
        if all_veto:
            return {
                "ok": False,
                "blocked_by_safety_guard": True,
                "veto_reasons": all_veto,
                "msg": f"[!] MCP 硬风控安全阀拦截：{code} 存在一票否决排雷项 {all_veto}，禁止买入！(如确需强制买入请传 bypass_veto_guard=true)",
            }

    # 2) 实时拉取盘口并增量更新该股本地 K 线
    q = pb.fetch_quote_fast(code, sync_kline=True)
    live_p = float(q.get("price") or order_price or 0.0)
    use_p = float(order_price) if (order_type == "LIMIT" and order_price > 0) else live_p
    sug = pb.calc_suggested_order(code, use_p, pos_pct=min(30.0, max(1.0, pos_pct)))

    if order_qty <= 0:
        if direction == "BUY":
            order_qty = int(sug["suggested_qty"])
        else:
            held = next((p for p in pb.get_positions() if p["code"] == code), None)
            order_qty = int(held["avail_qty"]) if held else 0

    if stop_loss <= 0 and direction == "BUY":
        stop_loss = float(sug["stop_loss"])
    if take_profit <= 0 and direction == "BUY":
        take_profit = float(sug["take_profit"])

    res = pb.place_order(
        code=code,
        direction=direction,
        order_price=use_p,
        order_qty=order_qty,
        order_type=order_type,
        stop_loss=stop_loss,
        take_profit=take_profit,
        reason=reason,
        name=str(q.get("name") or ""),
    )
    res["live_quote_synced"] = q
    res["account_after"] = pb.get_account_summary()
    return res


def _tool_execute_batch_plan(args: dict) -> dict:
    items = args.get("plan_items")
    if not items:
        plan = _tool_generate_daily_plan({
            "stock_query": args.get("stock_query", ""),
            "max_buy_count": args.get("max_buy_count", 5),
            "per_stock_pct": args.get("per_stock_pct", 10.0),
            "strict_regime_gate": False,
        })
        items = list(plan.get("sell_plan") or []) + list(plan.get("buy_plan") or [])
    res = pb.execute_one_click_plan(items)
    res["account_after"] = pb.get_account_summary()
    res["positions_after"] = pb.get_positions()
    return res


def _tool_cancel_or_manage(args: dict) -> dict:
    act = str(args.get("action") or "").strip()
    if act == "cancel_order":
        oid = int(args.get("order_id") or 0)
        return pb.cancel_order(oid)
    if act == "unlock_t1":
        n = pb.unlock_t1_for_test()
        return {"ok": True, "unlocked_positions": n, "msg": f"[√] 已将 {n} 只持仓模拟跨日解锁为可卖状态"}
    if act == "set_auto_sl_tp":
        en = bool(args.get("auto_sl_tp", True))
        pb.set_auto_sl_tp(en)
        return {"ok": True, "auto_sl_tp": en, "msg": f"[√] 自动止损/止盈盯盘已设为 {en}"}
    if act == "reset_account":
        cap = float(args.get("init_capital") or 1_000_000.0)
        acc = pb.reset_paper_account(cap)
        return {"ok": True, "account": acc, "msg": f"[√] 模拟账户已重置为 {cap:,.2f} 元"}
    return {"ok": False, "msg": f"未知的 action: {act}"}


def _tool_manage_intraday_rules(args: dict) -> dict:
    act = str(args.get("action") or "list").strip().lower()
    if act == "list":
        return {"ok": True, "rules": pb.get_cond_rules()}
    if act == "cancel":
        rid = int(args.get("rule_id") or 0)
        return pb.cancel_cond_rule(rid)
    if act == "deploy":
        return pb.deploy_cond_rule(
            code=str(args.get("code") or ""),
            direction=str(args.get("direction") or "BUY"),
            cond_type=str(args.get("cond_type") or "PRICE_GE"),
            trigger_val=float(args.get("trigger_val") or 0.0),
            order_qty=int(args.get("order_qty") or 1000),
            stop_loss=float(args.get("stop_loss") or 0.0),
            take_profit=float(args.get("take_profit") or 0.0),
            reason=str(args.get("reason") or "Agent盘中条件单"),
        )
    return {"ok": False, "msg": f"未知的 action: {act}"}


def _tool_sync_and_recompute(args: dict) -> dict:
    cs = db.cache_summary()
    st = ck.load_cockpit_state() or {}
    synced_logs = []
    if args.get("sync_risk_calendar"):
        n_rc = fetcher.update_risk_calendar()
        synced_logs.append(f"已更新大股东增减持/回购/业绩预告/解禁日历: {n_rc} 条")
    if args.get("sync_capital_flow"):
        n_cf = fetcher.update_capital_flow_batch()
        synced_logs.append(f"已更新全市场主力资金流: {n_cf} 只")
    codes_kl = args.get("codes_kline") or []
    if codes_kl:
        qs = pb.fetch_quotes_batch([str(c).zfill(6) for c in codes_kl], sync_kline=True)
        synced_logs.append(f"已实时增量同步 {len(qs)} 只标的今日最新K线与五档盘口")
    ts_sync_res = None
    if args.get("sync_tushare_daily"):
        scripts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import sync_tushare_daily_incremental as ts_inc
        ts_sync_res = ts_inc.run_daily_incremental_sync(
            refresh_meta=bool(args.get("refresh_meta", False))
        )
        synced_logs.append(
            f"Tushare盘后增量同步完成: 新增{len(ts_sync_res.get('synced_dates') or [])}日 (最新={ts_sync_res.get('new_max_date')}), V5硬止损告警={len(ts_sync_res.get('v5_hard_exit_alerts') or [])}只"
        )
    return {
        "ok": True,
        "kline_db_summary": cs,
        "cockpit_asof": st.get("asof"),
        "synced_actions": synced_logs,
        "tushare_daily_sync": ts_sync_res,
    }


def _tool_intraday_structure(args: dict) -> dict:
    code = str(args.get("code") or "").strip().zfill(6)
    return pb.analyze_intraday_structure(code)


def _tool_update_position_sltp(args: dict) -> dict:
    return pb.update_position_sltp(
        code=str(args.get("code") or ""),
        stop_loss=float(args.get("stop_loss") or 0.0),
        take_profit=float(args.get("take_profit") or 0.0),
        move_to_breakeven=bool(args.get("move_to_breakeven", False)),
        auto_trail_all=bool(args.get("auto_trail_all", False)),
    )


def _tool_portfolio_attribution_and_cash_sweep(args: dict) -> dict:
    return pb.portfolio_attribution_and_sweep(
        action=str(args.get("action") or "report"),
        bond_etf_code=str(args.get("bond_etf_code") or "511360"),
        reserve_cash_pct=float(args.get("reserve_cash_pct") or 10.0),
    )


def _tool_autopilot_control(args: dict) -> dict:
    act = str(args.get("action") or "status").strip().lower()
    if act == "status":
        return ap.get_autopilot_status(log_limit=25)
    if act == "stop":
        return ap.configure_autopilot(enabled=False)
    if act == "start":
        return ap.configure_autopilot(
            enabled=True,
            horizon=args.get("horizon"),
            max_total_pos_pct=args.get("max_total_pos_pct"),
            per_stock_pct=args.get("per_stock_pct"),
            max_daily_buys=args.get("max_daily_buys"),
            auto_bond_sweep=args.get("auto_bond_sweep"),
            stock_query=args.get("stock_query"),
            tranche_interval_days=args.get("tranche_interval_days"),
            rollover_days=args.get("rollover_days"),
            strategy_mode=args.get("strategy_mode"),
        )
    if act == "run_full_cycle_now":
        if any(k in args for k in ("horizon", "max_total_pos_pct", "per_stock_pct", "max_daily_buys", "auto_bond_sweep", "stock_query")):
            ap.configure_autopilot(
                enabled=True,
                horizon=args.get("horizon"),
                max_total_pos_pct=args.get("max_total_pos_pct"),
                per_stock_pct=args.get("per_stock_pct"),
                max_daily_buys=args.get("max_daily_buys"),
                auto_bond_sweep=args.get("auto_bond_sweep"),
                stock_query=args.get("stock_query"),
            )
        return ap.run_full_cycle_now(unlock_t1_first=True)
    if act == "chaos_selftest":
        return ap.run_chaos_failsafe_selftest()
    return {"ok": False, "msg": f"未知的 action: {act}"}


def _tool_watch_and_wait_event(args: dict) -> dict:
    """
    本地阻塞式盘中盯盘与事件等待器（Agent 等待期间消耗 0 Token）：
    每 3 秒执行一次五档盘口撮合、自动保本止损推进与 Autopilot 阶段检查；
    一旦产生任何成交/止损/阶段推进事件，或到达 max_wait_seconds，立即返回唤醒 Agent。
    """
    import time as _t
    import datetime as _dt

    max_wait = max(3, min(600, int(args.get("max_wait_seconds") or 120)))
    wake_stage = bool(args.get("wake_on_stage", True))
    t0 = _t.monotonic()
    collected_events: list[str] = []
    cycles = 0

    while True:
        cycles += 1
        m_evs = pb.poll_and_match()
        a_evs = ap.check_and_step_autopilot() if wake_stage else []
        if m_evs:
            collected_events.extend(m_evs)
        if a_evs:
            collected_events.extend(a_evs)

        now_dt = _dt.datetime.now()
        hm = now_dt.hour * 100 + now_dt.minute
        elapsed = _t.monotonic() - t0

        # 若触发了任何实盘/模拟盘事件，或已过 15:02 收盘，或达到单次心跳上限，立即返回给 Agent
        if collected_events or hm >= 1502 or elapsed >= max_wait:
            break
        _t.sleep(3.0)

    now_dt = _dt.datetime.now()
    hm = now_dt.hour * 100 + now_dt.minute
    is_market_closed = hm >= 1502 or now_dt.weekday() >= 5
    return {
        "ok": True,
        "waited_seconds": round(_t.monotonic() - t0, 1),
        "local_scan_cycles": cycles,
        "ai_tokens_consumed_during_wait": 0,
        "events_triggered": collected_events,
        "market_closed": is_market_closed,
        "next_action_hint": (
            "今日已收盘(>=15:02)，请向用户输出全天收盘总结报告并结束值守。"
            if is_market_closed
            else (
                "已捕获盘中事件，请评估是否需要调整持仓，随后继续调用 quant_watch_and_wait_event 保持值守直到收盘。"
                if collected_events
                else "盘面平稳，本地已完成多轮0-Token五档盯盘与保本止损守护，请继续调用 quant_watch_and_wait_event 推进下一段值守。"
            )
        ),
        "account": pb.get_account_summary(),
        "autopilot_stage": ap.get_autopilot_status(log_limit=3)["current_stage"],
    }


def _tool_v5_rebalance_plan(args: dict) -> dict:
    from app.strategy import v5_core

    mode = str(args.get("mode") or "quarterly").strip().lower()
    cfg = v5_core.DEFAULT_V5_MONTHLY if mode == "monthly" else v5_core.DEFAULT_V5_QUARTERLY
    asof = str(args.get("asof_date") or "").strip() or None
    include_top30 = bool(args.get("include_top30", True))

    pos_list = pb.get_positions()
    held_stocks = [
        str(p["code"]).zfill(6)
        for p in pos_list
        if int(p.get("total_qty") or 0) > 0 and str(p["code"]).zfill(6).startswith(("00", "30", "60", "68"))
    ]
    plan = v5_core.compute_v5_rebalance_plan(held_stocks, asof_date=asof, config=cfg)
    out = {
        "engine": "V5.0_Hybrid8020_8F",
        "mode": mode,
        "asof": plan["asof"],
        "eligible_count": plan["eligible_count"],
        "summary": plan["summary"],
        "keep": plan["keep"],
        "sell_hard": plan["sell_hard"],
        "sell_buffer": plan["sell_buffer"],
        "buy": plan["buy"],
    }
    if include_top30:
        cs = v5_core.score_v5_cross_section(asof_date=asof, config=cfg)
        out["target_top30"] = cs["target_portfolio"]
    return out


_TOOL_HANDLERS = {
    "quant_market_overview": _tool_market_overview,
    "quant_portfolio_status": _tool_portfolio_status,
    "quant_screen_stocks": _tool_screen_stocks,
    "quant_screen_funds": _tool_screen_funds,
    "quant_diagnose_symbol": _tool_diagnose_symbol,
    "quant_generate_daily_plan": _tool_generate_daily_plan,
    "quant_place_order": _tool_place_order,
    "quant_execute_batch_plan": _tool_execute_batch_plan,
    "quant_cancel_or_manage": _tool_cancel_or_manage,
    "quant_manage_intraday_rules": _tool_manage_intraday_rules,
    "quant_sync_and_recompute": _tool_sync_and_recompute,
    "quant_intraday_structure": _tool_intraday_structure,
    "quant_update_position_sltp": _tool_update_position_sltp,
    "quant_portfolio_attribution_and_cash_sweep": _tool_portfolio_attribution_and_cash_sweep,
    "quant_autopilot_control": _tool_autopilot_control,
    "quant_watch_and_wait_event": _tool_watch_and_wait_event,
    "quant_v5_rebalance_plan": _tool_v5_rebalance_plan,
}


def dispatch_tool_call(name: str, arguments: dict) -> dict:
    fn = _TOOL_HANDLERS.get(name)
    if not fn:
        raise ValueError(f"Unknown tool: {name}")
    return fn(arguments or {})


# ==============================================================================
# 通用 MCP JSON-RPC 2.0 协议传输层 (自适应行分隔 JSON 与 Content-Length 头模式)
# ==============================================================================
def _send_message(msg: dict, use_content_length: bool = False):
    payload = json.dumps(msg, ensure_ascii=False)
    if use_content_length:
        b = payload.encode("utf-8")
        header = f"Content-Length: {len(b)}\r\n\r\n".encode("ascii")
        _REAL_STDOUT.buffer.write(header + b)
        _REAL_STDOUT.buffer.flush()
    else:
        _REAL_STDOUT.write(payload + "\n")
        _REAL_STDOUT.flush()


def _handle_rpc_request(req: dict) -> dict | None:
    method = req.get("method", "")
    req_id = req.get("id")
    params = req.get("params") or {}

    # Notifications (no id) do not expect a response
    if req_id is None:
        return None

    try:
        if method == "initialize":
            client_proto = params.get("protocolVersion") or "2024-11-05"
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": client_proto,
                    "capabilities": {
                        "tools": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION,
                    },
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": TOOLS_SCHEMA},
            }
        if method == "resources/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": []}}
        if method == "prompts/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": []}}
        if method == "tools/call":
            t_name = params.get("name", "")
            t_args = params.get("arguments") or {}
            try:
                data = dispatch_tool_call(t_name, t_args)
                text_out = json.dumps(data, ensure_ascii=False, indent=2)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": text_out}],
                        "isError": False,
                    },
                }
            except Exception as tool_err:
                err_txt = f"Tool execution error ({t_name}): {tool_err}\n{traceback.format_exc()}"
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": err_txt}],
                        "isError": True,
                    },
                }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    except Exception as e:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32603, "message": str(e)},
        }


def serve_stdio():
    """启动标准 MCP Stdio 循环，自适应 newline-delimited JSON 与 Content-Length 帧。"""
    stdin_buf = sys.stdin.buffer
    use_cl = False
    while True:
        line = stdin_buf.readline()
        if not line:
            break
        s = line.decode("utf-8", errors="replace").strip()
        if not s:
            continue
        if s.lower().startswith("content-length:"):
            use_cl = True
            cl = int(s.split(":", 1)[1].strip())
            # consume remaining headers until blank line
            while True:
                h_line = stdin_buf.readline()
                if not h_line or h_line in (b"\r\n", b"\n"):
                    break
            body = stdin_buf.read(cl).decode("utf-8", errors="replace")
            req = json.loads(body)
        else:
            req = json.loads(s)

        if isinstance(req, list):
            resps = [r for item in req if (r := _handle_rpc_request(item)) is not None]
            if resps:
                _send_message(resps, use_content_length=use_cl)
        else:
            resp = _handle_rpc_request(req)
            if resp is not None:
                _send_message(resp, use_content_length=use_cl)


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--list-tools":
        _REAL_STDOUT.write(json.dumps(TOOLS_SCHEMA, ensure_ascii=False, indent=2) + "\n")
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--cli":
        t_name = sys.argv[2]
        t_args = json.loads(sys.argv[3]) if len(sys.argv) >= 4 and sys.argv[3].strip() else {}
        out = dispatch_tool_call(t_name, t_args)
        _REAL_STDOUT.write(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
        return
    serve_stdio()


if __name__ == "__main__":
    main()
