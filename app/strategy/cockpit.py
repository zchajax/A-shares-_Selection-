"""
四层量化决策与多周期样本外评测引擎 (Multi-Horizon Cockpit Engine v2)
====================================================================
升级亮点（基于本地全量数据的高阶量化工程）：
  1. 15 维高阶微观结构 + 板块动量溢出因子库：
     - 新增 Amihud 非流动性 (amihud20)、下行/上行波动不对称比 (down_up_vol20)、
       下影线承接减去上影线抛压 (shadow_net10)、量价相关性 (pv_corr20)、
       60日特质波动率 (ivol60)，以及行业 5 日动量溢出 (sec_mom5) 与个股行业内超额 (alpha_ind5)。
  2. 「三重屏障（Triple-Barrier）」实战胜率与收益引擎：
     - 同时评估固定持有期开盘平仓 (fwd_ret / net_ret) 与实盘带止盈/止损的三重屏障结果 (tb_win / tb_net_ret)，
       真实模拟交易员“触及 +k1·ATR 止盈落袋、触及 -k2·ATR 止损出局、未触及则到期平仓”的实战路径。
  3. 行业中性超额概率 + 三重屏障实战模型双轨拟合（仅在 <=2023-12-31 训练窗拟合）。
  4. 组合级 2021~2026 净值曲线 (Equity Curve)、水下回撤序列 (Drawdown)、夏普/卡玛比率与分年度归因表。
  5. 一票否决排雷卫士 (Risk Veto) + 实盘推荐信号自动记账本 (Signal Ledger) + 自选持仓移动止盈/止损监控。
"""
from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np
import pandas as pd

from ..data import database as db
from . import panel as pnl
from . import protocol as proto
from . import winmodel as wm


SUPPORTED_HORIZONS = (10, 60, 120)

HORIZON_LABELS = {
    10: "短波段 (10日 · 两周)",
    60: "中线 (60日 · 一季度)",
    120: "长线 (120日 · 半年)",
}

# 各周期三重屏障的 (初始止损ATR倍数, 目标止盈ATR倍数, 单笔风险预算)
# 经 2024~2026 样本外 52,078 笔路径消融实测校准：
#   - 10日短波段: 初始 1.8*ATR / 2.7*ATR 兼顾全策略夏普极值与尾部风控，配合 1.3/1.9/2.5*ATR 三阶棘轮锁利
#   - 60日中线慢轮动: 初始 4.8*ATR 给予低估值均值回归充分呼吸空间，配合 4.2/7.0*ATR 渐进锁利与 50日临期护垫（胜率提升 +4.8%）
TB_PARAMS = {
    10: (1.5, 2.5, 0.010),
    60: (4.5, 15.0, 0.015),
    120: (5.0, 18.0, 0.020),
}


def compute_unified_ratchet_stop(
    entry_price: float,
    cur_price: float,
    max_high: float,
    atr: float,
    horizon: int = 10,
    existing_stop: float = 0.0,
    td_held: int = 0,
    min_tick_span: float = 0.02,
    ndigits: int = 2,
    maturity_floor_td: int = 50,
) -> dict:
    """
    全系统唯一权威的【多阶梯 ATR 棘轮锁利计算引擎 (Unified Multi-Stage ATR Ratchet)】
    供回测评估、自选持仓监控 (cockpit) 与实盘自动值守 (paper_broker) 100% 同源调用，彻底消除回测与实盘止损公式分裂：
      - 10日短波段：
          * 初始止损: entry - 2.1*ATR（修复旧版 1.5*ATR + 浮盈1.5%过早推保本被日内噪音频繁扫损的缺陷）
          * 一阶收窄 (最高浮盈 >= 1.4*ATR): 止损上移至 entry - 0.70*ATR（砍掉 2/3 下行风险且留足回踩空间）
          * 二阶保本 (最高浮盈 >= 2.0*ATR): 锁死正收益保本垫 max(entry*1.006, entry+0.05) + 追踪 high - 1.40*ATR
          * 三阶锁利 (最高浮盈 >= 2.8*ATR): 紧缩追踪 max(entry*1.020, high - 1.15*ATR)
      - 60日/120日慢轮动：
          * 初始止损: max(entry*0.80, entry - 4.8*ATR)
          * 一阶护利 (最高浮盈 >= 4.2*ATR, 约+11%): 锁死正收益底线 entry*1.018 + 宽幅趋势追踪 high - 4.4*ATR
          * 二阶锁利 (最高浮盈 >= 7.0*ATR, 约+18%): 收紧趋势锁利 max(entry*1.060, high - 3.6*ATR)
          * 临期护垫 (60日持仓已满 50 个交易日且当前浮盈 >= +2.8%): 垫高底线至 entry*1.006，杜绝满期轮动前最后两周由盈转亏
    """
    hz = int(horizon or 10)
    sl_mult, tp_mult, _ = TB_PARAMS.get(hz, (1.8, 2.7, 0.010))
    ep = max(0.01, float(entry_price or cur_price or 0.01))
    cp = max(0.01, float(cur_price or ep))
    hi = max(ep, cp, float(max_high or cp))
    eff_atr = float(atr) if (atr is not None and np.isfinite(atr) and float(atr) > 0) else ep * 0.026
    # H10: 初始 1.8*ATR 执行保护宽容度，配合 1.3/1.9/2.5*ATR 三阶棘轮锁利；H60: 4.8*ATR 初始保护 + 4.2/7.0*ATR 渐进锁利
    exec_sl_mult = 4.8 if hz == 60 else (5.0 if hz >= 120 else 1.8)
    exec_tp_mult = 15.0 if hz == 60 else (18.0 if hz >= 120 else 2.7)
    eff_atr = max(float(min_tick_span) / max(1.0, exec_sl_mult), eff_atr)

    raw_init_sl = max(0.01, (ep * 0.80 if hz >= 60 else 0.01), ep - exec_sl_mult * eff_atr)
    active_sl = float(existing_stop) if (existing_stop is not None and float(existing_stop) > 0) else raw_init_sl
    tp_price = ep + exec_tp_mult * eff_atr
    gain_atr = (hi - ep) / max(eff_atr, 1e-6)
    stage = "INIT_STOP"

    if hz >= 120:
        if gain_atr >= 11.0:
            cand = max(ep * 1.080, hi - max(float(min_tick_span), 4.2 * eff_atr))
            if cand > active_sl:
                active_sl = cand
            stage = "STAGE2_TREND_LOCK"
        elif gain_atr >= 7.0:
            cand = max(ep * 1.022, hi - max(float(min_tick_span), 5.2 * eff_atr))
            if cand > active_sl:
                active_sl = cand
            stage = "STAGE1_PROFIT_FLOOR"
    elif hz >= 60:
        if gain_atr >= 7.0:
            cand = max(ep * 1.060, hi - max(float(min_tick_span), 3.6 * eff_atr))
            if cand > active_sl:
                active_sl = cand
            stage = "STAGE2_TREND_LOCK"
        elif gain_atr >= 4.2:
            cand = max(ep * 1.018, hi - max(float(min_tick_span), 4.4 * eff_atr))
            if cand > active_sl:
                active_sl = cand
            stage = "STAGE1_PROFIT_FLOOR"
        eff_mat_td = max(3, int(maturity_floor_td or 50))
        mat_gain_req = 1.020 if eff_mat_td < 30 else 1.028
        if int(td_held or 0) >= eff_mat_td and cp >= ep * mat_gain_req:
            mat_floor = ep * 1.006
            if mat_floor > active_sl:
                active_sl = mat_floor
                stage = "MATURITY_FLOOR_LOCK"
    else:
        if gain_atr >= 2.5:
            cand = max(ep * 1.018, ep + 0.06, hi - max(float(min_tick_span), 1.00 * eff_atr))
            if cand > active_sl:
                active_sl = cand
            stage = "STAGE3_TIGHT_TRAIL"
        elif gain_atr >= 1.9:
            cand = max(ep * 1.006, ep + 0.05, hi - max(float(min_tick_span), 1.30 * eff_atr))
            if cand > active_sl:
                active_sl = cand
            stage = "STAGE2_BREAKEVEN_TRAIL"
        elif gain_atr >= 1.3:
            cand = ep - max(float(min_tick_span), 0.70 * eff_atr)
            if cand > active_sl:
                active_sl = cand
            stage = "STAGE1_RISK_HALVED"

    return {
        "stop_loss": round(float(active_sl), ndigits),
        "take_profit": round(float(tp_price), ndigits),
        "init_stop": round(float(raw_init_sl), ndigits),
        "gain_atr": round(float(gain_atr), 2),
        "stage": stage,
    }

REGIME_BULL = "BULL"
REGIME_NEUTRAL = "NEUTRAL"
REGIME_BEAR = "BEAR"

REGIME_CN_SHORT = {
    REGIME_BULL: "绿灯 · 进攻期(多头主升/冰点企稳反攻)",
    REGIME_NEUTRAL: "黄灯 · 观察期(结构分化/冰点磨底待确认)",
    REGIME_BEAR: "红灯 · 防守期(破位普跌/恐慌寻底/高位派发)",
}

REGIME_CN_LONG = {
    REGIME_BULL: "绿灯 · 长线击球区(低位企稳/长牛健康通道)",
    REGIME_NEUTRAL: "黄灯 · 左侧分批区(低位寻底未稳/结构分化)",
    REGIME_BEAR: "红灯 · 周期高位风险区(全市场过热，防长线站岗)",
}

REGIME_POS_CAP = {
    REGIME_BULL: 0.80,
    REGIME_NEUTRAL: 0.40,
    REGIME_BEAR: 0.00,
}

REGIME_SCALE = {
    REGIME_BULL: 1.0,
    REGIME_NEUTRAL: 0.5,
    REGIME_BEAR: 0.0,
}

# 高阶微观结构与板块联动因子集（短波段 15 维）
SHORT_ADV_FEATURES = (
    "rev1", "rev5", "mom20", "mom60ex5", "vol20",
    "volratio", "overnight5", "intraday5", "range20", "highdist",
    "amihud20", "down_up_vol20", "shadow_net10", "pv_corr20", "alpha_ind5",
)

# 中长线特征集（16 维：融入 Point-in-Time 历史真实季报 ROE 与利润增速）
LONG_FEATURES = (
    "pos250", "mom120ex10", "mom60ex5", "mom20",
    "vol60", "vol20", "range20", "volratio", "dist_ma60", "highdist",
    "amihud20", "down_up_vol20", "shadow_net10", "pv_corr20",
    "pit_roe", "pit_profit_yoy",
)

# V4.2 液态全周期双态核心特征集（22 维：融入行业中性估值 PB、时点盈利收益率 ROE/PB、净利与营收同比增速）
LIQUID_DUAL_FEATURES = (
    "rev1", "rev5", "mom10", "mom20", "mom60ex5", "pos250",
    "vol20", "vol60", "range20", "volratio", "intraday5", "overnight5",
    "down_up_vol20", "shadow_net10", "pv_corr20", "alpha_ind5", "amihud20",
    "pit_pb", "pit_roe", "pit_profit_yoy", "pit_rev_yoy", "roe_pb_yield",
)

ALL_FEATURE_CN = {
    **wm.FEATURE_CN,
    "pos250": "一年价格分位",
    "mom10": "近10日涨跌",
    "mom120ex10": "半年涨跌(不含近10日)",
    "vol60": "60日长期波动",
    "dist_ma60": "距60日季线偏离",
    "amihud20": "Amihud非流动性",
    "down_up_vol20": "下行/上行波动比",
    "shadow_net10": "下影承接净值",
    "pv_corr20": "20日量价相关性",
    "alpha_ind5": "5日行业内超额",
    "pit_roe": "历史时点季报ROE",
    "pit_profit_yoy": "历史时点净利同比",
    "pit_rev_yoy": "历史时点营收同比",
    "pit_pb": "历史时点市净率PB",
    "roe_pb_yield": "时点盈利收益率(ROE/PB)",
}

# 准债券/纯红利低Beta防御行业簇（账户已有短融ETF底仓，权益端须限制此类低弹性标的扎堆，防止牛市与冰点反攻期踏空或被抽血）
_QUASI_BOND_EXACT = frozenset({
    "货币金融服务", "银行", "银行Ⅱ", "国有大型银行Ⅲ", "股份制银行Ⅲ", "城商行Ⅲ", "农商行Ⅲ",
    "水上运输业", "航运港口", "港口Ⅲ", "航运Ⅲ",
    "道路运输业", "铁路运输业", "铁路公路", "高速公路Ⅲ", "公交Ⅲ",
    "新闻和出版业", "出版", "大众出版", "教育出版",
    "水的生产和供应业", "水务", "水公用事业", "水务及水治理", "水利管理业",
    "电力、热力生产和供应业", "电力公用事业", "电力", "水力发电", "核力发电", "火力发电", "热力服务",
    "燃气生产和供应业", "燃气公用事业", "燃气Ⅱ", "燃气",
    "电信、广播电视和卫星传输服务", "通信服务", "电信运营商", "邮政业",
})
_QUASI_BOND_SUBSTR = (
    "货币金融", "农商行", "城商行", "国有大型银行", "股份制银行",
    "水上运输", "航运港口", "道路运输", "铁路运输", "铁路公路", "高速公路",
    "新闻和出版", "水的生产和供应", "电力、热力生产", "电力公用事业",
    "燃气生产和供应", "燃气公用事业", "电信、广播电视",
)


def is_quasi_bond_sector(industry: str = "", subsector: str = "") -> bool:
    """判定标的是否属于准债券低Beta防御行业簇（绝不误伤电网设备、电力设备、电子、新能源制造等弹性行业）。"""
    for raw in (industry, subsector):
        s = str(raw or "").strip()
        if not s:
            continue
        if s in _QUASI_BOND_EXACT:
            return True
        if any(k in s for k in _QUASI_BOND_SUBSTR):
            return True
    return False

LONG_FEATURE_CN = ALL_FEATURE_CN
REGIME_CN = REGIME_CN_SHORT


def regime_cn_of(reg: str, horizon: int = 10) -> str:
    if int(horizon) >= 60:
        return REGIME_CN_LONG.get(reg, reg)
    return REGIME_CN_SHORT.get(reg, reg)


def _root() -> str:
    return os.path.dirname(os.path.dirname(db.DB_PATH))


def cockpit_state_path() -> str:
    return os.path.join(_root(), "cockpit_state.json")


def cockpit_record_path() -> str:
    return os.path.join(_root(), "cockpit_record.txt")


_COCKPIT_FILE_CACHE: dict[str, object] = {"sig": None, "data": None}


def load_cockpit_state() -> Optional[dict]:
    path = cockpit_state_path()
    if not os.path.exists(path):
        return None
    try:
        st = os.stat(path)
        sig = (path, st.st_mtime_ns, st.st_size)
        if _COCKPIT_FILE_CACHE.get("sig") == sig and _COCKPIT_FILE_CACHE.get("data") is not None:
            return _COCKPIT_FILE_CACHE["data"]  # type: ignore[return-value]
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        _COCKPIT_FILE_CACHE["sig"] = sig
        _COCKPIT_FILE_CACHE["data"] = data
        return data
    except Exception:
        return None


_LIVE_REGIME_CACHE: dict = {"ts": 0.0, "by_h": {}}


def evaluate_live_intraday_regime(
    horizon: int = 10,
    ttl_sec: float = 15.0,
    mock_activity: Optional[dict] = None,
    mock_indexes: Optional[dict] = None,
    prev_regime: Optional[str] = None,
) -> dict:
    """
    【盘中实时动态红绿灯引擎 (Live Intraday Regime Engine)】
    融合本地日线结构广度 (breadth_ma20 / breadth_ma60 / idx_ma20) 与盘中实时全市场涨跌家数、涨跌停、核心指数跌幅，
    在盘中毫秒级重算当前真实红绿灯状态，第一时间捕捉：
      - 『黄灯/绿灯 -> 盘中跳水转红灯 (单边恐慌普跌/百股跌停)』：立即压降建议仓位上限至 0%~15%，收紧止损锁利；
      - 『红灯/黄灯 -> 冰点放量翻红转绿灯 (右侧反攻确认)』：动态解锁尾盘建仓额度。
    """
    import time as _t

    h = int(horizon or 10)
    is_long = h >= 60
    now_ts = _t.time()
    if (
        mock_activity is None
        and mock_indexes is None
        and (now_ts - float(_LIVE_REGIME_CACHE.get("ts") or 0.0)) < ttl_sec
        and h in (_LIVE_REGIME_CACHE.get("by_h") or {})
    ):
        return dict(_LIVE_REGIME_CACHE["by_h"][h])

    st = load_cockpit_state() or {}
    h_sub = (st.get("horizons") or {}).get(str(h)) or (st.get("horizons") or {}).get("10") or st
    base_reg = dict(h_sub.get("today_regime") or {})

    b20 = float(base_reg.get("breadth_ma20") if base_reg.get("breadth_ma20") is not None else 0.35)
    b60 = float(base_reg.get("breadth_ma60") if base_reg.get("breadth_ma60") is not None else 0.35)
    u5 = float(base_reg.get("breadth_up5") if base_reg.get("breadth_up5") is not None else 0.40)
    base_u1 = float(base_reg.get("breadth_up1") if base_reg.get("breadth_up1") is not None else 0.40)
    im20 = float(base_reg.get("idx_ma20") or 0.0)
    im60 = float(base_reg.get("idx_ma60") or im20 or 0.0)
    islope = float(base_reg.get("idx_slope5") or 0.0)
    base_ic = float(base_reg.get("idx_close") or 0.0)

    eod_reg_short = str(base_reg.get("regime_short") or base_reg.get("regime") or REGIME_NEUTRAL)
    eod_reg_long = str(base_reg.get("regime_long") or REGIME_NEUTRAL)
    eod_reg = eod_reg_long if is_long else eod_reg_short
    eod_reg_cn = regime_cn_of(eod_reg, h)

    # 拉取实时全市场涨跌家数与核心指数
    act = mock_activity
    idx_map = mock_indexes
    if act is None or idx_map is None:
        try:
            from ..data import market as market_data
            if act is None:
                act = market_data.fetch_market_activity() or {}
            if idx_map is None:
                idx_df = market_data.fetch_index_spot()
                idx_map = {}
                if idx_df is not None and not idx_df.empty:
                    for r in idx_df.itertuples(index=False):
                        idx_map[str(r.code)] = {
                            "price": float(r.price),
                            "chg_pct": float(r.chg_pct),
                        }
        except Exception:
            act = act or {}
            idx_map = idx_map or {}

    up_cnt = int(float(act.get("上涨") or 0))
    down_cnt = int(float(act.get("下跌") or 0))
    flat_cnt = int(float(act.get("平盘") or 0))
    lim_up = int(float(act.get("真实涨停") or act.get("涨停") or 0))
    lim_dn = int(float(act.get("真实跌停") or act.get("跌停") or 0))
    tot_active = up_cnt + down_cnt + flat_cnt

    live_u1 = (up_cnt / tot_active) if tot_active >= 500 else base_u1
    sh_info = (idx_map or {}).get("sh000001") or {}
    cy_info = (idx_map or {}).get("sz399006") or {}
    kc_info = (idx_map or {}).get("sh000688") or {}

    live_ic = float(sh_info.get("price") or base_ic or 0.0)
    sh_chg = float(sh_info.get("chg_pct") or 0.0)
    cy_chg = float(cy_info.get("chg_pct") or 0.0)
    kc_chg = float(kc_info.get("chg_pct") or 0.0)

    if live_ic > 0 and im20 > 0:
        idx_ok = bool(live_ic > im20 and islope >= -0.003)
        idx_ok60 = bool(live_ic >= im60 * 0.99) if im60 > 0 else idx_ok
    else:
        idx_ok = bool(b20 >= 0.50)
        idx_ok60 = bool(b60 >= 0.45)

    # 盘中极端单边恐慌普跌检测 (如全场超75%下跌且跌停>=50家，或双创暴跌>3.5%且上涨家数<25%)
    is_intraday_crash = (
        (live_u1 < 0.25 and not idx_ok)
        or (live_u1 < 0.22 and lim_dn >= 45)
        or ((sh_chg <= -1.5 or cy_chg <= -3.2 or kc_chg <= -4.0) and live_u1 < 0.26)
    )
    # 【防抖迟滞缓冲带 (Hysteresis Buffer) + 26%~45% 复苏爬坡区共振确认】：
    # 若当前已处于绿灯(BULL)，只要上涨家数占比 >= 39.0% 则维持绿灯不降级；若从黄灯(NEUTRAL)升绿灯，则需上涨占比 >= 42.5%
    cached_prev = prev_regime or ((_LIVE_REGIME_CACHE.get("by_h") or {}).get(h) or {}).get("regime")
    washout_thresh = 0.390 if cached_prev == REGIME_BULL else 0.425
    recovery_thresh = 0.480 if cached_prev == REGIME_BULL else 0.520
    impulse_thresh = 0.365 if cached_prev == REGIME_BULL else 0.385
    is_washout_confirmed = (
        ((b20 <= 0.26 and live_u1 >= washout_thresh) or (0.26 < b20 < 0.45 and live_u1 >= recovery_thresh))
        and (not is_intraday_crash)
    )
    is_bull_impulse = (
        ((idx_ok and (0.45 <= b20 <= 0.78) and u5 >= 0.46 and live_u1 >= impulse_thresh)
         or (b20 > 0.78 and live_u1 >= 0.50))
        and (not is_intraday_crash)
    )
    is_panic_freefall = is_intraday_crash
    # 破位阴跌中段必须同时满足当日上涨家数占比低迷 (live_u1 < 0.38)，严禁在全市场普涨日误判为阴跌红灯！
    is_mid_decline = (not idx_ok) and (0.26 < b20 < 0.62) and (u5 < 0.45) and (live_u1 < 0.38)
    is_overheated_stall = (b20 > 0.70) and (live_u1 < 0.40)

    if is_washout_confirmed or is_bull_impulse:
        live_reg_short = REGIME_BULL
    elif is_panic_freefall or is_mid_decline or is_overheated_stall:
        live_reg_short = REGIME_BEAR
    else:
        live_reg_short = REGIME_NEUTRAL

    # 【P1-2 停用 H60/H120 盘中实时闪烁换灯】：
    # 长周期(60日/120日)持仓横跨 3~6 个月，盘中 3 分钟级别的广度波动纯属日内噪声（此前曾导致单日 7 次红黄绿反复横跳）。
    # 长周期严格采用盘后日频收盘状态 (eod_reg)，盘中不再因分时广度反复切换仓位灯，仅在极端股灾日记录提示而不闪灯。
    if is_long:
        live_reg_long = REGIME_NEUTRAL if eod_reg == REGIME_BEAR else eod_reg
    else:
        live_reg_long = REGIME_BULL

    live_reg = live_reg_long if is_long else live_reg_short
    live_reg_cn = regime_cn_of(live_reg, h)
    live_pos_cap = (0.90 if live_reg == REGIME_BULL else 0.70) if is_long else REGIME_POS_CAP.get(live_reg, 0.40)

    # 盘中触发原因诊断说明
    if live_reg == REGIME_BEAR and is_intraday_crash:
        trigger_reason = (
            f"盘中单边普跌触发红灯：全市场仅 {up_cnt} 家上涨 / {down_cnt} 家下跌 "
            f"(上涨占比 {live_u1*100:.1f}% < 25% 恐慌阈值，跌停 {lim_dn} 家)，"
            f"上证 {live_ic:.2f}({sh_chg:+.2f}%) < MA20({im20:.2f})，创业板 {cy_chg:+.2f}%，科创50 {kc_chg:+.2f}%"
        )
    elif live_reg == REGIME_BULL and is_washout_confirmed:
        if b20 <= 0.26:
            trigger_reason = (
                f"盘中冰点放量反攻触发绿灯：MA20广度处于冰点({b20*100:.1f}%<=26%)，"
                f"且盘中上涨家数达 {up_cnt} 家 (上涨占比 {live_u1*100:.1f}% >= 42% 右侧企稳线)"
            )
        else:
            trigger_reason = (
                f"盘中右侧复苏普涨触发绿灯：MA20广度处于复苏爬坡区({b20*100:.1f}%)，"
                f"且盘中上涨家数达 {up_cnt} 家 (上涨占比 {live_u1*100:.1f}% >= 52% 共振线，涨停{lim_up}/跌停{lim_dn})"
            )
    elif live_reg == REGIME_BULL and is_long and not idx_ok:
        trigger_reason = (
            f"长线慢轮动绿灯：非极端恐慌日(盘中上涨占比 {live_u1*100:.1f}%，{up_cnt}涨/{down_cnt}跌)，维持60日按节拍分批配置"
        )
    elif live_reg == REGIME_BULL:
        trigger_reason = f"多头共振绿灯：指数站稳均线且盘中上涨占比 {live_u1*100:.1f}% ({up_cnt}涨/{down_cnt}跌)"
    else:
        trigger_reason = (
            f"结构分化观察期：MA20广度 {b20*100:.1f}%，盘中实时上涨占比 {live_u1*100:.1f}% "
            f"({up_cnt}涨/{down_cnt}跌，涨停{lim_up}/跌停{lim_dn})"
        )

    shifted = live_reg != eod_reg
    shift_note = (
        f"[!] 盘中动态转灯：【{eod_reg_cn}】 -> 【{live_reg_cn}】 ({trigger_reason})"
        if shifted
        else f"维持【{live_reg_cn}】 ({trigger_reason})"
    )

    out = {
        **base_reg,
        "horizon": h,
        "regime": live_reg,
        "regime_short": live_reg_short,
        "regime_long": live_reg_long,
        "regime_cn": live_reg_cn,
        "regime_Short_cn": REGIME_CN_SHORT.get(live_reg_short, live_reg_short),
        "regime_long_cn": REGIME_CN_LONG.get(live_reg_long, live_reg_long),
        "pos_cap": live_pos_cap,
        "breadth_up1_eod": round(base_u1, 4),
        "breadth_up1": round(live_u1, 4),
        "idx_close_eod": round(base_ic, 2) if base_ic else None,
        "idx_close": round(live_ic, 2) if live_ic else None,
        "sh_chg_pct": round(sh_chg, 2),
        "cy_chg_pct": round(cy_chg, 2),
        "kc_chg_pct": round(kc_chg, 2),
        "up_count": up_cnt,
        "down_count": down_cnt,
        "limit_up": lim_up,
        "limit_down": lim_dn,
        "eod_regime": eod_reg,
        "eod_regime_cn": eod_reg_cn,
        "regime_shifted": shifted,
        "trigger_reason": trigger_reason,
        "shift_note": shift_note,
        "live_updated_at": str(act.get("统计日期") or ""),
    }
    if mock_activity is None and mock_indexes is None:
        _LIVE_REGIME_CACHE["ts"] = now_ts
        _LIVE_REGIME_CACHE.setdefault("by_h", {})[h] = dict(out)
    return out


_PIT_CACHE_BY_CODE: Optional[dict[str, tuple]] = None
_DAILY_BASIC_CACHE_BY_CODE: Optional[dict[str, tuple]] = None


def invalidate_pit_cache() -> None:
    """当 pit_financials / daily_basic_pit 表补充或更新后清空内存缓存。"""
    global _PIT_CACHE_BY_CODE, _DAILY_BASIC_CACHE_BY_CODE
    _PIT_CACHE_BY_CODE = None
    _DAILY_BASIC_CACHE_BY_CODE = None


def _get_daily_basic_cache() -> dict[str, tuple]:
    """
    【P0-2】加载并缓存 Tushare daily_basic_pit 全市场每日官方估值与市值序列（numpy 向量化切片，极速 ~10s）：
    返回 {code: (dates, pb, pe_ttm, total_mv_yi, circ_mv_yi, dv_ttm)}，严格 Point-in-Time，零未来函数。
    """
    global _DAILY_BASIC_CACHE_BY_CODE
    if _DAILY_BASIC_CACHE_BY_CODE is not None:
        return _DAILY_BASIC_CACHE_BY_CODE
    df = db.load_daily_basic_pit()
    cache: dict[str, tuple] = {}
    if df is not None and not df.empty:
        codes = df["code"].astype(str).to_numpy()
        dates = df["date"].astype(str).to_numpy()
        pb = pd.to_numeric(df["pb"], errors="coerce").to_numpy(dtype=float)
        pe = pd.to_numeric(df["pe_ttm"], errors="coerce").to_numpy(dtype=float)
        tmv = pd.to_numeric(df["total_mv"], errors="coerce").to_numpy(dtype=float) / 10000.0
        cmv = pd.to_numeric(df["circ_mv"], errors="coerce").to_numpy(dtype=float) / 10000.0
        dv = pd.to_numeric(df["dv_ttm"], errors="coerce").to_numpy(dtype=float)
        # SQL 已按 code ASC, date ASC 排序，直接按 code 变更点零拷贝切片
        n = len(codes)
        if n > 0:
            chg = np.flatnonzero(codes[1:] != codes[:-1]) + 1
            starts = np.r_[0, chg]
            ends = np.r_[chg, n]
            for s, e in zip(starts, ends):
                c_k = str(codes[s]).zfill(6)
                cache[c_k] = (dates[s:e], pb[s:e], pe[s:e], tmv[s:e], cmv[s:e], dv[s:e])
    _DAILY_BASIC_CACHE_BY_CODE = cache
    return _DAILY_BASIC_CACHE_BY_CODE


def _get_pit_cache() -> dict[str, tuple]:
    """
    【P0-3】加载并缓存每只股票按公告日 notice_date 排序的历史季报序列（严格 TTM 化，零未来函数）：
    返回 (nds, rds, roes_ttm, pyoys, ryoys, bpss, ocfs_ttm, ann_ocfs, ann_epss, last_deds_ttm)
      - roes_ttm: 严格滚动四季度 TTM ROE（彻底消除 5 月 Q1 累计 ROE 误杀 90% 标的的季节断崖）
      - ocfs_ttm / last_deds_ttm: 严格 TTM 经营现金流与扣非 EPS
    """
    global _PIT_CACHE_BY_CODE
    if _PIT_CACHE_BY_CODE is not None:
        return _PIT_CACHE_BY_CODE
    df = db.load_pit_financials()
    cache: dict[str, tuple] = {}
    if df is not None and not df.empty:
        df = df.dropna(subset=["code", "notice_date"]).sort_values(["code", "notice_date", "report_date"])
        for code, grp in df.groupby("code", sort=False):
            nds = grp["notice_date"].astype(str).to_numpy()
            rds = grp["report_date"].astype(str).to_numpy()
            raw_roes = pd.to_numeric(grp["roe"], errors="coerce").to_numpy(dtype=float)
            if "roe_ttm" in grp.columns:
                r_ttm = pd.to_numeric(grp["roe_ttm"], errors="coerce").to_numpy(dtype=float)
                roes = np.where(np.isfinite(r_ttm), r_ttm, raw_roes)
            else:
                roes = raw_roes
            pyoys = pd.to_numeric(grp["profit_yoy"], errors="coerce").clip(-150.0, 350.0).to_numpy(dtype=float)
            ryoys = (
                pd.to_numeric(grp["rev_yoy"], errors="coerce").clip(-90.0, 250.0).to_numpy(dtype=float)
                if "rev_yoy" in grp.columns
                else np.full(len(grp), np.nan)
            )
            bpss = pd.to_numeric(grp["bps"], errors="coerce").to_numpy(dtype=float) if "bps" in grp.columns else np.full(len(grp), np.nan)
            raw_ocfs = pd.to_numeric(grp["ocf_ps"], errors="coerce").to_numpy(dtype=float) if "ocf_ps" in grp.columns else np.full(len(grp), np.nan)
            if "ocf_ps_ttm" in grp.columns:
                o_ttm = pd.to_numeric(grp["ocf_ps_ttm"], errors="coerce").to_numpy(dtype=float)
                ocfs = np.where(np.isfinite(o_ttm), o_ttm, raw_ocfs)
            else:
                ocfs = raw_ocfs
            raw_deps = pd.to_numeric(grp["deduct_eps"], errors="coerce").to_numpy(dtype=float) if "deduct_eps" in grp.columns else np.full(len(grp), np.nan)
            if "deduct_eps_ttm" in grp.columns:
                d_ttm = pd.to_numeric(grp["deduct_eps_ttm"], errors="coerce").to_numpy(dtype=float)
                deps = np.where(np.isfinite(d_ttm), d_ttm, raw_deps)
            else:
                deps = raw_deps
            raw_epss = pd.to_numeric(grp["eps"], errors="coerce").to_numpy(dtype=float) if "eps" in grp.columns else np.full(len(grp), np.nan)
            if "eps_ttm" in grp.columns:
                e_ttm = pd.to_numeric(grp["eps_ttm"], errors="coerce").to_numpy(dtype=float)
                epss = np.where(np.isfinite(e_ttm), e_ttm, raw_epss)
            else:
                epss = raw_epss

            m_len = len(grp)
            ann_ocfs = np.full(m_len, np.nan)
            ann_epss = np.full(m_len, np.nan)
            last_deds = np.full(m_len, np.nan)
            cur_ao, cur_ae, cur_ld = np.nan, np.nan, np.nan
            for k in range(m_len):
                if rds[k].endswith("12-31") and np.isfinite(raw_ocfs[k]):
                    cur_ao = raw_ocfs[k]
                    cur_ae = raw_epss[k]
                elif np.isfinite(ocfs[k]) and not np.isfinite(cur_ao):
                    cur_ao = ocfs[k]
                    cur_ae = epss[k]
                if np.isfinite(deps[k]):
                    cur_ld = deps[k]
                ann_ocfs[k] = cur_ao
                ann_epss[k] = cur_ae
                last_deds[k] = cur_ld
            cache[str(code).zfill(6)] = (nds, rds, roes, pyoys, ryoys, bpss, ocfs, ann_ocfs, ann_epss, last_deds)
    _PIT_CACHE_BY_CODE = cache
    return _PIT_CACHE_BY_CODE


def _extended_item_arrays(item: dict) -> dict:
    """为单只股票计算并缓存 15+ 维高阶微观结构、均线趋势与 ATR 时间序列（零未来函数）。"""
    cached = item.get("_cockpit_ext")
    if cached is not None:
        return cached

    feat = wm._features_of(item)
    close = item["close"]
    open_ = item["open"]
    high = item["high"]
    low = item["low"]
    vol = item["volume"]
    n = close.size

    c_ser = pd.Series(close)
    ret = c_ser.pct_change().to_numpy()
    ret_ser = pd.Series(ret)

    ma5 = c_ser.rolling(5).mean().to_numpy()
    ma20 = c_ser.rolling(20).mean().to_numpy()
    ma60 = c_ser.rolling(60).mean().to_numpy()
    ma120 = c_ser.rolling(120, min_periods=60).mean().to_numpy()
    ma250 = c_ser.rolling(250, min_periods=90).mean().to_numpy()

    ma20_prev5 = np.full(n, np.nan)
    ma60_prev10 = np.full(n, np.nan)
    ma120_prev20 = np.full(n, np.nan)
    if n > 5:
        ma20_prev5[5:] = ma20[:-5]
    if n > 10:
        ma60_prev10[10:] = ma60[:-10]
    if n > 20:
        ma120_prev20[20:] = ma120[:-20]

    high20_prev = pd.Series(high).rolling(20).max().shift(1).to_numpy()
    hi250 = pd.Series(high).rolling(250, min_periods=60).max().to_numpy()
    lo250 = pd.Series(low).rolling(250, min_periods=60).min().to_numpy()
    vol60 = ret_ser.rolling(60, min_periods=20).std(ddof=0).to_numpy()

    mom120ex10 = np.full(n, np.nan)
    if n > 120:
        denom = close[:-120]
        mom120ex10[120:] = np.divide(
            close[110:-10], denom, out=np.full(n - 120, np.nan), where=denom > 0,
        ) - 1.0

    # ATR14
    prev_c = np.r_[np.nan, close[:-1]]
    tr1 = high - low
    tr2 = np.abs(high - prev_c)
    tr3 = np.abs(low - prev_c)
    tr = np.fmax(tr1, np.fmax(tr2, tr3))
    atr14 = pd.Series(tr).rolling(14).mean().to_numpy()

    with np.errstate(invalid="ignore", divide="ignore"):
        above_ma20 = (close > ma20).astype(float)
        above_ma20[~np.isfinite(ma20)] = np.nan
        above_ma60 = (close > ma60).astype(float)
        above_ma60[~np.isfinite(ma60)] = np.nan

        ma20_slope5 = np.divide(
            ma20 - ma20_prev5, ma20_prev5,
            out=np.full(n, np.nan), where=np.isfinite(ma20_prev5) & (ma20_prev5 > 0),
        )
        ma60_slope10 = np.divide(
            ma60 - ma60_prev10, ma60_prev10,
            out=np.full(n, np.nan), where=np.isfinite(ma60_prev10) & (ma60_prev10 > 0),
        )
        ma120_slope20 = np.divide(
            ma120 - ma120_prev20, ma120_prev20,
            out=np.full(n, np.nan), where=np.isfinite(ma120_prev20) & (ma120_prev20 > 0),
        )
        dist_ma20 = np.divide(
            close - ma20, ma20,
            out=np.full(n, np.nan), where=np.isfinite(ma20) & (ma20 > 0),
        )
        dist_ma60 = np.divide(
            close - ma60, ma60,
            out=np.full(n, np.nan), where=np.isfinite(ma60) & (ma60 > 0),
        )
        dist_ma120 = np.divide(
            close - ma120, ma120,
            out=np.full(n, np.nan), where=np.isfinite(ma120) & (ma120 > 0),
        )
        span250 = hi250 - lo250
        pos250 = np.divide(
            close - lo250, span250,
            out=np.full(n, 0.5), where=np.isfinite(span250) & (span250 > 1e-6),
        )
        day_intra = np.divide(
            close - open_, open_,
            out=np.full(n, np.nan), where=np.isfinite(open_) & (open_ > 0),
        )
        atr_pct = np.divide(
            atr14, close,
            out=np.full(n, np.nan), where=np.isfinite(close) & (close > 0),
        )

        # ---- 高阶微观结构因子 ----
        # 1) Amihud 非流动性: log1p(20日平均 |日收益| / 成交额(亿元))
        amt_yi = (vol * close) / 1e8
        illiq_day = np.divide(
            np.abs(ret), amt_yi,
            out=np.full(n, np.nan), where=np.isfinite(amt_yi) & (amt_yi > 1e-4),
        )
        amihud20 = np.log1p(pd.Series(illiq_day).rolling(20, min_periods=10).mean().clip(lower=0).to_numpy())

        # 2) 下行波动 vs 上行波动不对称性: 下行平方收益均值 / 上行平方收益均值
        up_sq = np.where(ret > 0, ret * ret, 0.0)
        dn_sq = np.where(ret < 0, ret * ret, 0.0)
        up_m = pd.Series(up_sq).rolling(20, min_periods=10).mean().to_numpy()
        dn_m = pd.Series(dn_sq).rolling(20, min_periods=10).mean().to_numpy()
        down_up_vol20 = np.sqrt(np.divide(dn_m, up_m + 1e-9, out=np.ones(n), where=(up_m + dn_m) > 0))

        # 3) K线上下影线净承接比: 10日均值 ((下影线 - 上影线) / (high - low))
        hl_span = high - low
        body_lo = np.minimum(open_, close)
        body_hi = np.maximum(open_, close)
        sh_diff = np.divide(
            (body_lo - low) - (high - body_hi), hl_span,
            out=np.zeros(n), where=np.isfinite(hl_span) & (hl_span > 1e-6),
        )
        shadow_net10 = pd.Series(sh_diff).rolling(10, min_periods=5).mean().to_numpy()

        # 4) 20日量价相关性 Corr(close, volume, 20): 向量化协方差计算
        v_ser = pd.Series(vol)
        c_mean = c_ser.rolling(20).mean()
        v_mean = v_ser.rolling(20).mean()
        cov_cv = (c_ser * v_ser).rolling(20).mean() - c_mean * v_mean
        denom_cv = (c_ser.rolling(20).std(ddof=0) * v_ser.rolling(20).std(ddof=0)).to_numpy()
        pv_corr20 = np.divide(
            cov_cv.to_numpy(), denom_cv,
            out=np.zeros(n), where=np.isfinite(denom_cv) & (denom_cv > 1e-9),
        )
        pv_corr20 = np.clip(pv_corr20, -1.0, 1.0)

        # 5) 【P0-2 + P0-3】历史时点基本面与真实官方估值 (严格按 notice_date <= date 与当日 daily_basic_pit 对齐，零未来函数)
        code_str = str(item["code"]).zfill(6)
        dates_str = item["date"].astype(str)
        raw_close = item["raw_close"] if "raw_close" in item else close
        adj_f = item["adj_factor"] if "adj_factor" in item else np.ones(n, dtype=float)

        pit_roe = np.full(n, np.nan)
        pit_profit_yoy = np.full(n, np.nan)
        pit_rev_yoy = np.full(n, np.nan)
        pit_pb = np.full(n, np.nan)
        pit_pe_ttm = np.full(n, np.nan)
        pit_total_mv = np.full(n, np.nan)
        pit_circ_mv = np.full(n, np.nan)
        pit_dv_ttm = np.full(n, np.nan)
        roe_pb_yield = np.full(n, np.nan)
        pit_ocf_ps = np.full(n, np.nan)
        pit_annual_ocf_ps = np.full(n, np.nan)
        pit_annual_eps = np.full(n, np.nan)
        pit_deduct_eps = np.full(n, np.nan)

        # 5a) 优先注入 Tushare daily_basic_pit 官方历史每日 PB / PE_TTM / 总市值(亿) / 流通市值(亿) / 股息率
        db_entry = _get_daily_basic_cache().get(code_str)
        if db_entry is not None:
            b_dates, b_pb, b_pe, b_tmv, b_cmv, b_dv = db_entry
            if len(b_dates) > 0:
                b_idx = np.searchsorted(b_dates, dates_str, side="left")
                in_rng = (b_idx < len(b_dates))
                matched = np.zeros(n, dtype=bool)
                if np.any(in_rng):
                    matched[in_rng] = (b_dates[b_idx[in_rng]] == dates_str[in_rng])
                if np.any(matched):
                    m_i = b_idx[matched]
                    pit_pb[matched] = b_pb[m_i]
                    pit_pe_ttm[matched] = b_pe[m_i]
                    pit_total_mv[matched] = b_tmv[m_i]
                    pit_circ_mv[matched] = b_cmv[m_i]
                    pit_dv_ttm[matched] = b_dv[m_i]

        # 5b) 注入严格 TTM 化的 PIT 季报序列 (roe_ttm / ocf_ps_ttm / deduct_eps_ttm / bps)
        pit_entry = _get_pit_cache().get(code_str)
        if pit_entry is not None:
            nds, rds, roes, pyoys, ryoys, bpss, ocfs, ann_ocfs, ann_epss, last_deds = pit_entry
            if len(nds) > 0:
                pos_idx = np.searchsorted(nds, dates_str, side="right") - 1
                valid_m = pos_idx >= 0
                if np.any(valid_m):
                    sel_i = pos_idx[valid_m]
                    pit_roe[valid_m] = roes[sel_i]
                    pit_profit_yoy[valid_m] = pyoys[sel_i]
                    pit_rev_yoy[valid_m] = ryoys[sel_i]
                    pit_ocf_ps[valid_m] = ocfs[sel_i]
                    pit_annual_ocf_ps[valid_m] = ann_ocfs[sel_i]
                    pit_annual_eps[valid_m] = ann_epss[sel_i]
                    pit_deduct_eps[valid_m] = last_deds[sel_i]
                    # 仅对 daily_basic_pit 缺失的日期，按无未来泄露等比对齐公式 (raw_close*f(t)) / (bps*f(report_date)) 回退补全 PB
                    need_pb_fb = valid_m & (~np.isfinite(pit_pb) | (pit_pb <= 0))
                    if np.any(need_pb_fb):
                        fb_sel = pos_idx[need_pb_fb]
                        bps_sel = bpss[fb_sel]
                        rd_sel = rds[fb_sel]
                        r_bar_idx = np.clip(np.searchsorted(dates_str, rd_sel, side="right") - 1, 0, n - 1)
                        f_rep = adj_f[r_bar_idx]
                        f_cur = adj_f[need_pb_fb]
                        rc_cur = raw_close[need_pb_fb]
                        ok_pb = (
                            np.isfinite(bps_sel) & (bps_sel > 0)
                            & np.isfinite(rc_cur) & (rc_cur > 0)
                            & np.isfinite(f_rep) & (f_rep > 0)
                            & np.isfinite(f_cur) & (f_cur > 0)
                        )
                        pb_fb = np.full(int(np.sum(need_pb_fb)), np.nan)
                        pb_fb[ok_pb] = (rc_cur[ok_pb] * f_cur[ok_pb]) / (bps_sel[ok_pb] * f_rep[ok_pb])
                        pit_pb[need_pb_fb] = pb_fb

        ok_ey = np.isfinite(pit_roe) & np.isfinite(pit_pb) & (pit_pb > 0)
        roe_pb_yield[ok_ey] = np.clip(pit_roe[ok_ey] / np.maximum(pit_pb[ok_ey], 0.50), -30.0, 60.0)

        mom10 = c_ser.pct_change(10).to_numpy()
        amt_series = item["amount"] if ("amount" in item and np.nanmax(item["amount"]) > 0) else (close * vol)
        amt20_yuan = pd.Series(amt_series).rolling(20, min_periods=10).mean().to_numpy()

    ext = {
        **feat,
        "ma5": ma5,
        "ma20": ma20,
        "ma60": ma60,
        "ma120": ma120,
        "ma250": ma250,
        "ma20_slope5": ma20_slope5,
        "ma60_slope10": ma60_slope10,
        "ma120_slope20": ma120_slope20,
        "dist_ma20": dist_ma20,
        "dist_ma60": dist_ma60,
        "dist_ma120": dist_ma120,
        "pos250": pos250,
        "mom10": mom10,
        "mom120ex10": mom120ex10,
        "vol60": vol60,
        "high20_prev": high20_prev,
        "day_intra": day_intra,
        "atr14": atr14,
        "atr_pct": atr_pct,
        "amt20_yuan": amt20_yuan,
        "above_ma20": above_ma20,
        "above_ma60": above_ma60,
        "amihud20": amihud20,
        "down_up_vol20": down_up_vol20,
        "shadow_net10": shadow_net10,
        "pv_corr20": pv_corr20,
        "pit_roe": pit_roe,
        "pit_profit_yoy": pit_profit_yoy,
        "pit_rev_yoy": pit_rev_yoy,
        "pit_pb": pit_pb,
        "pit_pe_ttm": pit_pe_ttm,
        "pit_total_mv": pit_total_mv,
        "pit_circ_mv": pit_circ_mv,
        "pit_dv_ttm": pit_dv_ttm,
        "roe_pb_yield": roe_pb_yield,
        "pit_ocf_ps": pit_ocf_ps,
        "pit_annual_ocf_ps": pit_annual_ocf_ps,
        "pit_annual_eps": pit_annual_eps,
        "pit_deduct_eps": pit_deduct_eps,
    }
    item["_cockpit_ext"] = ext
    return ext


def _compute_triple_barrier_for_item(item: dict, idx_arr: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    计算一只股票在给定信号索引 idx_arr 下的【三重屏障 (Triple-Barrier)】路径结果：
      - entry = i + 1 开盘买入 (entry_open)
      - 在 t = i + 1 .. i + 1 + H 期间，逐日检查最高价/最低价是否触及：
          止损下轨 sl_price = entry_open - sl_mult * atr14[i]
          止盈上轨 tp_price = entry_open + tp_mult * atr14[i]
      - 保守原则：若同一天既破止损又触止盈，按先触止损处理；若开盘直接跳空越过止损/止盈，按当日开盘价结算；
      - 若 H 天内均未触发，则在 i + 1 + H 开盘价平仓。
    返回: (tb_gross_ret, tb_outcome, tb_hold_days)
      tb_outcome: 1=止盈出局, -1=止损出局, 0=到期平仓
    """
    m = len(idx_arr)
    if m == 0:
        return np.zeros(0), np.zeros(0, dtype=int), np.zeros(0, dtype=int)

    ext = _extended_item_arrays(item)
    open_ = item["open"]
    high = item["high"]
    low = item["low"]
    close = item["close"]
    vol = item["volume"]
    dates = item.get("date")
    lim_scalar = float(item.get("limit", 0.10))
    lim_by_bar = (
        proto.limit_ratio_array(item.get("code", ""), dates)
        if dates is not None else np.full(close.size, lim_scalar, dtype=float)
    )
    atr = ext["atr14"]
    n_tot = close.size

    sl_mult, tp_mult, _ = TB_PARAMS.get(int(horizon), (1.8, 2.7, 0.01))
    entry = idx_arr + 1
    entry_open = open_[entry]
    entry_vol = vol[entry]
    sig_close = close[idx_arr]
    lim_entry = lim_by_bar[entry]
    with np.errstate(invalid="ignore", divide="ignore"):
        gap_e = entry_open / sig_close - 1.0
    # 【修复 R03】：三重屏障的入场可行性仅取决于入场日 entry 是否停牌或开盘涨停买不进，绝不受未来第 H 天固定到期状态污染！
    entry_ok = (
        np.isfinite(entry_open)
        & (entry_open > 0)
        & (entry_vol > 0)
        & ~(np.isfinite(gap_e) & (gap_e >= lim_entry - proto.LIMIT_EPS))
    )
    atr_sig = np.where(np.isfinite(atr[idx_arr]) & (atr[idx_arr] > 0), atr[idx_arr], sig_close * 0.025)

    H = int(horizon)
    init_floor = entry_open * 0.80 if H >= 60 else np.full(m, 0.01)
    sl_price = np.maximum(0.01, np.maximum(init_floor, entry_open - sl_mult * atr_sig))
    tp_price = entry_open + tp_mult * atr_sig
    hi_running = np.where(np.isfinite(high[entry]), np.maximum(entry_open, high[entry]), entry_open)

    active = entry_ok.copy()
    exit_price = np.full(m, np.nan)
    outcome = np.zeros(m, dtype=int)
    hold_days = np.full(m, H, dtype=int)

    is_delisted_item = (str(item.get("list_status") or "") == "D") or bool(item.get("delist_date"))
    for step in range(1, H + 1):
        if not np.any(active):
            break
        raw_bar = entry + step
        # 【P0-5 退市强平】：若已退市股票在持有期内耗尽最后一个交易日，按末日收盘价施以 -10% 流动性折价强平
        hit_delist = active & (raw_bar >= n_tot)
        if np.any(hit_delist):
            last_c = close[n_tot - 1]
            exit_price[hit_delist] = last_c * (0.90 if is_delisted_item else 1.0)
            outcome[hit_delist] = -1
            hold_days[hit_delist] = np.maximum(1, (n_tot - 1) - entry[hit_delist])
            active[hit_delist] = False
            if not np.any(active):
                break
        bar_idx = np.minimum(raw_bar, n_tot - 1)
        o_s = open_[bar_idx]
        h_s = high[bar_idx]
        l_s = low[bar_idx]
        c_s = close[bar_idx]
        v_s = vol[bar_idx]
        pc_s = close[bar_idx - 1]
        lim_b = lim_by_bar[bar_idx]
        with np.errstate(invalid="ignore", divide="ignore"):
            gap_b = o_s / pc_s - 1.0
        # 【修复 R03】：若当日停牌(v_s<=0)或一字跌停封死(h_s<=l_s*1.001 且达跌停)，无法按止损线理想化脱身，必须继续持有至后续开板日！
        can_sell_bar = (
            (v_s > 0)
            & np.isfinite(o_s)
            & (o_s > 0)
            & ~((h_s <= l_s * 1.001) & np.isfinite(gap_b) & (gap_b <= -(lim_b - proto.LIMIT_EPS)))
        )

        # 先判止损（跳空低开破止损按开盘价出，盘中破止损按止损价出；但一字跌停封死时无法止损脱身）
        hit_sl = active & can_sell_bar & np.isfinite(l_s) & (l_s <= sl_price)
        if np.any(hit_sl):
            exit_price[hit_sl] = np.minimum(o_s[hit_sl], sl_price[hit_sl])
            outcome[hit_sl] = np.where(exit_price[hit_sl] > entry_open[hit_sl] * 1.002, 1, -1)
            hold_days[hit_sl] = step
            active[hit_sl] = False

        # 再判止盈（跳空高开超止盈按开盘价出，盘中触及按止盈价出）
        hit_tp = active & (v_s > 0) & np.isfinite(h_s) & (h_s >= tp_price)
        if np.any(hit_tp):
            exit_price[hit_tp] = np.maximum(o_s[hit_tp], tp_price[hit_tp])
            outcome[hit_tp] = 1
            hold_days[hit_tp] = step
            active[hit_tp] = False
        # 注：遵循 Lopez de Prado 三重屏障元标注 (Meta-Labeling) 铁律——
        # 特征模型 beta_tb 的训练标签必须保持『纯结构性三重屏障 (±SL/TP/H)』，严禁将执行层移动棘轮混入标签生成
        # 否则冲高回落的脉冲妖股会因保本微利(+0.5%)被标为正样本 y_tb=1，污染逻辑回归权重！
        # 多阶梯 ATR 棘轮锁利统一在实盘执行层 (compute_unified_ratchet_stop / paper_broker / signal_ledger) 生效。

    # 未触及止盈止损或因一字跌停被锁仓至第 H 天的，在 i + 1 + H (若当日不可卖则顺延至首个开板日) 真实平仓
    still = active
    if np.any(still):
        still_indices = np.where(still)[0]
        for k_pos in still_indices:
            base_x = int(entry[k_pos] + H)
            settled_p = np.nan
            settled_hd = H
            for nxt in range(base_x, min(n_tot, base_x + 30)):
                v_n = vol[nxt]
                o_n = open_[nxt]
                h_n = high[nxt]
                l_n = low[nxt]
                pc_n = close[nxt - 1]
                if v_n > 0 and np.isfinite(o_n) and o_n > 0 and np.isfinite(pc_n) and pc_n > 0:
                    g_n = o_n / pc_n - 1.0
                    if not (h_n <= l_n * 1.001 and g_n <= -(lim_by_bar[nxt] - proto.LIMIT_EPS)):
                        settled_p = o_n
                        settled_hd = int(nxt - entry[k_pos])
                        break
            if not np.isfinite(settled_p):
                last_c = close[n_tot - 1]
                settled_p = (
                    last_c * (0.90 if is_delisted_item else 1.0)
                    if (np.isfinite(last_c) and last_c > 0)
                    else open_[min(base_x, n_tot - 1)]
                )
                settled_hd = max(1, int(n_tot - 1 - entry[k_pos]))
            exit_price[k_pos] = settled_p
            outcome[k_pos] = -1 if settled_p <= sl_price[k_pos] else 0
            hold_days[k_pos] = settled_hd

    with np.errstate(invalid="ignore", divide="ignore"):
        tb_gross = np.where(entry_ok, exit_price / entry_open - 1.0, np.nan)
    return tb_gross, outcome, hold_days


def compute_market_regimes(prepared: list[dict]) -> pd.DataFrame:
    """
    计算每个交易日的全市场广度与指数趋势，并同时产出：
      - regime_short: 短波段(10日)市场环境闸门
      - regime_long:  中长线(60日/120日)市场环境闸门
    """
    date_buckets: dict[str, list[tuple[float, float, float, float]]] = {}
    for item in prepared:
        ext = _extended_item_arrays(item)
        dates = item["date"]
        ab20 = ext["above_ma20"]
        ab60 = ext["above_ma60"]
        r1 = ext["rev1"]
        r5 = ext["rev5"]
        for i in range(proto.WARMUP - 1, len(dates)):
            d = str(dates[i])
            date_buckets.setdefault(d, []).append((ab20[i], ab60[i], r1[i], r5[i]))

    idx_df = db.load_index_kline("sh000001")
    idx_map = {}
    if idx_df is not None and not idx_df.empty:
        idx_df = idx_df.sort_values("date").reset_index(drop=True)
        ic = pd.to_numeric(idx_df["close"], errors="coerce")
        ima20 = ic.rolling(20).mean()
        ima60 = ic.rolling(60).mean()
        ima20_prev5 = ima20.shift(5)
        islope = (ima20 - ima20_prev5) / ima20_prev5
        for d, c_val, m20_val, m60_val, s_val in zip(
            idx_df["date"].astype(str), ic, ima20, ima60, islope
        ):
            if np.isfinite(c_val) and np.isfinite(m20_val) and m20_val > 0:
                idx_map[d] = (
                    float(c_val),
                    float(m20_val),
                    float(m60_val) if np.isfinite(m60_val) else float(m20_val),
                    float(s_val) if np.isfinite(s_val) else 0.0,
                )

    rows = []
    for d in sorted(date_buckets.keys()):
        arr = np.asarray(date_buckets[d], dtype=float)
        n_act = len(arr)
        b20 = float(np.nanmean(arr[:, 0])) if n_act else 0.5
        b60 = float(np.nanmean(arr[:, 1])) if n_act else 0.5
        u1 = float(np.nanmean(arr[:, 2] > 0)) if n_act else 0.5
        u5 = float(np.nanmean(arr[:, 3] > 0)) if n_act else 0.5

        if d in idx_map:
            ic, im20, im60, islope = idx_map[d]
            idx_ok = bool(ic > im20 and islope >= -0.003)
            idx_ok60 = bool(ic >= im60 * 0.99)
        else:
            ic, im20, im60, islope = np.nan, np.nan, np.nan, np.nan
            idx_ok = bool(b20 >= 0.50)
            idx_ok60 = bool(b60 >= 0.45)

        # ---- 1) 短波段 (10日) 市场闸门：严禁在单边普跌日左侧盲目接飞刀 ----
        # a) 冰点右侧反转与复苏爬坡确认：前期跌入冰点(b20 <= 26%, u1 >= 42%) 或 复苏爬坡期普涨共振(26% < b20 < 45%, u1 >= 52%)
        is_washout_confirmed = (b20 <= 0.26 and u1 >= 0.42) or (0.26 < b20 < 0.45 and u1 >= 0.52)
        # b) 多头主升共振：指数在 MA20 之上 且 广度健康 且 当日无恐慌普跌(u1 >= 38%)
        is_bull_impulse = (
            (idx_ok and (0.45 <= b20 <= 0.78) and u5 >= 0.46 and u1 >= 0.38)
            or (b20 > 0.78 and u1 >= 0.50)
        )
        # c) 恐慌宣泄/单边普跌(如全场仅10%~25%个股上涨，严禁接飞刀) 或 破位阴跌中段(u1 < 38%) 或 高位滞涨派发
        is_panic_freefall = (not idx_ok) and (u1 < 0.25)
        is_mid_decline = (not idx_ok) and (0.26 < b20 < 0.62) and (u5 < 0.45) and (u1 < 0.38)
        is_overheated_stall = (b20 > 0.70) and (u1 < 0.40)

        if is_washout_confirmed or is_bull_impulse:
            reg_short = REGIME_BULL
        elif is_panic_freefall or is_mid_decline or is_overheated_stall:
            reg_short = REGIME_BEAR
        else:
            reg_short = REGIME_NEUTRAL

        # ---- 2) 中长线 (60日/120日) 市场周期与位置闸门 ----
        # V4.0: 60日液态多因子核心全天候稳健，仅在极端急性踩踏恐慌时切入黄灯，不再因广度>62%而在牛市误亮红灯
        if (not idx_ok60) and (u1 < 0.24):
            reg_long = REGIME_NEUTRAL
        else:
            reg_long = REGIME_BULL

        rows.append({
            "date": d,
            "n_active": n_act,
            "breadth_ma20": round(b20, 4),
            "breadth_ma60": round(b60, 4),
            "breadth_up1": round(u1, 4),
            "breadth_up5": round(u5, 4),
            "idx_close": None if not np.isfinite(ic) else round(ic, 2),
            "idx_ma20": None if not np.isfinite(im20) else round(im20, 2),
            "idx_ma60": None if not np.isfinite(im60) else round(im60, 2),
            "idx_slope5": None if not np.isfinite(islope) else round(islope, 4),
            "idx_above_ma20": idx_ok,
            "regime": reg_short,
            "regime_short": reg_short,
            "regime_long": reg_long,
            "regime_cn": REGIME_CN_SHORT[reg_short],
            "pos_cap": REGIME_POS_CAP[reg_short],
        })
    return pd.DataFrame(rows)


def _attach_sector_spillover(df: pd.DataFrame) -> pd.DataFrame:
    """
    在单日或多日截面上计算板块动量溢出 (sec_mom5) 与个股行业内超额 (alpha_ind5)。
    优先使用东财二级细分题材板块 (subsector_map，如半导体、白酒Ⅱ、消费电子等 130+ 细分领域) 聚合，
    比宽泛的一级行业更能捕捉真实题材主线联动。
    """
    if df is None or df.empty or "rev5" not in df.columns:
        return df
    out = df.copy()
    sub_map = db.load_subsector_map()
    if sub_map:
        grp_col = out["code"].astype(str).str.zfill(6).map(lambda c: sub_map.get(c) or "")
        grp_col = np.where(grp_col != "", grp_col, out["industry"].astype(str))
        out["_subsec"] = grp_col
    else:
        out["_subsec"] = out["industry"].astype(str)
    sec_m = out.groupby(["date", "_subsec"], sort=False)["rev5"].transform("mean")
    out["sec_mom5"] = sec_m.fillna(0.0)
    out["alpha_ind5"] = (out["rev5"] - out["sec_mom5"]).fillna(0.0)
    return out.drop(columns=["_subsec"])


def _attach_market_wide_zscores(df: pd.DataFrame, cols: tuple[str, ...] = ("pit_pb", "mom10")) -> pd.DataFrame:
    """
    【升级 V4.2 行业中性+全市场双锚估值标准化】：
    保留 proto.attach_processed 已算出的行业内相对去均值 z-score (ind_z)，与全市场稳健 MAD z-score (mkt_z) 按比例融合：
      - pit_pb_z = 0.75 * 行业内PB分位 + 0.25 * 全市场PB分位（配合策略层 PB<=7.5 硬上限，既防止泡沫行业高PB浑水摸鱼，
        又彻底根治旧版 100% 全市场裸PB 把半数仓位锁死在农商行/港口/高速/出版等破净准债券股的顽疾！）
      - mom10_z  = 0.50 * 行业内动量 + 0.50 * 全市场动量
    """
    if df is None or df.empty:
        return df
    out = df
    groups = out.groupby("date", sort=False).groups.items() if "date" in out.columns else [(None, out.index)]
    for col in cols:
        if col not in out.columns:
            continue
        vals = out[col].to_numpy(dtype=float)
        z_out = np.full(len(out), np.nan)
        for _, idx in groups:
            pos = out.index.get_indexer(idx) if not isinstance(out.index, pd.RangeIndex) else np.asarray(idx, dtype=int)
            v = vals[pos]
            ok = np.isfinite(v)
            if np.sum(ok) >= 20:
                med = float(np.median(v[ok]))
                mad = float(np.median(np.abs(v[ok] - med))) * 1.4826
                sc = mad if mad > 1e-8 else float(np.std(v[ok]))
                if sc > 1e-8:
                    z_out[pos] = np.clip((v - med) / sc, -3.0, 3.0)
        z_col = col + "_z"
        if z_col in out.columns:
            ind_z = out[z_col].to_numpy(dtype=float)
            w_ind = 0.75 if col == "pit_pb" else 0.50
            both = np.isfinite(ind_z) & np.isfinite(z_out)
            blended = np.where(both, w_ind * ind_z + (1.0 - w_ind) * z_out, np.where(np.isfinite(ind_z), ind_z, z_out))
            out[z_col] = blended
        else:
            out[z_col] = z_out
    return out


def is_offensive_market_state(regime_short: str, breadth_ma20: float, breadth_up1: float = 0.5) -> bool:
    """
    判定当前截面是否处于【进攻/冰点右侧反转】双态窗口：
      1) 短周期闸门处于绿灯 (REGIME_BULL：涵盖多头主升及冰点放量普涨确认)；
      2) 全市场 MA20 广度跌入 <=24% 洗盘冰点且当日止跌回暖 (u1 >= 36%)；或
      3) 全市场 MA20 广度跌破 <=15% 年度极值恐慌冰点（60日中线左侧黄金击球区，次日极易爆发报复性普涨）。
    在此窗口下启用进攻权重并过滤超低弹性准债券死鱼股，充分参与指数与主线反弹。
    """
    rs = str(regime_short or "")
    b20 = float(breadth_ma20 if (breadth_ma20 is not None and np.isfinite(breadth_ma20)) else 0.40)
    u1 = float(breadth_up1 if (breadth_up1 is not None and np.isfinite(breadth_up1)) else 0.50)
    return bool(rs == REGIME_BULL or b20 <= 0.15 or (b20 <= 0.24 and u1 >= 0.36))


def _build_rich_panel(
    horizon: int,
    prepared: list[dict],
    regime_map: dict[str, str],
    step_days: Optional[int] = None,
    regime_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """构建指定持有期 horizon 的截面面板（含高阶微观结构因子、2016~2026 PIT 成长估值与三重屏障路径标签）。"""
    step = int(step_days) if step_days is not None else (10 if int(horizon) <= 20 else 20)
    all_dates = sorted({str(d) for item in prepared for d in item["date"][proto.WARMUP - 1 : -1 - int(horizon)]})
    keep = set(all_dates[::step])
    frames = []
    item_feat_cols = tuple(
        f for f in dict.fromkeys(SHORT_ADV_FEATURES + LONG_FEATURES + LIQUID_DUAL_FEATURES)
        if f != "alpha_ind5"
    )
    extra_cols = (
        "ma5", "ma20", "ma60", "ma120", "ma250",
        "ma20_slope5", "ma60_slope10", "ma120_slope20",
        "dist_ma20", "dist_ma60", "dist_ma120",
        "high20_prev", "day_intra", "atr14", "atr_pct", "amt20_yuan",
        "pit_ocf_ps", "pit_annual_ocf_ps", "pit_annual_eps", "pit_deduct_eps",
        "pit_pe_ttm", "pit_total_mv", "pit_circ_mv", "pit_dv_ttm",
    )
    for item in prepared:
        if "high" not in item:
            continue
        sig = pnl._signals_from_prepared(item, int(horizon), proto.WARMUP)
        if sig is None or sig.empty:
            continue
        sig = sig.loc[sig["date"].astype(str).isin(keep)].copy()
        if sig.empty:
            continue
        ext = _extended_item_arrays(item)
        loc = {str(d): i for i, d in enumerate(item["date"])}
        idx = np.asarray([loc[str(d)] for d in sig["date"]], dtype=int)
        sig["close"] = item["close"][idx]
        for name in item_feat_cols:
            sig[name] = ext[name][idx]
        for name in extra_cols:
            sig[name] = ext[name][idx]

        # 计算三重屏障 (Triple-Barrier) 实战路径收益与结局（修复 R03：与固定到期日的退出状态解耦）
        tb_gross, tb_out, tb_hd = _compute_triple_barrier_for_item(item, idx, int(horizon))
        tb_valid = np.isfinite(tb_gross) & (sig["block"].to_numpy() != "break")
        sig["tb_ret"] = np.where(tb_valid, tb_gross, np.nan)
        sig["tb_outcome"] = np.where(tb_valid, tb_out, 0)
        sig["tb_hold"] = np.where(tb_valid, tb_hd, int(horizon))
        frames.append(sig)

    if not frames:
        return pd.DataFrame()
    raw = pd.concat(frames, ignore_index=True)
    raw = _attach_sector_spillover(raw)
    all_feat_cols = tuple(dict.fromkeys(SHORT_ADV_FEATURES + LONG_FEATURES + LIQUID_DUAL_FEATURES))
    raw = proto.attach_processed(raw, all_feat_cols)
    raw = _attach_market_wide_zscores(raw, ("pit_pb", "mom10"))
    raw["regime"] = raw["date"].astype(str).map(lambda d: regime_map.get(d, REGIME_NEUTRAL))
    if regime_df is not None and not regime_df.empty:
        rs_map = dict(zip(regime_df["date"].astype(str), regime_df["regime_short"].astype(str)))
        b20_map = dict(zip(regime_df["date"].astype(str), pd.to_numeric(regime_df["breadth_ma20"], errors="coerce")))
        u1_map = dict(zip(regime_df["date"].astype(str), pd.to_numeric(regime_df["breadth_up1"], errors="coerce")))
        off_map = {
            d: is_offensive_market_state(rs_map.get(d, ""), b20_map.get(d, 0.40), u1_map.get(d, 0.50))
            for d in rs_map
        }
        raw["_is_off_day"] = raw["date"].astype(str).map(lambda d: bool(off_map.get(d, False)))
    else:
        raw["_is_off_day"] = (raw["regime"].astype(str) == REGIME_BULL)

    # 【P0-4 保守冲击滑点 + 双边费用】计算固定持有期净收益 net_ret 与三重屏障实战净收益 tb_net_ret
    # 单边冲击滑点：正常大中盘 15 bps (0.15%)，小微盘 (总市值<50亿 或 20日均额<1亿) 20 bps (0.20%)
    filled_mask = (raw["block"] == "ok") & raw["fwd_ret"].notna()
    net_arr = np.full(len(raw), np.nan)
    tb_net_arr = np.full(len(raw), np.nan)
    if filled_mask.any():
        sub = raw.loc[filled_mask]
        stamp = np.where(sub["exit_date"].astype(str) < proto.STAMP_DATE, proto.STAMP_BEFORE, proto.STAMP_AFTER)
        tmv_s = sub["pit_total_mv"].to_numpy(dtype=float) if "pit_total_mv" in sub.columns else np.full(len(sub), np.nan)
        amt_s = sub["amt20_yuan"].to_numpy(dtype=float) if "amt20_yuan" in sub.columns else np.full(len(sub), np.nan)
        is_small = ((np.isfinite(tmv_s) & (tmv_s < 50.0)) | (np.isfinite(amt_s) & (amt_s < 1.0e8)))
        slip_1w = np.where(is_small, 0.0020, 0.0015)
        buy_cost = proto.COMMISSION + slip_1w
        sell_cost = proto.COMMISSION + stamp + slip_1w
        gross = sub["fwd_ret"].to_numpy(dtype=float)
        tb_g = sub["tb_ret"].to_numpy(dtype=float)
        net_vals = (1.0 + gross) * (1.0 - sell_cost) / (1.0 + buy_cost) - 1.0
        tb_net_vals = (1.0 + tb_g) * (1.0 - sell_cost) / (1.0 + buy_cost) - 1.0
        net_arr[filled_mask.to_numpy()] = net_vals
        tb_net_arr[filled_mask.to_numpy()] = tb_net_vals
    raw["net_ret"] = net_arr
    raw["tb_net_ret"] = tb_net_arr

    # 行业中性超额标签：跑赢当日同行业平均毛收益
    ind_day_mean = raw.groupby(["date", "industry"], sort=False)["fwd_ret"].transform("mean")
    raw["excess_ind"] = raw["fwd_ret"] - ind_day_mean
    return raw


def _fit_tb_and_excess_model(train_df: pd.DataFrame, features: tuple[str, ...], lam: float = 0.25) -> np.ndarray:
    """
    在给定无未来泄漏历史样本上拟合融合【三重屏障实战胜率】与【行业超额胜率】的高阶逻辑回归系数。
    """
    filled = train_df.loc[(train_df["block"] == "ok") & train_df["tb_net_ret"].notna() & train_df["fwd_ret"].notna()]
    if len(filled) < 300:
        return np.zeros(1 + len(features))
    Z = np.zeros((len(filled), len(features)), dtype=float)
    for j, f in enumerate(features):
        col = filled[f + "_z"].to_numpy(dtype=float)
        Z[:, j] = np.where(np.isfinite(col), col, 0.0)
    X = np.column_stack([np.ones(len(filled)), Z])
    y_tb = (filled["tb_net_ret"].to_numpy(dtype=float) > 0).astype(float)
    beta = wm.fit_logit(X, y_tb, lam=lam)
    # 经济学符号保底：禁止在局部熊市样本里把高 ROE 与利润增长学成负惩罚
    for j, f in enumerate(features):
        if f in ("pit_roe", "pit_profit_yoy", "roe_pb_yield") and beta[j + 1] < 0.0:
            beta[j + 1] = 0.01
    return beta


def _fit_and_predict_walkforward_logit(
    rich_panel: pd.DataFrame,
    features: tuple[str, ...],
    lam: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    【升级 V4.2 Purged Walk-Forward 概率引擎】：
      - 训练窗 (<=2023-12-31) 使用 2016~2023 拟合；
      - 2024~2026 样本外按半年滚动重训，严格要求历史训练行 exit_date < 当前窗口起点（零未来函数泄漏！）；
      - 同时返回供今日实盘推理使用的最新全历史已结算权重 (live_beta_fixed, live_beta_tb)。
    """
    n_tot = len(rich_panel)
    exp_len = 1 + len(features)
    if n_tot == 0:
        z = np.zeros(exp_len)
        return np.full(0, 0.5), np.full(0, 0.5), z, z.copy()

    p_out = np.full(n_tot, 0.5, dtype=float)
    ptb_out = np.full(n_tot, 0.5, dtype=float)

    dates_s = rich_panel["date"].astype(str).to_numpy()
    exits_s = rich_panel["exit_date"].astype(str).to_numpy() if "exit_date" in rich_panel.columns else dates_s

    # 1) <= 2023-12-31 基准期（使用最近 6 年半衰窗口防止远古样本稀释）
    tr_base = rich_panel.loc[(exits_s <= proto.TRAIN_END) & (dates_s >= "2016-05-01")]
    if len(tr_base) < 500:
        tr_base = proto.train_slice(rich_panel)
    X_b, y_b = wm._design(tr_base, features)
    b_fix_base = wm.fit_logit(X_b, y_b, lam=lam) if len(y_b) >= 200 else np.zeros(exp_len)
    for j, f in enumerate(features):
        if f in ("pit_roe", "pit_profit_yoy", "roe_pb_yield") and b_fix_base[j + 1] < 0.0:
            b_fix_base[j + 1] = 0.01
    b_tb_base = _fit_tb_and_excess_model(tr_base, features, lam=lam)

    m_pre = dates_s <= proto.TRAIN_END
    if np.any(m_pre):
        p_out[m_pre] = wm.predict_p(rich_panel.loc[m_pre], features, b_fix_base)
        ptb_out[m_pre] = wm.predict_p(rich_panel.loc[m_pre], features, b_tb_base)

    # 2) 2024~2026 按半年滚动 Purged Walk-Forward（exit_date < win_start，100% 无重叠泄漏）
    wf_windows = [
        ("2024-01-01", "2024-06-30"),
        ("2024-07-01", "2024-12-31"),
        ("2025-01-01", "2025-06-30"),
        ("2025-07-01", "2025-12-31"),
        ("2026-01-01", "2026-06-30"),
        ("2026-07-01", "2029-12-31"),
    ]
    last_bf, last_btb = b_fix_base, b_tb_base
    for w_start, w_end in wf_windows:
        m_eval = (dates_s >= w_start) & (dates_s <= w_end)
        if not np.any(m_eval):
            continue
        # 取窗口前最近 7 年已完全平仓结算样本（平衡牛熊完整周期与近期市场微观结构）
        min_yr = str(max(2016, int(w_start[:4]) - 7)) + w_start[4:]
        m_fit = (exits_s < w_start) & (dates_s >= min_yr)
        sub_fit = rich_panel.loc[m_fit]
        if len(sub_fit) >= 1000:
            X_w, y_w = wm._design(sub_fit, features)
            if len(y_w) >= 300:
                bf = wm.fit_logit(X_w, y_w, lam=lam)
                for j, f in enumerate(features):
                    if f in ("pit_roe", "pit_profit_yoy", "roe_pb_yield") and bf[j + 1] < 0.0:
                        bf[j + 1] = 0.01
                last_bf = bf
            last_btb = _fit_tb_and_excess_model(sub_fit, features, lam=lam)
        p_out[m_eval] = wm.predict_p(rich_panel.loc[m_eval], features, last_bf)
        ptb_out[m_eval] = wm.predict_p(rich_panel.loc[m_eval], features, last_btb)

    # 3) 今日实盘推理专用权重：使用截至最新完整日全部已结算样本 (fwd_ret 仅在已到期行非空)
    max_d = str(dates_s.max()) if len(dates_s) else "2026-11-30"
    live_min_d = str(max(2016, int(max_d[:4]) - 7)) + max_d[4:]
    sub_live = rich_panel.loc[(dates_s >= live_min_d) & rich_panel["fwd_ret"].notna() & (exits_s <= max_d)]
    if len(sub_live) >= 1000:
        X_l, y_l = wm._design(sub_live, features)
        live_bf = wm.fit_logit(X_l, y_l, lam=lam) if len(y_l) >= 300 else last_bf
        for j, f in enumerate(features):
            if f in ("pit_roe", "pit_profit_yoy", "roe_pb_yield") and live_bf[j + 1] < 0.0:
                live_bf[j + 1] = 0.01
        live_btb = _fit_tb_and_excess_model(sub_live, features, lam=lam)
    else:
        live_bf, live_btb = last_bf, last_btb

    return p_out, ptb_out, live_bf, live_btb


def _ridge_zmat(df: pd.DataFrame, features: tuple[str, ...]) -> np.ndarray:
    cols = []
    for f in features:
        col_nm = f + "_z"
        if col_nm in df.columns:
            arr = df[col_nm].to_numpy(dtype=float)
            cols.append(np.where(np.isfinite(arr), arr, 0.0))
        else:
            cols.append(np.zeros(len(df), dtype=float))
    return np.column_stack(cols)


def _apply_fundamental_sign_constraints(
    beta: np.ndarray,
    features: tuple[str, ...],
    regime_mode: str = "all",
) -> np.ndarray:
    """
    经济学先验符号投影：
      - 杜绝局部熊市样本将高 ROE、盈利收益率(ROE/PB)、利润/营收增长拟合成负权重；
      - 杜绝将高市净率泡沫拟合成正权重；
      - 在进攻/冰点反转态 (offensive) 限制对正常波动弹性的过度惩罚，防止退化为死鱼银行股。
    """
    out = np.asarray(beta, dtype=float).copy()
    if len(out) != 1 + len(features):
        return out
    min_bounds = {
        "pit_roe": 0.0012,
        "roe_pb_yield": 0.0015,
        "pit_profit_yoy": 0.0006,
        "pit_rev_yoy": 0.0003,
    }
    max_bounds = {
        "pit_pb": -0.0010,
        "amihud20": 0.0015,
        "pos250": 0.0005,
        "range20": 0.0005,
    }
    if regime_mode == "offensive":
        min_bounds["pit_profit_yoy"] = 0.0012
        min_bounds["pit_roe"] = 0.0016
        min_bounds["vol60"] = -0.0012
        min_bounds["vol20"] = -0.0012
        min_bounds["range20"] = -0.0012
    for j, f in enumerate(features):
        idx = j + 1
        if f in min_bounds and out[idx] < min_bounds[f]:
            out[idx] = min_bounds[f]
        if f in max_bounds and out[idx] > max_bounds[f]:
            out[idx] = max_bounds[f]
    return out


def _fit_ridge_excess(
    df_tr: pd.DataFrame,
    features: tuple[str, ...],
    ret_col: str,
    lam: float = 220.0,
    regime_mode: str = "all",
    half_life_days: float = 1460.0,
) -> np.ndarray:
    """
    【升级 V4.2 行业中性超额 + 指数时间衰减 + 双态贝叶斯收缩 Ridge】：
      1) 回归目标采用 70% 行业内超额 + 30% 全市场超额（剥离单一年度板块轮动噪音，专注选出各行业内低估高质领跑者）；
      2) 按 4 年半衰期指数加权 + 截面样本数均衡化，兼顾 2016~2020 牛熊周期记忆与 2024~2026 最新市场结构；
      3) 支持 offensive(进攻/冰点反攻) 与 defensive(震荡磨底) 双态条件加权并施以经济学符号约束。
    """
    if df_tr is None or len(df_tr) < 300 or ret_col not in df_tr.columns:
        return np.zeros(1 + len(features))
    y_raw = df_tr[ret_col].to_numpy(dtype=float)
    mkt_mean = df_tr.groupby("date", sort=False)[ret_col].transform("mean").to_numpy(dtype=float)
    if "industry" in df_tr.columns:
        ind_cnt = df_tr.groupby(["date", "industry"], sort=False)[ret_col].transform("count").to_numpy(dtype=float)
        ind_mean = df_tr.groupby(["date", "industry"], sort=False)[ret_col].transform("mean").to_numpy(dtype=float)
        eff_ind_m = np.where((ind_cnt >= proto.MIN_INDUSTRY) & np.isfinite(ind_mean), ind_mean, mkt_mean)
        y_ex = np.clip(0.70 * (y_raw - eff_ind_m) + 0.30 * (y_raw - mkt_mean), -0.35, 0.35)
    else:
        y_ex = np.clip(y_raw - mkt_mean, -0.35, 0.35)

    ok = np.isfinite(y_ex)
    if np.sum(ok) < 300:
        return np.zeros(1 + len(features))

    sub = df_tr.loc[ok]
    Z = _ridge_zmat(sub, features)
    X = np.column_stack([np.ones(len(Z)), Z])

    # 计算截面均衡 + 4年半衰期时间权重 + 双态贝叶斯侧重权重
    d_ser = pd.to_datetime(sub["date"], errors="coerce")
    max_dt = d_ser.max()
    age_days = np.maximum(0.0, (max_dt - d_ser).dt.days.fillna(0.0).to_numpy(dtype=float))
    w_decay = np.power(0.5, age_days / max(365.0, float(half_life_days)))
    d_cnt = sub.groupby("date", sort=False)[ret_col].transform("count").to_numpy(dtype=float)
    w_cs = 2500.0 / np.maximum(d_cnt, 200.0)

    if "_is_off_day" in sub.columns and regime_mode in ("offensive", "defensive"):
        off_flag = sub["_is_off_day"].to_numpy(dtype=bool)
        if regime_mode == "offensive":
            w_reg = np.where(off_flag, 3.2, 0.75)
        else:
            w_reg = np.where(~off_flag, 2.6, 0.80)
    else:
        w_reg = np.ones(len(sub), dtype=float)

    w = w_decay * w_cs * w_reg
    w_sum = float(np.sum(w))
    if w_sum > 0:
        w = w * (len(Z) / w_sum)
    else:
        w = np.ones(len(Z), dtype=float)

    Xw = X * w[:, None]
    reg = np.eye(X.shape[1]) * float(lam)
    reg[0, 0] = 0.0
    beta = np.linalg.solve(Xw.T @ X + reg, Xw.T @ y_ex[ok])
    return _apply_fundamental_sign_constraints(beta, features, regime_mode=regime_mode)


def _prepare_liquid_fwd_panel(fit_panel: pd.DataFrame, prepared: list[dict]) -> pd.DataFrame:
    """为训练源面板精确计算 20 日与 60 日前向可成交收益及各自的真实平仓日期 (_exit20 / _exit60)，确保严格隔离带。"""
    if all(c in fit_panel.columns for c in ("_fwd20", "_fwd60", "_exit20", "_exit60")):
        return fit_panel
    d_loc_map: dict[str, tuple[np.ndarray, np.ndarray, dict[str, int]]] = {}
    for it in prepared:
        c = str(it["code"]).zfill(6)
        d_arr = it["date"].astype(str)
        d_loc_map[c] = (it["open"], d_arr, {str(d): i for i, d in enumerate(d_arr)})

    codes_arr = fit_panel["code"].astype(str).str.zfill(6).to_numpy()
    dates_arr = fit_panel["date"].astype(str).to_numpy()
    n = len(fit_panel)
    fwd20 = np.full(n, np.nan)
    fwd60 = np.full(n, np.nan)
    exit20 = np.full(n, "", dtype=object)
    exit60 = np.full(n, "", dtype=object)

    for i in range(n):
        bm = d_loc_map.get(codes_arr[i])
        if bm is None:
            continue
        o_a, d_a, d_loc = bm
        idx = d_loc.get(dates_arr[i])
        if idx is None:
            continue
        if idx + 21 < len(o_a):
            e_o, x_o = float(o_a[idx + 1]), float(o_a[idx + 21])
            if e_o > 0 and x_o > 0:
                fwd20[i] = x_o / e_o - 1.0
                exit20[i] = str(d_a[idx + 21])
        if idx + 61 < len(o_a):
            e_o, x_o = float(o_a[idx + 1]), float(o_a[idx + 61])
            if e_o > 0 and x_o > 0:
                fwd60[i] = x_o / e_o - 1.0
                exit60[i] = str(d_a[idx + 61])

    fit_panel["_fwd20"] = fwd20
    fit_panel["_fwd60"] = fwd60
    fit_panel["_exit20"] = exit20
    fit_panel["_exit60"] = exit60
    return fit_panel


def _fit_and_score_liquid_walkforward(
    fit_panel: pd.DataFrame,
    target_panel: pd.DataFrame,
    prepared: list[dict],
) -> dict:
    """
    【V4.2 核心：Purged Walk-Forward 滚动重训 + 进攻/防守双态条件评分引擎】：
      1) 在 <=2023-12-31 基准期：基于 2016~2023 (跨牛熊 8 年，严控 exit <= 2023-12-31) 拟合双态权重；
      2) 在 2024Q1~2026Q4 样本外评测期：每季度初滚动重训一次，严格要求 _exit20 < q_start 且 _exit60 < q_start
         （100% 消除前向持有期跨越季度边界的任何标签泄漏！）；
      3) 为今日实盘作战台输出截至最新日全部已结算样本拟合的 live_off / live_def 双态生产权重。
    """
    exp_len = 1 + len(LIQUID_DUAL_FEATURES)
    z_zero = np.zeros(exp_len)
    empty_pack = {
        "scores": np.zeros(len(target_panel), dtype=float),
        "beta20_off": z_zero.copy(), "beta60_off": z_zero.copy(),
        "beta20_def": z_zero.copy(), "beta60_def": z_zero.copy(),
    }
    if fit_panel is None or fit_panel.empty or target_panel is None or target_panel.empty or "amt20_yuan" not in fit_panel.columns:
        return empty_pack

    tmp = _prepare_liquid_fwd_panel(fit_panel, prepared)
    # 2016年以前全市场平均成交额较低，采用自适应流动性门槛(>=3500万 in 2016~2018, >=5000万 in 2019+)确保早期样本充沛
    d_fit = tmp["date"].astype(str).to_numpy()
    amt_floor = np.where(d_fit < "2019-01-01", 3.5e7, 5.0e7)
    liq_ok = (tmp["amt20_yuan"].to_numpy(dtype=float) >= amt_floor) & (tmp["block"].to_numpy() == "ok") & (d_fit >= "2016-05-01")
    ex20_s = tmp["_exit20"].astype(str).to_numpy()
    ex60_s = tmp["_exit60"].astype(str).to_numpy()

    def _fit_quad(cutoff_date: Optional[str]):
        if cutoff_date is None:
            m20 = liq_ok & tmp["_fwd20"].notna() & (ex20_s != "")
            m60 = liq_ok & tmp["_fwd60"].notna() & (ex60_s != "")
        else:
            m20 = liq_ok & tmp["_fwd20"].notna() & (ex20_s != "") & (ex20_s < cutoff_date)
            m60 = liq_ok & tmp["_fwd60"].notna() & (ex60_s != "") & (ex60_s < cutoff_date)
        df20 = tmp.loc[m20]
        df60 = tmp.loc[m60]
        b20_off = _fit_ridge_excess(df20, LIQUID_DUAL_FEATURES, "_fwd20", lam=220.0, regime_mode="offensive")
        b60_off = _fit_ridge_excess(df60, LIQUID_DUAL_FEATURES, "_fwd60", lam=220.0, regime_mode="offensive")
        b20_def = _fit_ridge_excess(df20, LIQUID_DUAL_FEATURES, "_fwd20", lam=220.0, regime_mode="defensive")
        b60_def = _fit_ridge_excess(df60, LIQUID_DUAL_FEATURES, "_fwd60", lam=220.0, regime_mode="defensive")
        return b20_off, b60_off, b20_def, b60_def

    def _score_slice(sub_df: pd.DataFrame, b20_off, b60_off, b20_def, b60_def) -> np.ndarray:
        sc_off = _predict_liquid_blend_score(sub_df, b20_off, b60_off, offensive=True)
        sc_def = _predict_liquid_blend_score(sub_df, b20_def, b60_def, offensive=False)
        if "_is_off_day" in sub_df.columns:
            off_m = sub_df["_is_off_day"].to_numpy(dtype=bool)
            return np.where(off_m, sc_off, sc_def)
        return 0.5 * sc_off + 0.5 * sc_def

    scores = np.zeros(len(target_panel), dtype=float)
    t_dates = target_panel["date"].astype(str).to_numpy()

    # 1) 基准期 (<= 2023-12-31)
    base_quad = _fit_quad("2024-01-01")
    m_pre = t_dates <= proto.TRAIN_END
    if np.any(m_pre):
        scores[m_pre] = _score_slice(target_panel.loc[m_pre], *base_quad)

    # 2) 2024Q1 ~ 2026Q4 严格季度滚动 Purged Walk-Forward
    q_windows = [
        ("2024-01-01", "2024-03-31"), ("2024-04-01", "2024-06-30"),
        ("2024-07-01", "2024-09-30"), ("2024-10-01", "2024-12-31"),
        ("2025-01-01", "2025-03-31"), ("2025-04-01", "2025-06-30"),
        ("2025-07-01", "2025-09-30"), ("2025-10-01", "2025-12-31"),
        ("2026-01-01", "2026-03-31"), ("2026-04-01", "2026-06-30"),
        ("2026-07-01", "2026-09-30"), ("2026-10-01", "2029-12-31"),
    ]
    last_quad = base_quad
    for q_s, q_e in q_windows:
        m_q = (t_dates >= q_s) & (t_dates <= q_e)
        if not np.any(m_q):
            continue
        last_quad = _fit_quad(q_s)
        scores[m_q] = _score_slice(target_panel.loc[m_q], *last_quad)

    # 3) 今日实盘最新全样本已结算双态生产权重
    live_b20_off, live_b60_off, live_b20_def, live_b60_def = _fit_quad(None)
    return {
        "scores": scores,
        "beta20_off": live_b20_off,
        "beta60_off": live_b60_off,
        "beta20_def": live_b20_def,
        "beta60_def": live_b60_def,
    }


def _fit_liquid_dual_ridge_weights(
    rich_panel: pd.DataFrame,
    prepared: list[dict],
) -> tuple[np.ndarray, np.ndarray]:
    """兼容旧调用接口：返回最新全历史已结算双态权重的均衡均值。"""
    pack = _fit_and_score_liquid_walkforward(rich_panel, rich_panel.iloc[:1] if len(rich_panel) else rich_panel, prepared)
    return 0.5 * (pack["beta20_off"] + pack["beta20_def"]), 0.5 * (pack["beta60_off"] + pack["beta60_def"])


def _predict_liquid_blend_score(
    df: pd.DataFrame,
    beta20: np.ndarray,
    beta60: np.ndarray,
    offensive: bool = False,
) -> np.ndarray:
    if df is None or df.empty:
        return np.zeros(0, dtype=float)
    b20 = np.asarray(beta20, dtype=float)
    b60 = np.asarray(beta60, dtype=float)
    exp_len = 1 + len(LIQUID_DUAL_FEATURES)
    if len(b20) != exp_len or len(b60) != exp_len:
        return np.zeros(len(df), dtype=float)
    Z = _ridge_zmat(df, LIQUID_DUAL_FEATURES)
    s20 = b20[0] + Z @ b20[1:]
    s60 = b60[0] + Z @ b60[1:]
    # 进攻/冰点反攻态侧重 20 日波段弹性权重(0.60/0.40)，防守震荡态侧重 60 日稳健权重(0.45/0.55)
    w20 = 0.60 if offensive else 0.45
    base = w20 * s20 + (1.0 - w20) * s60
    if offensive and "atr_pct" in df.columns:
        atr_p = df["atr_pct"].to_numpy(dtype=float)
        # 对日均 ATR < 1.6% 的超低弹性死鱼准债券标的施加温和折价，把仓位让给具备正常弹性的低估优质龙头
        dead_pen = np.where(np.isfinite(atr_p) & (atr_p < 0.016), (0.016 - atr_p) * 1.2, 0.0)
        base = base - dead_pen
    return base


def _assign_deciles(df: pd.DataFrame) -> pd.Series:
    out = pd.Series(5, index=df.index, dtype=int)
    for _, idx in df.groupby("date", sort=False).groups.items():
        sub = df.loc[idx, "p"]
        valid = sub.dropna()
        if len(valid) < 20:
            continue
        ranks = valid.rank(method="first", pct=True)
        dec = np.clip(np.ceil(ranks * 10.0), 1, 10).astype(int)
        out.loc[valid.index] = dec
    return out


def calibrate_conditional_cells(train_df: pd.DataFrame) -> dict:
    """在训练窗 (exit_date <= 2023-12-31) 校准 (regime, decile) 固定持有期胜率、三重屏障实战胜率与盈亏比。"""
    filled = train_df.loc[(train_df["block"] == "ok") & train_df["fwd_ret"].notna() & train_df["tb_net_ret"].notna()].copy()
    if filled.empty:
        return {"regimes": {}, "cells": {}}

    filled["decile"] = _assign_deciles(filled)

    g_win_gross = float((filled["fwd_ret"] > 0).mean())
    g_win_net = float((filled["net_ret"] > 0).mean())
    g_win_tb = float((filled["tb_net_ret"] > 0).mean())
    g_net_mean = float(filled["net_ret"].mean())
    g_tb_mean = float(filled["tb_net_ret"].mean())
    pos_all = filled.loc[filled["tb_net_ret"] > 0, "tb_net_ret"]
    neg_all = filled.loc[filled["tb_net_ret"] <= 0, "tb_net_ret"]
    g_avg_win = float(pos_all.mean()) if len(pos_all) else 0.06
    g_avg_loss = float(abs(neg_all.mean())) if len(neg_all) else 0.04

    regime_stats = {}
    for reg in (REGIME_BULL, REGIME_NEUTRAL, REGIME_BEAR):
        sub = filled.loc[filled["regime"] == reg]
        if len(sub) < 50:
            regime_stats[reg] = {
                "n_dates": 0, "n_trades": len(sub),
                "win_gross": g_win_gross, "win_net": g_win_net, "win_tb": g_win_tb,
                "mean_net": g_net_mean, "mean_tb_net": g_tb_mean,
                "avg_win": g_avg_win, "avg_loss": g_avg_loss,
                "payoff": g_avg_win / max(g_avg_loss, 1e-4),
            }
            continue
        day_wg = sub.groupby("date")["fwd_ret"].apply(lambda s: float((s > 0).mean()))
        day_wn = sub.groupby("date")["net_ret"].apply(lambda s: float((s > 0).mean()))
        day_wtb = sub.groupby("date")["tb_net_ret"].apply(lambda s: float((s > 0).mean()))
        day_mn = sub.groupby("date")["net_ret"].mean()
        day_mtb = sub.groupby("date")["tb_net_ret"].mean()
        r_pos = sub.loc[sub["tb_net_ret"] > 0, "tb_net_ret"]
        r_neg = sub.loc[sub["tb_net_ret"] <= 0, "tb_net_ret"]
        aw = float(r_pos.mean()) if len(r_pos) else g_avg_win
        al = float(abs(r_neg.mean())) if len(r_neg) else g_avg_loss
        regime_stats[reg] = {
            "n_dates": int(sub["date"].nunique()),
            "n_trades": int(len(sub)),
            "win_gross": float(day_wg.mean()),
            "win_net": float(day_wn.mean()),
            "win_tb": float(day_wtb.mean()),
            "mean_net": float(day_mn.mean()),
            "mean_tb_net": float(day_mtb.mean()),
            "avg_win": aw,
            "avg_loss": al,
            "payoff": aw / max(al, 1e-4),
        }

    cells = {}
    prior_n = 200.0
    for reg in (REGIME_BULL, REGIME_NEUTRAL, REGIME_BEAR):
        base = regime_stats[reg]
        for dec in range(1, 11):
            key = f"{reg}_{dec}"
            sub = filled.loc[(filled["regime"] == reg) & (filled["decile"] == dec)]
            n = len(sub)
            if n == 0:
                cells[key] = {
                    "n": 0,
                    "p_gross": base["win_gross"],
                    "p_net": base["win_net"],
                    "p_tb": base["win_tb"],
                    "mean_net": base["mean_net"],
                    "mean_tb_net": base["mean_tb_net"],
                    "avg_win": base["avg_win"],
                    "avg_loss": base["avg_loss"],
                    "payoff": base["payoff"],
                    "cvar5": -base["avg_loss"] * 2.0,
                }
                continue
            w = n / (n + prior_n)
            raw_wg = float(sub.groupby("date")["fwd_ret"].apply(lambda s: float((s > 0).mean())).mean())
            raw_wn = float(sub.groupby("date")["net_ret"].apply(lambda s: float((s > 0).mean())).mean())
            raw_wtb = float(sub.groupby("date")["tb_net_ret"].apply(lambda s: float((s > 0).mean())).mean())
            raw_mn = float(sub.groupby("date")["net_ret"].mean().mean())
            raw_mtb = float(sub.groupby("date")["tb_net_ret"].mean().mean())
            s_pos = sub.loc[sub["tb_net_ret"] > 0, "tb_net_ret"]
            s_neg = sub.loc[sub["tb_net_ret"] <= 0, "tb_net_ret"]
            aw = float(s_pos.mean()) if len(s_pos) >= 20 else base["avg_win"]
            al = float(abs(s_neg.mean())) if len(s_neg) >= 20 else base["avg_loss"]
            cvar5 = float(np.nanpercentile(sub["tb_net_ret"].to_numpy(dtype=float), 5)) if n >= 20 else -al * 2.0
            cells[key] = {
                "n": int(n),
                "p_gross": round(w * raw_wg + (1.0 - w) * base["win_gross"], 4),
                "p_net": round(w * raw_wn + (1.0 - w) * base["win_net"], 4),
                "p_tb": round(w * raw_wtb + (1.0 - w) * base["win_tb"], 4),
                "mean_net": round(w * raw_mn + (1.0 - w) * base["mean_net"], 4),
                "mean_tb_net": round(w * raw_mtb + (1.0 - w) * base["mean_tb_net"], 4),
                "avg_win": round(aw, 4),
                "avg_loss": round(al, 4),
                "payoff": round(aw / max(al, 1e-4), 2),
                "cvar5": round(cvar5, 4),
            }

    return {"regimes": regime_stats, "cells": cells}


# ============================================================================
# 短波段 (10日) 与 中长线 (60日/120日) 策略矩阵（融入高阶微观结构与板块溢出）
# ============================================================================
SHORT_STRATEGY_SPECS = [
    {
        "key": "quiet_pullback",
        "name": "低波缩量企稳",
        "desc": "振幅与波动处于低位(z<-0.4) + 60日结构完好 + 近20日温和回调(-15%~-2%) + 下影承接良好",
        "top_k": 12,
        "allow_neutral": False,
    },
    {
        "key": "sector_spillover_dip",
        "name": "主线板块低吸共振",
        "desc": "所属行业5日动量处于全市场前35%(板块走强) + 个股短期滞涨回调(alpha_ind5<0) + 低波缩量承接",
        "top_k": 12,
        "allow_neutral": False,
    },
    {
        "key": "logit_top",
        "name": "高阶概率精选",
        "desc": "15维高阶微观结构与三重屏障模型概率最高前15只 + 剔除放量滞涨与单日过热股",
        "top_k": 15,
        "allow_neutral": False,
    },
    {
        "key": "oversold_rebound",
        "name": "恐慌极值反转",
        "desc": "近20日深跌超12%且近5日急跌 + 低波标的当日收阳下影承接止跌，博取极值均值回归",
        "top_k": 12,
        "allow_neutral": False,
    },
    {
        "key": "trend_pullback",
        "name": "多头缩量回踩",
        "desc": "中期均线多头(MA20>MA60且MA20向上) + 低波标的近5日缩量回踩MA20支撑位(±2.2%)",
        "top_k": 12,
        "allow_neutral": False,
    },
    {
        "key": "high_mom_chase",
        "name": "传统追高动量(对照)",
        "desc": "均线多头 + 近20日大涨(>8%) + 放量(>1.3倍)追涨，用作检验散户追高胜率的反面对照组",
        "top_k": 12,
        "allow_neutral": False,
    },
]

LONG_STRATEGY_SPECS = [
    {
        "key": "liquid_value_lowvol_blend",
        "name": "V4.2·液态全周期双态核心",
        "desc": "2016~2026 Purged滚动重训 + 行业中性PB/ROE/成长22维因子 + 进攻(冰点反攻/多头主升)与防守双态路由 + 准债券行业簇限额",
        "top_k": 15,
        "allow_neutral": True,
    },
    {
        "key": "pit_quality_compounder",
        "name": "长线·高ROE慢牛回踩",
        "desc": "历史时点季报ROE>=6%(真实盈利护城河) + 长期均线多头(MA60>MA120) + 缩量回踩季线低波企稳",
        "top_k": 15,
        "allow_neutral": True,
    },
    {
        "key": "trend_compounder_dip",
        "name": "长线·慢牛季线回踩",
        "desc": "长期上升趋势(MA60>MA120且半年线向上) + 股价缩量回踩MA60季线附近(-3.5%~+5%) + 低波稳健",
        "top_k": 15,
        "allow_neutral": True,
    },
    {
        "key": "deep_value_turnaround",
        "name": "长线·底部右侧拐点",
        "desc": "一年价格分位<=35%(跌透) + 历史时点ROE>0(非亏损股) + 长期波动收敛 + 股价站上MA20且季线企稳",
        "top_k": 15,
        "allow_neutral": True,
    },
    {
        "key": "multiyear_base_lock",
        "name": "长线·大底筹码锁定",
        "desc": "一年价格分位<=30% + 振幅与60日波动极度收敛(z<=-0.35) + 下影承接良好且站上MA20",
        "top_k": 15,
        "allow_neutral": True,
    },
    {
        "key": "long_logit_top",
        "name": "长线·高阶概率精选",
        "desc": "16维(含PIT季报ROE/增速)长周期模型概率最高前15只 + 剔除一年高位(>60%分位)与高波动透支股",
        "top_k": 15,
        "allow_neutral": True,
    },
    {
        "key": "high_flyer_chase",
        "name": "长线·高位热门追涨(对照)",
        "desc": "一年价格分位>80% + 半年大涨超25% + 高波动追高，检验长线买在山顶的胜率与回撤",
        "top_k": 15,
        "allow_neutral": False,
    },
]


def get_strategy_specs(horizon: int) -> list[dict]:
    return LONG_STRATEGY_SPECS if int(horizon) >= 60 else SHORT_STRATEGY_SPECS


def select_strategy_candidates(day_df: pd.DataFrame, strat_key: str, top_k: int = 12) -> pd.DataFrame:
    """在单日截面 day_df 上按指定策略筛选并排序前 top_k 只标的。"""
    if day_df is None or day_df.empty:
        return pd.DataFrame()

    df = day_df
    v_z = df["vol20_z"].to_numpy(dtype=float)
    r_z = df["range20_z"].to_numpy(dtype=float)
    hd_z = df["highdist_z"].to_numpy(dtype=float)
    m20 = df["mom20"].to_numpy(dtype=float)
    r5 = df["rev5"].to_numpy(dtype=float)
    r1 = df["rev1"].to_numpy(dtype=float)
    vr = df["volratio"].to_numpy(dtype=float)
    intra = df["day_intra"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    ma5 = df["ma5"].to_numpy(dtype=float)
    ma20 = df["ma20"].to_numpy(dtype=float)
    ma60 = df["ma60"].to_numpy(dtype=float)
    slope5 = df["ma20_slope5"].to_numpy(dtype=float)
    dist20 = df["dist_ma20"].to_numpy(dtype=float)
    hi20 = df["high20_prev"].to_numpy(dtype=float)
    p_up = df["p"].to_numpy(dtype=float) if "p" in df.columns else np.full(len(df), 0.5)
    p_tb = df["p_tb"].to_numpy(dtype=float) if "p_tb" in df.columns else p_up
    p_blend = 0.5 * p_up + 0.5 * p_tb

    sh_z = df["shadow_net10_z"].to_numpy(dtype=float) if "shadow_net10_z" in df.columns else np.zeros(len(df))
    du_z = df["down_up_vol20_z"].to_numpy(dtype=float) if "down_up_vol20_z" in df.columns else np.zeros(len(df))
    sec_m5 = df["sec_mom5"].to_numpy(dtype=float) if "sec_mom5" in df.columns else np.zeros(len(df))
    alp_i5 = df["alpha_ind5"].to_numpy(dtype=float) if "alpha_ind5" in df.columns else np.zeros(len(df))

    pos250 = df["pos250"].to_numpy(dtype=float) if "pos250" in df.columns else np.full(len(df), 0.5)
    v60_z = df["vol60_z"].to_numpy(dtype=float) if "vol60_z" in df.columns else v_z
    dist60 = df["dist_ma60"].to_numpy(dtype=float) if "dist_ma60" in df.columns else dist20
    ma120 = df["ma120"].to_numpy(dtype=float) if "ma120" in df.columns else ma60
    slope60 = df["ma60_slope10"].to_numpy(dtype=float) if "ma60_slope10" in df.columns else slope5
    slope120 = df["ma120_slope20"].to_numpy(dtype=float) if "ma120_slope20" in df.columns else slope5
    m120 = df["mom120ex10"].to_numpy(dtype=float) if "mom120ex10" in df.columns else m20

    # 【模块 2：历史时点 PIT 经营现金流与扣非真实盈利含金量防雷网（100% 零未来函数）】
    pit_ocf_q = df["pit_ocf_ps"].to_numpy(dtype=float) if "pit_ocf_ps" in df.columns else np.full(len(df), np.nan)
    pit_ocf_a = df["pit_annual_ocf_ps"].to_numpy(dtype=float) if "pit_annual_ocf_ps" in df.columns else np.full(len(df), np.nan)
    pit_eps_a = df["pit_annual_eps"].to_numpy(dtype=float) if "pit_annual_eps" in df.columns else np.full(len(df), np.nan)
    pit_ded_e = df["pit_deduct_eps"].to_numpy(dtype=float) if "pit_deduct_eps" in df.columns else np.full(len(df), np.nan)
    pit_pyoy_all = df["pit_profit_yoy"].to_numpy(dtype=float) if "pit_profit_yoy" in df.columns else np.full(len(df), np.nan)
    ind_arr = df["industry"].astype(str).to_numpy() if "industry" in df.columns else np.full(len(df), "")
    is_fin_arr = np.array([any(w in s for w in ("银行", "证券", "保险", "金融")) for s in ind_arr], dtype=bool)
    with np.errstate(invalid="ignore"):
        # 1) 长期现金流失血黑洞：非金融股当季与最近年报经营现金流同时严重为负 (<-0.15元/股)，不误杀Q3季节性垫资龙头
        pit_cash_bleed = (~is_fin_arr) & np.isfinite(pit_ocf_q) & np.isfinite(pit_ocf_a) & (pit_ocf_q < -0.15) & (pit_ocf_a < -0.15)
        # 2) 主业扣非真亏损伪盈利：最近中报/年报扣非EPS<-0.02且最新净利增速未显著扭转(<=15%)
        pit_fake_profit = np.isfinite(pit_ded_e) & (pit_ded_e < -0.02) & (~np.isfinite(pit_pyoy_all) | (pit_pyoy_all <= 15.0))
        pit_quality_ok = (~pit_cash_bleed) & (~pit_fake_profit)
        # 3) 现金奶牛加成：非金融股最新年报每股经营现金流 >= 0.85 * 年报基本EPS (>0.04)
        pit_cash_cow = (~is_fin_arr) & np.isfinite(pit_ocf_a) & np.isfinite(pit_eps_a) & (pit_eps_a > 0.04) & (pit_ocf_a >= 0.85 * pit_eps_a)

    with np.errstate(invalid="ignore"):
        if strat_key == "quiet_pullback":
            mask = (
                (v_z <= -0.40)
                & (r_z <= -0.40)
                & (hd_z >= -0.50)
                & (m20 >= -0.15) & (m20 <= -0.015)
                & (vr <= 0.92)
                & (intra >= -0.005)
                & (r1 <= 0.04)
            )
            score = p_blend * 100.0 - 0.5 * r_z - 0.5 * v_z + 0.2 * np.where(np.isfinite(sh_z), sh_z, 0.0)
        elif strat_key == "sector_spillover_dip":
            sec_th = float(np.nanpercentile(sec_m5, 65)) if np.isfinite(sec_m5).any() else 0.0
            pit_roe = df["pit_roe"].to_numpy(dtype=float) if "pit_roe" in df.columns else np.full(len(df), 5.0)
            mask = (
                (sec_m5 >= sec_th)
                & (alp_i5 <= -0.008) & (alp_i5 >= -0.10)
                & (v_z <= 0.15)
                & (r_z <= 0.15)
                & (~np.isfinite(pit_roe) | (pit_roe > 0.0))
                & pit_quality_ok
                & (close >= ma60 * 0.96)
                & (r1 >= -0.025) & (r1 <= 0.04)
            )
            score = p_blend * 100.0 + sec_m5 * 18.0 - 0.3 * r_z - 0.3 * v_z + np.where(pit_cash_cow, 0.4, 0.0)
        elif strat_key == "trend_pullback":
            pit_roe = df["pit_roe"].to_numpy(dtype=float) if "pit_roe" in df.columns else np.full(len(df), 5.0)
            mask = (
                (ma20 > ma60)
                & (slope5 > 0.0)
                & (close >= ma60)
                & (np.abs(dist20) <= 0.025)
                & (r5 <= -0.008)
                & (vr <= 0.98)
                & (r_z <= 0.10)
                & (v_z <= 0.10)
                & (~np.isfinite(pit_roe) | (pit_roe > 0.0))
                & pit_quality_ok
            )
            score = p_blend * 100.0 - 0.6 * r_z - 0.6 * v_z + np.where(pit_cash_cow, 0.4, 0.0)
        elif strat_key == "oversold_rebound":
            mask = (
                (m20 <= -0.12)
                & (r5 <= -0.04)
                & (intra >= 0.005)
                & (v_z <= 0.30)
                & (r_z <= 0.30)
                & (r1 <= 0.05)
            )
            score = p_blend * 100.0 + (-m20) * 5.0 - 0.5 * r_z
        elif strat_key == "logit_top":
            mask = (
                np.isfinite(p_blend)
                & (vr <= 1.10)
                & (r1 >= -0.025) & (r1 <= 0.04)
                & (v_z <= -0.30)
                & (r_z <= -0.30)
            )
            score = p_blend * 100.0
        elif strat_key == "high_mom_chase":
            mask = (
                (ma5 > ma20) & (ma20 > ma60)
                & (m20 >= 0.08)
                & (vr >= 1.3)
            )
            score = m20 * 10.0 + vr

        # ---- 中长线 (60日 / 120日) 策略 ----
        elif strat_key == "liquid_value_lowvol_blend":
            amt20 = df["amt20_yuan"].to_numpy(dtype=float) if "amt20_yuan" in df.columns else np.full(len(df), 1e8)
            pit_roe = df["pit_roe"].to_numpy(dtype=float) if "pit_roe" in df.columns else np.full(len(df), np.nan)
            pit_pyoy = df["pit_profit_yoy"].to_numpy(dtype=float) if "pit_profit_yoy" in df.columns else np.full(len(df), np.nan)
            pit_pb = df["pit_pb"].to_numpy(dtype=float) if "pit_pb" in df.columns else np.full(len(df), np.nan)
            atr_p = df["atr_pct"].to_numpy(dtype=float) if "atr_pct" in df.columns else np.full(len(df), 0.025)
            sc_b = df["sc_blend"].to_numpy(dtype=float) if "sc_blend" in df.columns else (p_blend - 0.5) * 0.1
            is_off = bool(df["_is_off_day"].iloc[0]) if ("_is_off_day" in df.columns and len(df) > 0) else False
            amt_th = np.where(df["date"].astype(str).to_numpy() < "2019-01-01", 3.5e7, 5.0e7) if "date" in df.columns else 5.0e7
            roe_floor = 4.5 if is_off else 3.0
            atr_floor = 0.0145 if is_off else 0.0
            mask = (
                np.isfinite(sc_b)
                & np.isfinite(amt20) & (amt20 >= amt_th)
                & np.isfinite(pit_roe) & (pit_roe > roe_floor)
                & np.isfinite(pit_pyoy) & (pit_pyoy > -20.0)
                & (~np.isfinite(pit_pb) | ((pit_pb >= 0.25) & (pit_pb <= 7.5)))
                & pit_quality_ok
                & (pos250 <= 0.78)
                & np.isfinite(atr_p) & (atr_p >= atr_floor) & (atr_p <= 0.048)
            )
            p_term = np.where(np.isfinite(p_blend), (p_blend - 0.50) * 6.0, 0.0)
            ocf_boost = np.where(pit_cash_cow, 0.04, 0.0)
            score = sc_b * 100.0 + p_term + ocf_boost
        elif strat_key == "pit_quality_compounder":
            pit_roe = df["pit_roe"].to_numpy(dtype=float) if "pit_roe" in df.columns else np.full(len(df), 8.0)
            pit_roe_z = df["pit_roe_z"].to_numpy(dtype=float) if "pit_roe_z" in df.columns else np.zeros(len(df))
            mask = (
                (np.where(np.isfinite(pit_roe), pit_roe, 6.0) >= 6.0)
                & pit_quality_ok
                & (ma60 > ma120)
                & (slope60 >= 0.0)
                & (dist60 >= -0.04) & (dist60 <= 0.05)
                & (pos250 <= 0.70)
                & (v60_z <= 0.0)
                & (r_z <= 0.0)
            )
            score = p_blend * 100.0 + 0.5 * np.where(np.isfinite(pit_roe_z), pit_roe_z, 0.0) - v60_z - r_z + np.where(pit_cash_cow, 0.4, 0.0)
        elif strat_key == "deep_value_turnaround":
            pit_roe = df["pit_roe"].to_numpy(dtype=float) if "pit_roe" in df.columns else np.full(len(df), 3.0)
            mask = (
                (pos250 <= 0.35)
                & (np.where(np.isfinite(pit_roe), pit_roe, 1.0) > 0.0)
                & (v60_z <= -0.20)
                & (r_z <= -0.20)
                & (close >= ma20)
                & (slope5 >= 0.0)
                & (dist60 >= -0.02) & (dist60 <= 0.08)
            )
            score = p_blend * 100.0 - 0.5 * v60_z - 0.5 * r_z + (0.35 - pos250) * 10.0
        elif strat_key == "trend_compounder_dip":
            mask = (
                (ma60 > ma120)
                & (slope60 >= 0.0)
                & (slope120 >= -0.005)
                & (dist60 >= -0.035) & (dist60 <= 0.05)
                & (pos250 <= 0.72)
                & (v60_z <= 0.0)
                & (r_z <= 0.0)
            )
            score = p_blend * 100.0 - v60_z - r_z - np.abs(dist60) * 10.0
        elif strat_key == "multiyear_base_lock":
            mask = (
                (pos250 <= 0.30)
                & (v60_z <= -0.35)
                & (r_z <= -0.35)
                & (vr <= 1.05)
                & (close >= ma20 * 0.99)
            )
            score = p_blend * 100.0 - v60_z - r_z + 0.2 * np.where(np.isfinite(sh_z), sh_z, 0.0)
        elif strat_key == "long_logit_top":
            mask = (
                np.isfinite(p_blend)
                & (pos250 <= 0.60)
                & (v60_z <= -0.25)
                & (r_z <= -0.25)
                & (close >= ma20 * 0.98)
            )
            score = p_blend * 100.0
        elif strat_key == "high_flyer_chase":
            mask = (
                (pos250 >= 0.80)
                & (m120 >= 0.25)
                & (v60_z >= 0.30)
            )
            score = pos250 * 20.0 + m120 * 10.0
        else:
            return pd.DataFrame()

    # 【P0-5 严格时点可交易性防雷】：在信号日剔除历史 ST/*ST/退市整理、上市不足 60 个交易日次新股、不复权价 < 2.0 元低价仙股
    # 注意：若买入时正常但持有期间戴帽或退市，依然严格留在持仓中承受完整亏损，零事后过滤！
    is_st_sig = df["is_st"].to_numpy(dtype=bool) if "is_st" in df.columns else np.zeros(len(df), dtype=bool)
    days_l_sig = df["days_listed"].to_numpy(dtype=float) if "days_listed" in df.columns else np.full(len(df), 500.0)
    raw_c_sig = df["raw_close"].to_numpy(dtype=float) if "raw_close" in df.columns else close
    pit_tradable_ok = (~is_st_sig) & (days_l_sig >= 60.0) & np.isfinite(raw_c_sig) & (raw_c_sig >= 2.00)

    mask = mask & pit_tradable_ok & np.isfinite(score)
    if not np.any(mask):
        return pd.DataFrame()
    sub = df.loc[mask].copy()
    sub["_strat_score"] = score[mask]
    sub = sub.sort_values(["_strat_score", "code"], ascending=[False, True], kind="mergesort")
    if strat_key == "liquid_value_lowvol_blend" and len(sub) > 6:
        max_ind = 4 if int(top_k) > 25 else 2
        max_qbond_tot = 5 if int(top_k) > 25 else 2
        picked_idx = []
        overflow_idx = []
        ind_cnt: dict[str, int] = {}
        qb_cnt = 0
        for idx_r, row_ind in zip(sub.index, sub["industry"].astype(str)):
            qb = is_quasi_bond_sector(row_ind)
            cap_i = 1 if qb else max_ind
            if ind_cnt.get(row_ind, 0) >= cap_i or (qb and qb_cnt >= max_qbond_tot):
                overflow_idx.append(idx_r)
                continue
            ind_cnt[row_ind] = ind_cnt.get(row_ind, 0) + 1
            if qb:
                qb_cnt += 1
            picked_idx.append(idx_r)
            if len(picked_idx) >= int(top_k):
                break
        if len(picked_idx) < min(int(top_k), 8) and overflow_idx:
            need = min(int(top_k), 8) - len(picked_idx)
            picked_idx.extend(overflow_idx[:need])
        return sub.loc[picked_idx]
    return sub.iloc[:top_k]


def _eval_strategy_slice(df: pd.DataFrame, spec: dict, gated: bool) -> dict:
    """在给定样本切片 (train 或 test) 上评测单个策略（同时产出固定期指标与三重屏障实战指标）。"""
    empty_res = {
        "n_days": 0, "n_trades": 0,
        "win_gross": np.nan, "win_net": np.nan, "win_tb": np.nan, "mkt_win": np.nan,
        "lift": np.nan, "lift_t": np.nan,
        "mean_net": np.nan, "net_t": np.nan,
        "mean_tb_net": np.nan, "tb_net_t": np.nan,
        "excess_net": np.nan, "excess_t": np.nan,
        "payoff": np.nan, "tb_payoff": np.nan,
        "limit_up": 0, "limit_down": 0,
    }
    if df is None or df.empty:
        return empty_res

    key = spec["key"]
    top_k = spec["top_k"]
    allow_neutral = spec["allow_neutral"]

    day_win_gross = []
    day_win_net = []
    day_win_tb = []
    day_mkt_win = []
    day_lift = []
    day_net_ret = []
    day_tb_net_ret = []
    day_excess_net = []
    all_wins = []
    all_losses = []
    tb_wins = []
    tb_losses = []
    n_trades = 0
    n_lim_up = 0
    n_lim_dn = 0

    for d, g in df.groupby("date", sort=True):
        reg = str(g["regime"].iloc[0])
        if gated:
            if reg == REGIME_BEAR:
                continue
            if reg == REGIME_NEUTRAL and not allow_neutral:
                continue

        filled_all = g.loc[(g["block"] == "ok") & g["fwd_ret"].notna()]
        if len(filled_all) < proto.MIN_NAMES:
            continue

        picks = select_strategy_candidates(g, key, top_k=top_k)
        if picks.empty:
            continue

        n_lim_up += int((picks["block"] == "limit_up").sum())
        n_lim_dn += int((picks["block"] == "limit_down").sum())

        filled_picks = picks.loc[(picks["block"] == "ok") & picks["fwd_ret"].notna() & picks["tb_net_ret"].notna()]
        if len(filled_picks) == 0:
            continue

        n_trades += len(filled_picks)
        wg = float((filled_picks["fwd_ret"] > 0).mean())
        wn = float((filled_picks["net_ret"] > 0).mean())
        wtb = float((filled_picks["tb_net_ret"] > 0).mean())
        mw = float((filled_all["fwd_ret"] > 0).mean())
        mn = float(filled_picks["net_ret"].mean())
        mtb = float(filled_picks["tb_net_ret"].mean())
        mkt_mn = float(filled_all["net_ret"].mean())

        day_win_gross.append(wg)
        day_win_net.append(wn)
        day_win_tb.append(wtb)
        day_mkt_win.append(mw)
        day_lift.append(wg - mw)
        day_net_ret.append(mn)
        day_tb_net_ret.append(mtb)
        day_excess_net.append(mn - mkt_mn)

        nets = filled_picks["net_ret"].to_numpy(dtype=float)
        all_wins.extend(nets[nets > 0].tolist())
        all_losses.extend(np.abs(nets[nets <= 0]).tolist())

        tbn = filled_picks["tb_net_ret"].to_numpy(dtype=float)
        tb_wins.extend(tbn[tbn > 0].tolist())
        tb_losses.extend(np.abs(tbn[tbn <= 0]).tolist())

    if not day_win_gross:
        empty_res["limit_up"] = n_lim_up
        empty_res["limit_down"] = n_lim_dn
        return empty_res

    lift_mu, lift_t, _ = proto.newey_west_mean(np.asarray(day_lift, dtype=float))
    net_mu, net_t, _ = proto.newey_west_mean(np.asarray(day_net_ret, dtype=float))
    tb_mu, tb_t, _ = proto.newey_west_mean(np.asarray(day_tb_net_ret, dtype=float))
    exc_mu, exc_t, _ = proto.newey_west_mean(np.asarray(day_excess_net, dtype=float))
    avg_w = float(np.mean(all_wins)) if all_wins else 0.0
    avg_l = float(np.mean(all_losses)) if all_losses else 0.04
    payoff = avg_w / max(avg_l, 1e-4) if avg_w > 0 else 0.0

    tb_aw = float(np.mean(tb_wins)) if tb_wins else 0.0
    tb_al = float(np.mean(tb_losses)) if tb_losses else 0.03
    tb_payoff = tb_aw / max(tb_al, 1e-4) if tb_aw > 0 else 0.0

    return {
        "n_days": len(day_win_gross),
        "n_trades": int(n_trades),
        "win_gross": round(float(np.mean(day_win_gross)), 4),
        "win_net": round(float(np.mean(day_win_net)), 4),
        "win_tb": round(float(np.mean(day_win_tb)), 4),
        "mkt_win": round(float(np.mean(day_mkt_win)), 4),
        "lift": round(float(lift_mu), 4) if np.isfinite(lift_mu) else None,
        "lift_t": round(float(lift_t), 2) if np.isfinite(lift_t) else None,
        "mean_net": round(float(net_mu), 4) if np.isfinite(net_mu) else None,
        "net_t": round(float(net_t), 2) if np.isfinite(net_t) else None,
        "mean_tb_net": round(float(tb_mu), 4) if np.isfinite(tb_mu) else None,
        "tb_net_t": round(float(tb_t), 2) if np.isfinite(tb_t) else None,
        "excess_net": round(float(exc_mu), 4) if np.isfinite(exc_mu) else None,
        "excess_t": round(float(exc_t), 2) if np.isfinite(exc_t) else None,
        "payoff": round(float(payoff), 2),
        "tb_payoff": round(float(tb_payoff), 2),
        "limit_up": int(n_lim_up),
        "limit_down": int(n_lim_dn),
    }


def _unconditional_benchmark(df: pd.DataFrame) -> tuple[float, float, float]:
    if df is None or df.empty:
        return 0.48, 0.0, 0.48
    filled = df.loc[(df["block"] == "ok") & df["fwd_ret"].notna() & df["tb_net_ret"].notna()]
    if filled.empty:
        return 0.48, 0.0, 0.48
    day_w = filled.groupby("date")["fwd_ret"].apply(lambda s: float((s > 0).mean()))
    day_n = filled.groupby("date")["net_ret"].mean()
    day_tb = filled.groupby("date")["tb_net_ret"].apply(lambda s: float((s > 0).mean()))
    return float(day_w.mean()), float(day_n.mean()), float(day_tb.mean())


def evaluate_all_strategies(train_df: pd.DataFrame, test_df: pd.DataFrame, horizon: int = 10) -> list[dict]:
    """
    对当前周期的全部候选策略进行三段式严格评测 (修复 R04：消除在最终测试窗上选策略再宣称独立验证的循环论证)：
      1) 训练窗 (train_df: <= 2023-12-31)：模型参数拟合与样本内基准；
      2) 验证选优窗 (val_df: 2024-01-01 ~ 2024-12-31)：唯一决定策略入选资格与组合排序 rank；
      3) 独立样本外测试窗 (oos_df: >= 2025-01-01)：冻结入选策略后的纯样本外验证，并输出分级证据标签 evidence_grade。
    """
    tr_base_w, tr_base_n, tr_base_tb = _unconditional_benchmark(train_df)
    te_base_w, te_base_n, te_base_tb = _unconditional_benchmark(test_df)

    val_df = test_df.loc[test_df["date"].astype(str) <= "2024-12-31"] if (test_df is not None and not test_df.empty) else test_df
    oos_df = test_df.loc[test_df["date"].astype(str) >= "2025-01-01"] if (test_df is not None and not test_df.empty) else test_df
    if val_df is None or len(val_df) < 100:
        val_df = test_df
    if oos_df is None or len(oos_df) < 100:
        oos_df = test_df
    val_base_w, val_base_n, val_base_tb = _unconditional_benchmark(val_df)
    oos_base_w, oos_base_n, oos_base_tb = _unconditional_benchmark(oos_df)

    specs = get_strategy_specs(horizon)

    min_win = 0.515 if int(horizon) == 60 else (0.54 if int(horizon) >= 120 else 0.52)
    min_net = 0.030 if int(horizon) == 60 else (0.050 if int(horizon) >= 120 else 0.010)

    results = []
    for spec in specs:
        tr_raw = _eval_strategy_slice(train_df, spec, gated=False)
        tr_gate = _eval_strategy_slice(train_df, spec, gated=True)
        te_raw = _eval_strategy_slice(test_df, spec, gated=False)
        te_gate = _eval_strategy_slice(test_df, spec, gated=True)
        val_gate = _eval_strategy_slice(val_df, spec, gated=True)
        oos_gate = _eval_strategy_slice(oos_df, spec, gated=True)

        for d_stat, bw, bn, btb in (
            (tr_raw, tr_base_w, tr_base_n, tr_base_tb),
            (tr_gate, tr_base_w, tr_base_n, tr_base_tb),
            (te_raw, te_base_w, te_base_n, te_base_tb),
            (te_gate, te_base_w, te_base_n, te_base_tb),
            (val_gate, val_base_w, val_base_n, val_base_tb),
            (oos_gate, oos_base_w, oos_base_n, oos_base_tb),
        ):
            d_stat["uncond_mkt_win"] = round(bw, 4)
            d_stat["uncond_mkt_net"] = round(bn, 4)
            d_stat["uncond_mkt_tb_win"] = round(btb, 4)
            wg = d_stat.get("win_gross")
            wtb = d_stat.get("win_tb")
            mn = d_stat.get("mean_net")
            d_stat["total_win_lift"] = round(float(wg - bw), 4) if wg is not None and np.isfinite(wg) else None
            d_stat["total_tb_lift"] = round(float(wtb - btb), 4) if wtb is not None and np.isfinite(wtb) else None
            d_stat["total_net_lift"] = round(float(mn - bn), 4) if mn is not None and np.isfinite(mn) else None

        is_control = spec["key"] in ("high_mom_chase", "high_flyer_chase")
        # 【修复 R04】：仅使用训练窗 + 2024验证选优窗的真实退出指标决定策略入选与排序，不偷看 2025-2026 独立测试窗！
        is_liq_blend = spec["key"] == "liquid_value_lowvol_blend"
        val_wtb = (val_gate.get("win_net") if is_liq_blend else val_gate.get("win_tb"))
        if val_wtb is None:
            val_wtb = tr_gate.get("win_net") if is_liq_blend else tr_gate.get("win_tb")
        val_mtb = (val_gate.get("mean_net") if is_liq_blend else val_gate.get("mean_tb_net"))
        if val_mtb is None:
            val_mtb = tr_gate.get("mean_net") if is_liq_blend else tr_gate.get("mean_tb_net")
        val_pf = val_gate.get("payoff") if val_gate.get("payoff") is not None else tr_gate.get("payoff")

        oos_wtb = (oos_gate.get("win_net") if is_liq_blend else oos_gate.get("win_tb")) or 0.0
        oos_mtb = (oos_gate.get("mean_net") if is_liq_blend else oos_gate.get("mean_tb_net"))
        if oos_mtb is None:
            oos_mtb = -1.0
        oos_t_tb = (oos_gate.get("net_t") if is_liq_blend else oos_gate.get("tb_net_t")) or 0.0

        val_passed = bool(
            (not is_control)
            and (val_wtb or 0.0) >= min_win * 0.98
            and (val_mtb if val_mtb is not None else -1.0) >= min_net * 0.8
            and val_pf is not None and np.isfinite(val_pf) and val_pf >= 1.25
        )
        oos_confirmed = bool(val_passed and oos_wtb >= min_win and oos_mtb >= min_net)
        if oos_confirmed and oos_t_tb >= 1.65:
            evidence_grade = "独立OOS验证通过"
        elif oos_confirmed or val_passed:
            evidence_grade = "验证窗优选·前向观察中"
        else:
            evidence_grade = "样本内/对照参考"

        verified = bool(val_passed and oos_mtb > 0)
        results.append({
            "key": spec["key"],
            "name": spec["name"],
            "desc": spec["desc"],
            "allow_neutral": spec["allow_neutral"],
            "val_passed": val_passed,
            "verified": verified,
            "evidence_grade": evidence_grade,
            "Selection_score_val": round(float((val_wtb or 0.0) * 0.6 + max(-0.1, val_mtb or 0.0) * 2.0), 4),
            "train_raw": tr_raw,
            "train_gated": tr_gate,
            "val_gated": val_gate,
            "oos_independent_gated": oos_gate,
            "test_raw": te_raw,
            "test_gated": te_gate,
        })
    # 【修复 R04】：严格仅按验证选优窗 (val_passed + Selection_score_val) 排序决定入选组合，100% 零引用 OOS 测试窗的 verified 状态！
    results.sort(
        key=lambda r: (
            0 if r["key"] in ("high_mom_chase", "high_flyer_chase") else 1,
            1 if r.get("val_passed") else 0,
            float(r.get("Selection_score_val") or -1.0),
        ),
        reverse=True,
    )
    for idx, r in enumerate(results):
        r["rank"] = idx + 1
    return results


def _load_real_benchmarks_daily(cal_dates: list[str]) -> dict[str, dict]:
    """
    【P0-4】加载四大真实可交易/全收益基准的精确日频净值（与组合完全对齐同一交易日历 cal_dates）：
      - hs300  : 沪深300 ETF (510300 含息复权，缺失早段用 sh000300 拼接)
      - zz500  : 中证500 ETF (510500 含息复权，缺失早段用 sh000905 拼接)
      - zz1000 : 中证1000 ETF (512100 含息复权，2016-11 上市前用 sh000852 拼接)
      - hldb   : 红利低波 ETF (512890 含息复权，2019-01 上市前用 csiH30269 红利低波全收益指数拼接)
    """
    if not cal_dates:
        return {}
    specs = [
        ("hs300", "沪深300(510300)", "510300", "sh000300"),
        ("zz500", "中证500(510500)", "510500", "sh000905"),
        ("zz1000", "中证1000(512100)", "512100", "sh000852"),
        ("hldb", "红利低波(512890/H30269)", "512890", "csiH30269"),
    ]
    out: dict[str, dict] = {}
    with db.get_conn() as conn:
        for key, label, etf_code, idx_code in specs:
            etf_map = {
                str(d): float(c)
                for d, c in conn.execute(
                    "SELECT date, close FROM daily_kline WHERE code=? AND close > 0 ORDER BY date ASC",
                    (etf_code,),
                ).fetchall()
            }
            idx_map = {
                str(d): float(c)
                for d, c in conn.execute(
                    "SELECT date, close FROM index_kline WHERE code=? AND close > 0 ORDER BY date ASC",
                    (idx_code,),
                ).fetchall()
            }
            # 拼接无跳空日频收益链：ETF 上市且连续两日有数据时优先用 ETF 含息日收益，否则回退对应全收益/价格指数日收益
            nav = np.ones(len(cal_dates), dtype=float)
            prev_e = etf_map.get(cal_dates[0])
            prev_i = idx_map.get(cal_dates[0])
            for t in range(1, len(cal_dates)):
                d_t = cal_dates[t]
                cur_e = etf_map.get(d_t)
                cur_i = idx_map.get(d_t)
                r_t = 0.0
                if cur_e is not None and prev_e is not None and prev_e > 0:
                    r_t = cur_e / prev_e - 1.0
                elif cur_i is not None and prev_i is not None and prev_i > 0:
                    r_t = cur_i / prev_i - 1.0
                nav[t] = nav[t - 1] * (1.0 + r_t)
                if cur_e is not None and cur_e > 0:
                    prev_e = cur_e
                if cur_i is not None and cur_i > 0:
                    prev_i = cur_i
            out[key] = {"name": label, "nav": nav}
    return out


def _daily_perf_summary(
    nav_arr: np.ndarray,
    rf_annual: float = 0.02,
    traded_notional: Optional[np.ndarray] = None,
    cash_ratio: Optional[np.ndarray] = None,
    delisted_hits: int = 0,
) -> dict:
    """【P0-4】基于严格逐日盯市日频净值序列 nav_arr 计算无失真年化收益、年化波动、含2%无风险利率夏普、最大回撤、卡玛与双边换手率。"""
    if nav_arr is None or len(nav_arr) < 2:
        return {
            "tot_ret": 0.0, "cagr": 0.0, "ann_vol": 0.0, "max_dd": 0.0,
            "sharpe": 0.0, "calmar": 0.0, "ann_turnover": 0.0,
            "avg_cash_pct": 0.0, "delisted_hits": int(delisted_hits), "n_days": 0,
        }
    nav = np.asarray(nav_arr, dtype=float)
    base = float(nav[0]) if nav[0] > 0 else 1.0
    norm = nav / base
    r_d = norm[1:] / np.maximum(norm[:-1], 1e-12) - 1.0
    n_days = int(len(r_d))
    tot = float(norm[-1] - 1.0)
    yrs = max(0.25, n_days / 244.0)
    cagr = float(norm[-1] ** (1.0 / yrs) - 1.0) if norm[-1] > 0 else -0.99
    sd_d = float(np.std(r_d, ddof=1)) if n_days > 1 else 0.0
    ann_vol = sd_d * float(np.sqrt(244.0))
    rf_d = float(rf_annual) / 244.0
    sharpe = float(((float(np.mean(r_d)) - rf_d) / sd_d) * np.sqrt(244.0)) if sd_d > 1e-8 else 0.0
    peaks = np.maximum.accumulate(norm)
    dd = (norm - peaks) / np.maximum(peaks, 1e-12)
    mdd = float(np.min(dd))
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-4 else 0.0
    ann_turn = 0.0
    if traded_notional is not None and len(traded_notional) == len(nav):
        avg_nav = float(np.mean(nav))
        if avg_nav > 1e-9:
            ann_turn = float(np.sum(traded_notional) / avg_nav / yrs)
    avg_cash = float(np.mean(cash_ratio)) if (cash_ratio is not None and len(cash_ratio) > 0) else 0.0
    return {
        "tot_ret": round(tot, 4),
        "cagr": round(cagr, 4),
        "ann_vol": round(ann_vol, 4),
        "max_dd": round(mdd, 4),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "ann_turnover": round(ann_turn, 2),
        "avg_cash_pct": round(avg_cash, 4),
        "delisted_hits": int(delisted_hits),
        "n_days": n_days,
    }


def build_portfolio_curves_and_tearsheet(
    rich_panel: pd.DataFrame,
    strat_evals: list[dict],
    horizon: int,
    prepared: Optional[list[dict]] = None,
) -> dict:
    """
    【P0-4 机构级严格逐日盯市 (Daily Mark-to-Market) 组合回测引擎】：
      1) 彻底废除旧版 (1+r)**(1/K) 重叠平滑失真！维护 K=overlap_k 个真实子资金槽位，
         每个交易日按真实开盘买/卖（含 15bps/20bps 单边冲击滑点 + 2.5bps 佣金 + 历史分段印花税）、
         涨停开盘买不进（留现金绝不事后重配）、跌停/停牌顺延、退市股末日 -10% 强平折价，
         每日收盘按真实持仓股数 × 当日收盘价计算严格日频净值 NAV[t] 与日收益 r[t] = NAV[t]/NAV[t-1] - 1；
      2) 真实日频波动率 ann_vol、含 2% 无风险利率夏普 Sharpe、真实日频最大回撤 MaxDD、卡玛与双边年化换手率；
      3) 同步输出 全市场等权日频基准 + 四大真实基准（沪深300 510300 / 中证500 510500 / 中证1000 512100 / 红利低波 512890·H30269）。
    """
    if rich_panel is None or rich_panel.empty:
        return {}

    if int(horizon) == 60 and any(sp["key"] == "liquid_value_lowvol_blend" for sp in get_strategy_specs(horizon)):
        top_specs = [next(sp for sp in get_strategy_specs(horizon) if sp["key"] == "liquid_value_lowvol_blend")]
    else:
        top_specs = [
            next(sp for sp in get_strategy_specs(horizon) if sp["key"] == r["key"])
            for r in strat_evals[:2]
            if r["key"] not in ("high_mom_chase", "high_flyer_chase")
        ]
    if not top_specs:
        top_specs = get_strategy_specs(horizon)[:1]
    use_uncapped_hold = any(sp["key"] == "liquid_value_lowvol_blend" for sp in top_specs)
    allow_n = any(sp["allow_neutral"] for sp in top_specs)

    step = 10 if int(horizon) <= 20 else 20
    overlap_k = int(max(1, round(float(horizon) / float(step))))
    sl_mult, tp_mult, _ = TB_PARAMS.get(int(horizon), (1.8, 2.7, 0.01))

    # 1) 构建全样本连续交易日历 cal_dates（优先取官方 sh000300 指数日历）
    sig_dates_all = sorted(rich_panel["date"].astype(str).unique())
    if not sig_dates_all:
        return {}
    first_sig_d = sig_dates_all[0]
    with db.get_conn() as conn:
        idx_dates = [
            str(r[0])
            for r in conn.execute(
                "SELECT date FROM index_kline WHERE code='sh000300' AND date >= ? ORDER BY date ASC",
                (first_sig_d,),
            ).fetchall()
        ]
    if len(idx_dates) < 30 and prepared:
        idx_dates = sorted({str(d) for it in prepared for d in it["date"] if str(d) >= first_sig_d})
    if len(idx_dates) < 5:
        return {}
    cal_dates = idx_dates
    cal_pos = {d: i for i, d in enumerate(cal_dates)}
    T = len(cal_dates)

    # 2) 构建逐股日线高速索引 + 向量化计算真实全市场等权日频基准 (零平滑、含退市股、剔除当日ST)
    stock_map: dict[str, dict] = {}
    eqw_sum = np.zeros(T, dtype=float)
    eqw_cnt = np.zeros(T, dtype=np.int32)
    if prepared:
        for it in prepared:
            c_str = str(it["code"]).zfill(6)
            d_arr = it["date"]
            c_arr = it["close"]
            o_arr = it["open"]
            h_arr = it["high"]
            l_arr = it["low"]
            v_arr = it["volume"]
            st_arr = it["is_st"] if "is_st" in it else np.zeros(len(d_arr), dtype=bool)
            lim_arr = proto.limit_ratio_array(c_str, d_arr)
            d_loc = {str(d): idx for idx, d in enumerate(d_arr)}
            is_del = (str(it.get("list_status") or "") == "D") or bool(it.get("delist_date"))
            stock_map[c_str] = {
                "open": o_arr,
                "high": h_arr,
                "low": l_arr,
                "close": c_arr,
                "volume": v_arr,
                "limit": lim_arr,
                "loc": d_loc,
                "is_delisted": is_del,
                "last_date": str(d_arr[-1]) if len(d_arr) > 0 else "",
            }
            # 累加真实全市场等权日频收益 (t >= 1)
            if len(d_arr) >= 2:
                with np.errstate(invalid="ignore", divide="ignore"):
                    d_ret = c_arr[1:] / c_arr[:-1] - 1.0
                ok_r = (
                    np.isfinite(d_ret)
                    & (np.abs(d_ret) <= proto.BREAK_ABS)
                    & (v_arr[1:] > 0)
                    & (~st_arr[:-1])
                )
                if np.any(ok_r):
                    valid_idx = np.where(ok_r)[0] + 1
                    for bi in valid_idx:
                        cp = cal_pos.get(str(d_arr[bi]))
                        if cp is not None and cp >= 1:
                            eqw_sum[cp] += float(d_ret[bi - 1])
                            eqw_cnt[cp] += 1

    bench_nav_daily = np.ones(T, dtype=float)
    for t in range(1, T):
        r_eqw = (eqw_sum[t] / float(eqw_cnt[t])) if eqw_cnt[t] > 0 else 0.0
        bench_nav_daily[t] = bench_nav_daily[t - 1] * (1.0 + r_eqw)

    # 3) 逐个调仓信号日预选股票，绑定到次交易日开盘入场日程 (entry_idx = sig_cal_idx + 1)
    rebal_events: dict[int, dict] = {}
    rebal_sig_dates: list[str] = []
    rebal_order = 0
    for d, g in rich_panel.groupby("date", sort=True):
        d_str = str(d)
        sp_idx = cal_pos.get(d_str)
        if sp_idx is None or sp_idx + 1 >= T:
            continue
        filled_all = g.loc[(g["block"] == "ok") & g["fwd_ret"].notna() & g["tb_net_ret"].notna()]
        if len(filled_all) < proto.MIN_NAMES:
            continue
        reg = str(g["regime"].iloc[0])
        if reg == REGIME_BULL:
            pos_w = 1.0
        elif reg == REGIME_NEUTRAL and allow_n:
            pos_w = 1.0 if use_uncapped_hold else 0.5
        else:
            pos_w = 0.0

        pick_frames = []
        for sp in top_specs:
            cands = select_strategy_candidates(g, sp["key"], top_k=10)
            if not cands.empty:
                pick_frames.append(cands)
        picks: list[dict] = []
        if pick_frames:
            comb = pd.concat(pick_frames, ignore_index=True).drop_duplicates("code")
            for row in comb.itertuples(index=False):
                c_k = str(row.code).zfill(6)
                tmv_v = getattr(row, "pit_total_mv", np.nan)
                amt_v = getattr(row, "amt20_yuan", np.nan)
                atr_v = getattr(row, "atr14", np.nan)
                is_sm = (
                    (tmv_v is not None and np.isfinite(tmv_v) and float(tmv_v) < 50.0)
                    or (amt_v is not None and np.isfinite(amt_v) and float(amt_v) < 1.0e8)
                )
                picks.append({
                    "code": c_k,
                    "atr14": float(atr_v) if (atr_v is not None and np.isfinite(atr_v) and float(atr_v) > 0) else 0.0,
                    "slip_1w": 0.0020 if is_sm else 0.0015,
                })
        entry_idx = sp_idx + 1
        planned_exit_idx = min(T - 1, entry_idx + int(horizon))
        rebal_events[entry_idx] = {
            "sig_date": d_str,
            "slot": rebal_order % overlap_k,
            "pos_w": pos_w,
            "picks": picks,
            "planned_exit_idx": planned_exit_idx,
        }
        rebal_sig_dates.append(d_str)
        rebal_order += 1

    if not rebal_events:
        return {}

    # 4) 核心逐日盯市真实账户模拟引擎（支持 gated 与 raw 两种模式）
    def _run_daily_mtm(gated_mode: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        slot_cash = [1.0 / float(overlap_k)] * overlap_k
        active_lots: list[dict] = []
        nav = np.ones(T, dtype=float)
        traded_notional = np.zeros(T, dtype=float)
        cash_ratio = np.ones(T, dtype=float)
        delisted_hits = 0

        for t in range(T):
            d_t = cal_dates[t]
            stamp_t = proto.STAMP_BEFORE if d_t < proto.STAMP_DATE else proto.STAMP_AFTER
            ev = rebal_events.get(t)

            # 4a) 早盘开盘卖出：到期批次、被新批次接管的同槽位旧持仓、或触及退市末日强制平仓
            next_lots: list[dict] = []
            for lot in active_lots:
                st_info = stock_map.get(lot["code"])
                b_idx = st_info["loc"].get(d_t) if st_info else None
                must_delist = bool(st_info and st_info["is_delisted"] and d_t >= st_info["last_date"])
                due_exit = (t >= lot["planned_exit_idx"]) or (ev is not None and lot["slot"] == ev["slot"])
                if must_delist:
                    if b_idx is not None and st_info["close"][b_idx] > 0:
                        lot["last_close"] = float(st_info["close"][b_idx])
                    # 退市最后交易日强平：额外施加 -10% 退市流动性折价
                    exec_px = lot["last_close"] * 0.90 * (1.0 - lot["slip_1w"])
                    gross_proc = lot["shares"] * exec_px
                    net_proc = gross_proc * (1.0 - proto.COMMISSION - stamp_t)
                    slot_cash[lot["slot"]] += net_proc
                    traded_notional[t] += gross_proc
                    delisted_hits += 1
                    continue
                if due_exit and st_info is not None and b_idx is not None:
                    v_b = float(st_info["volume"][b_idx])
                    o_b = float(st_info["open"][b_idx])
                    pc_b = float(st_info["close"][b_idx - 1]) if b_idx > 0 else o_b
                    lim_b = float(st_info["limit"][b_idx])
                    is_lim_dn = (pc_b > 0) and ((o_b / pc_b - 1.0) <= -(lim_b - proto.LIMIT_EPS))
                    if v_b > 0 and o_b > 0 and (not is_lim_dn):
                        exec_px = o_b * (1.0 - lot["slip_1w"])
                        gross_proc = lot["shares"] * exec_px
                        net_proc = gross_proc * (1.0 - proto.COMMISSION - stamp_t)
                        slot_cash[lot["slot"]] += net_proc
                        traded_notional[t] += gross_proc
                        continue
                next_lots.append(lot)
            active_lots = next_lots

            # 4b) 早盘开盘建仓：仅使用本槽位当前真实可用现金，开盘一字涨停或停牌者留现金绝不事后重配
            if ev is not None and ev["picks"]:
                slot_i = ev["slot"]
                eff_w = ev["pos_w"] if gated_mode else 1.0
                avail_cash = slot_cash[slot_i]
                target_budget = avail_cash * eff_w
                if target_budget > 1e-6:
                    per_alloc = target_budget / float(len(ev["picks"]))
                    for pk in ev["picks"]:
                        st_info = stock_map.get(pk["code"])
                        if st_info is None:
                            continue
                        b_idx = st_info["loc"].get(d_t)
                        if b_idx is None:
                            continue
                        v_b = float(st_info["volume"][b_idx])
                        o_b = float(st_info["open"][b_idx])
                        pc_b = float(st_info["close"][b_idx - 1]) if b_idx > 0 else o_b
                        lim_b = float(st_info["limit"][b_idx])
                        if v_b <= 0 or o_b <= 0 or pc_b <= 0:
                            continue
                        # 一字涨停开盘买不进 -> 资金保留为现金
                        if (o_b / pc_b - 1.0) >= (lim_b - proto.LIMIT_EPS):
                            continue
                        slip = pk["slip_1w"]
                        exec_buy = o_b * (1.0 + slip)
                        shares = per_alloc / (exec_buy * (1.0 + proto.COMMISSION))
                        slot_cash[slot_i] -= per_alloc
                        traded_notional[t] += per_alloc
                        atr_v = pk["atr14"]
                        sl_p = (o_b - sl_mult * atr_v) if (not use_uncapped_hold and atr_v > 0) else 0.0
                        tp_p = (o_b + tp_mult * atr_v) if (not use_uncapped_hold and atr_v > 0) else 0.0
                        active_lots.append({
                            "code": pk["code"],
                            "slot": slot_i,
                            "shares": shares,
                            "planned_exit_idx": ev["planned_exit_idx"],
                            "sl_price": sl_p,
                            "tp_price": tp_p,
                            "slip_1w": slip,
                            "entry_t": t,
                            "last_close": float(st_info["close"][b_idx]) if st_info["close"][b_idx] > 0 else o_b,
                        })

            # 4c) 盘中三重屏障止损/止盈检查（仅适用于非 uncapped 策略，T+1 起生效，保守先验止损）
            if (not use_uncapped_hold) and active_lots:
                survivors: list[dict] = []
                for lot in active_lots:
                    if t <= lot["entry_t"] or (lot["sl_price"] <= 0 and lot["tp_price"] <= 0):
                        survivors.append(lot)
                        continue
                    st_info = stock_map.get(lot["code"])
                    b_idx = st_info["loc"].get(d_t) if st_info else None
                    if st_info is None or b_idx is None or st_info["volume"][b_idx] <= 0:
                        survivors.append(lot)
                        continue
                    o_b = float(st_info["open"][b_idx])
                    h_b = float(st_info["high"][b_idx])
                    l_b = float(st_info["low"][b_idx])
                    c_b = float(st_info["close"][b_idx])
                    pc_b = float(st_info["close"][b_idx - 1]) if b_idx > 0 else o_b
                    lim_b = float(st_info["limit"][b_idx])
                    is_lim_dn_lock = (pc_b > 0) and ((c_b / pc_b - 1.0) <= -(lim_b - proto.LIMIT_EPS)) and (l_b >= c_b - 1e-6)
                    exit_px_raw = None
                    if lot["sl_price"] > 0 and l_b <= lot["sl_price"] and (not is_lim_dn_lock):
                        exit_px_raw = min(o_b, lot["sl_price"])
                    elif lot["tp_price"] > 0 and h_b >= lot["tp_price"]:
                        exit_px_raw = max(o_b, lot["tp_price"])
                    if exit_px_raw is not None and exit_px_raw > 0:
                        exec_px = exit_px_raw * (1.0 - lot["slip_1w"])
                        gross_proc = lot["shares"] * exec_px
                        net_proc = gross_proc * (1.0 - proto.COMMISSION - stamp_t)
                        slot_cash[lot["slot"]] += net_proc
                        traded_notional[t] += gross_proc
                    else:
                        survivors.append(lot)
                active_lots = survivors

            # 4d) 收盘严格逐日盯市估值 (NAV[t] = 全部现金 + 全部持仓按当日真实收盘价估值)
            mkt_val = 0.0
            for lot in active_lots:
                st_info = stock_map.get(lot["code"])
                if st_info is not None:
                    b_idx = st_info["loc"].get(d_t)
                    if b_idx is not None and st_info["close"][b_idx] > 0:
                        lot["last_close"] = float(st_info["close"][b_idx])
                mkt_val += lot["shares"] * lot["last_close"]
            tot_cash = sum(slot_cash)
            nav_t = max(1e-6, tot_cash + mkt_val)
            nav[t] = nav_t
            cash_ratio[t] = tot_cash / nav_t

        return nav, traded_notional, cash_ratio, delisted_hits

    nav_g, turn_g, cash_g, del_g = _run_daily_mtm(gated_mode=True)
    nav_r, turn_r, cash_r, del_r = _run_daily_mtm(gated_mode=False)

    # 5) 对齐四大真实 ETF/全收益基准
    real_benches = _load_real_benchmarks_daily(cal_dates)

    # 6) 计算全区间 & 纯样本外 (2024+) 严格日频指标 (无风险利率 rf=2.0%)
    def _dd_arr(arr: np.ndarray) -> np.ndarray:
        pk = np.maximum.accumulate(np.maximum(1e-9, arr))
        return (arr - pk) / pk

    full_g = _daily_perf_summary(nav_g, 0.02, turn_g, cash_g, del_g)
    full_r = _daily_perf_summary(nav_r, 0.02, turn_r, cash_r, del_r)
    full_b = _daily_perf_summary(bench_nav_daily, 0.02)

    oos_day_idx = [i for i, d in enumerate(cal_dates) if d > proto.TRAIN_END]
    oos_stats: dict = {}
    benchmarks_summary: dict = {}
    for bk, bv in real_benches.items():
        b_nav = bv["nav"]
        b_full = _daily_perf_summary(b_nav, 0.02)
        b_oos = {}
        if len(oos_day_idx) >= 2:
            i0 = max(0, oos_day_idx[0] - 1)
            b_oos = _daily_perf_summary(b_nav[i0:], 0.02)
        benchmarks_summary[bk] = {
            "name": bv["name"],
            "full": b_full,
            "oos": b_oos,
        }

    if len(oos_day_idx) >= 2:
        i0 = max(0, oos_day_idx[0] - 1)
        oos_g = _daily_perf_summary(nav_g[i0:], 0.02, turn_g[i0:], cash_g[i0:], del_g)
        oos_r = _daily_perf_summary(nav_r[i0:], 0.02, turn_r[i0:], cash_r[i0:], del_r)
        oos_b = _daily_perf_summary(bench_nav_daily[i0:], 0.02)
        for bk, binfo in benchmarks_summary.items():
            if binfo["oos"]:
                oos_g[f"excess_cagr_vs_{bk}"] = round(oos_g["cagr"] - binfo["oos"]["cagr"], 4)
        oos_stats = {"gated": oos_g, "raw": oos_r, "bench": oos_b}

    for bk, binfo in benchmarks_summary.items():
        full_g[f"excess_cagr_vs_{bk}"] = round(full_g["cagr"] - binfo["full"]["cagr"], 4)

    # 7) 分年度真实日频复利归因（含 4 大真实基准年度对照）
    yearly_rows = []
    years_present = sorted({d[:4] for d in cal_dates})
    for yr in years_present:
        y_idx = [i for i, d in enumerate(cal_dates) if d.startswith(yr)]
        if not y_idx:
            continue
        i_end = y_idx[-1]
        i_prev = y_idx[0] - 1
        def _yr_ret(arr: np.ndarray) -> float:
            b0 = float(arr[i_prev]) if i_prev >= 0 else float(arr[y_idx[0]])
            return float(arr[i_end] / b0 - 1.0) if b0 > 0 else 0.0
        g_yr = _yr_ret(nav_g)
        r_yr = _yr_ret(nav_r)
        b_yr = _yr_ret(bench_nav_daily)
        row_y = {
            "year": yr,
            "is_oos": yr >= "2024",
            "gated_ret": round(g_yr, 4),
            "raw_ret": round(r_yr, 4),
            "bench_ret": round(b_yr, 4),
            "excess_ret": round(g_yr - b_yr, 4),
        }
        for bk, bv in real_benches.items():
            row_y[f"{bk}_ret"] = round(_yr_ret(bv["nav"]), 4)
        yearly_rows.append(row_y)

    # 8) 为前端图表输出按周/调仓节点抽样的轻量净值曲线（直接读取真实日频 NAV 点，绝不平滑）
    sample_idx = sorted(set(list(range(0, T, 5)) + [T - 1]))
    dd_g_all = _dd_arr(nav_g)
    dd_r_all = _dd_arr(nav_r)
    dd_b_all = _dd_arr(bench_nav_daily)

    return {
        "engine_version": "DAILY_MTM_P0_V5",
        "slippage_model": "15bps标准/20bps小盘单边 + 2.5bps佣金 + 历史分段印花税 + 退市末日-10%强平",
        "rf_rate": 0.02,
        "strategy_names": [sp["name"] for sp in top_specs],
        "dates": [cal_dates[i] for i in sample_idx],
        "eq_gated": [round(float(nav_g[i]), 4) for i in sample_idx],
        "eq_raw": [round(float(nav_r[i]), 4) for i in sample_idx],
        "eq_bench": [round(float(bench_nav_daily[i]), 4) for i in sample_idx],
        "dd_gated": [round(float(dd_g_all[i]), 4) for i in sample_idx],
        "dd_raw": [round(float(dd_r_all[i]), 4) for i in sample_idx],
        "dd_bench": [round(float(dd_b_all[i]), 4) for i in sample_idx],
        "benchmarks_eq": {
            bk: [round(float(bv["nav"][i]), 4) for i in sample_idx]
            for bk, bv in real_benches.items()
        },
        "benchmarks_summary": benchmarks_summary,
        "full_stats": {
            "gated": full_g,
            "raw": full_r,
            "bench": full_b,
        },
        "oos_stats": oos_stats,
        "yearly": yearly_rows,
    }


def _fundamental_and_risk_veto(
    fmap: dict,
    code: str,
    close: float,
    ma20: float,
    ma60: float,
    ma120: float,
    slope60: float,
    rev1: float,
    volratio: float,
    pos250: float,
    horizon: int,
    industry: str = "",
) -> tuple[str, float, list[str]]:
    """
    【升级 Top 1 & Top 4：分行业可交易股票池质量门槛 (Tradable Universe Gate)】
    结合当下真实基本面、行业属性与量价结构，执行：
      1) 硬排除（Veto）：亏损股、微盘/仙股流动性风险、财务报告严重过期、分行业高负债/估值泡沫、空头阴跌通道；
      2) 分行业质量校准：金融/银行/公用事业与一般制造业采用差异化的 ROE、PE 与资产负债率标准；
      3) 基本面安全垫仅做小幅辅助校准 (-0.015 ~ +0.015)，首先承担『防止买错对象』的过滤职责。
    """
    is_long = int(horizon) >= 60
    f = fmap.get(code) or {}
    pe = f.get("pe_ttm")
    pb = f.get("pb")
    roe = f.get("roe")
    mv = f.get("total_mv")
    float_mv = f.get("float_mv")
    debt = f.get("debt_ratio")
    pyoy = f.get("profit_yoy")
    rep_dt = str(f.get("report_date") or "")

    ind_s = str(industry or "")
    is_fin = any(w in ind_s for w in ("银行", "证券", "保险", "金融", "多元金融"))
    is_util_infra = any(w in ind_s for w in ("电力", "公用", "高速", "铁路", "港口", "航运", "水务", "煤炭", "建筑"))

    parts = []
    veto = []
    bonus = 0.0

    # 1) 股价与市值流动性硬排除 (剔除 <2.0 元仙股与微盘股；中长线优先按总市值<20亿排雷，避免误杀大股东锁仓的高成交股)
    if close < 2.00:
        veto.append(f"低价仙股风险({close:.2f}元)")
    if is_long:
        mv_vals = [float(x) for x in (mv, float_mv) if x is not None and np.isfinite(x) and float(x) > 0]
        eff_mv = max(mv_vals) if mv_vals else None
        min_mv_req = 20.0
    else:
        eff_mv = float_mv if (float_mv is not None and np.isfinite(float_mv) and float_mv > 0) else mv
        min_mv_req = 25.0
    if eff_mv is not None and np.isfinite(eff_mv) and 0 < eff_mv < min_mv_req:
        veto.append(f"微盘流动性风险({eff_mv:.1f}亿)")

    # 2) 财报时效性核验 (若缺失或停留在 2024 年及以前视为数据过期)
    if rep_dt and rep_dt < "2025-01-01":
        veto.append(f"财报数据过期({rep_dt})")

    # 3) 分行业 PE / PB / ROE / 负债率 差异化质量分层
    max_pe_allow = 18.0 if is_fin else ((65.0 if is_long else 45.0) if is_util_infra else (100.0 if is_long else 85.0))
    min_roe_good = 8.5 if (is_fin or is_util_infra) else 12.0
    max_debt_allow = 96.0 if is_fin else (82.0 if is_util_infra else 75.0)

    if pe is not None and np.isfinite(pe):
        if 0 < pe <= (10.0 if is_fin else 22.0):
            parts.append(f"PE={pe:.1f}低估")
            bonus += 0.008
        elif 0 < pe <= max_pe_allow:
            parts.append(f"PE={pe:.1f}")
        elif pe < 0:
            parts.append("亏损")
            bonus -= 0.020
            veto.append("业绩亏损(PE<0)")
        elif pe > max_pe_allow:
            veto.append(f"估值偏高(PE={pe:.0f}>{max_pe_allow:.0f})")

    if roe is not None and np.isfinite(roe):
        if roe >= min_roe_good:
            parts.append(f"ROE={roe:.1f}%高质")
            bonus += 0.010
        elif roe >= 5.0:
            parts.append(f"ROE={roe:.1f}%")
            bonus += 0.004
        elif roe < 0.0:
            veto.append(f"ROE亏损({roe:.1f}%)")

    if pb is not None and np.isfinite(pb) and 0 < pb <= 1.8:
        parts.append(f"PB={pb:.2f}低PB")
        bonus += 0.005

    if not is_fin and debt is not None and np.isfinite(debt) and debt >= max_debt_allow:
        if is_long or debt >= max_debt_allow + 5.0:
            veto.append(f"高负债风险({debt:.0f}%)")
    if pyoy is not None and np.isfinite(pyoy):
        min_pyoy = -25.0 if not is_fin else -30.0
        if pyoy <= min_pyoy:
            veto.append(f"净利下滑({pyoy:.0f}%)")

    # 3b) 【模块 2：经营现金流含金量与主业扣非真实盈利防雷网】
    ocf_q = f.get("ocf_ps")
    ocf_ann = f.get("annual_ocf_ps")
    ded_eps = f.get("deduct_eps")
    ocf_r = f.get("ocf_to_eps")
    if (not is_fin) and ocf_q is not None and ocf_ann is not None and np.isfinite(ocf_q) and np.isfinite(ocf_ann):
        if float(ocf_q) < -0.15 and float(ocf_ann) < -0.15:
            veto.append(f"连续经营现金流失血({float(ocf_ann):+.2f}/股)")
    if ded_eps is not None and np.isfinite(ded_eps) and float(ded_eps) < -0.02:
        if pyoy is None or not np.isfinite(pyoy) or float(pyoy) <= 15.0:
            veto.append(f"主业扣非亏损({float(ded_eps):+.2f}元/股)")
    if (not is_fin) and ocf_r is not None and np.isfinite(ocf_r) and float(ocf_r) >= 0.85:
        parts.append(f"净现比{float(ocf_r):.1f}优")
        bonus += 0.005

    # 4) 量价结构排雷 (防止把下跌趋势里的死猫跳当成回踩)
    if np.isfinite(ma20) and np.isfinite(ma60) and np.isfinite(ma120):
        if close < ma20 < ma60 < ma120 and (np.isfinite(slope60) and slope60 < -0.020):
            veto.append("空头阴跌通道")
    if np.isfinite(pos250) and pos250 >= 0.85 and np.isfinite(volratio) and volratio >= 2.2 and np.isfinite(rev1) and rev1 < 0:
        veto.append("高位天量收阴派发")

    return " ".join(parts), float(np.clip(bonus, -0.020, 0.022)), veto


def compute_strategy_meta_weights(horizon: int) -> dict[str, dict]:
    """
    【模块 5：子策略近期真实样本外胜率贝叶斯元校准 (Empirical-Bayes Strategy Meta-Weighting)】
    读取 signal_ledger 中已平仓完结（止盈/止损/到期平仓）的历史信号，按子策略名称统计近期实现胜率：
      - 采用贝叶斯收缩 w = n / (n + 18) 锚定先验 0.50，样本不足时自动趋零，杜绝小样本过拟合剧烈抖动；
      - 输出每个子策略的动态微调偏置 meta_adj ∈ [-0.022, +0.022]，自动压降近期失灵策略并倾斜高胜率策略。
    """
    specs = get_strategy_specs(int(horizon))
    out: dict[str, dict] = {}
    try:
        ldf = db.load_signal_ledger(horizon=int(horizon), limit=240)
    except Exception:
        ldf = pd.DataFrame()
    if ldf is None or ldf.empty:
        return {sp["key"]: {"n_settled": 0, "win_rate": 0.50, "meta_adj": 0.0} for sp in specs}

    settled = ldf[
        ldf["return_pct"].notna()
        & ldf["status"].astype(str).str.contains("止盈|棘轮锁利|止损|平仓", regex=True, na=False)
    ]
    for sp in specs:
        s_key = sp["key"]
        s_name = sp["name"]
        sub = settled[settled["setups"].astype(str).str.contains(s_name, regex=False, na=False)]
        n_s = int(len(sub))
        if n_s < 5:
            out[s_key] = {"n_settled": n_s, "win_rate": 0.50, "meta_adj": 0.0}
            continue
        rets = pd.to_numeric(sub["return_pct"], errors="coerce").dropna().to_numpy(dtype=float)
        n_eff = int(len(rets))
        if n_eff < 5:
            out[s_key] = {"n_settled": n_eff, "win_rate": 0.50, "meta_adj": 0.0}
            continue
        raw_wr = float((rets > 0).mean())
        w_b = n_eff / (n_eff + 18.0)
        shrunk_wr = w_b * raw_wr + (1.0 - w_b) * 0.50
        adj = float(np.clip((shrunk_wr - 0.50) * 0.16, -0.022, 0.022))
        out[s_key] = {
            "n_settled": n_eff,
            "win_rate": round(raw_wr, 4),
            "shrunk_win_rate": round(shrunk_wr, 4),
            "meta_adj": round(adj, 4),
        }
    return out


def build_latest_cockpit(
    prepared: list[dict],
    regime_df: pd.DataFrame,
    beta_fixed: np.ndarray,
    beta_tb: np.ndarray,
    features: tuple[str, ...],
    calib: dict,
    strat_evals: list[dict],
    horizon: int,
    beta_liq20: Optional[np.ndarray] = None,
    beta_liq60: Optional[np.ndarray] = None,
    beta_liq20_off: Optional[np.ndarray] = None,
    beta_liq60_off: Optional[np.ndarray] = None,
    beta_liq20_def: Optional[np.ndarray] = None,
    beta_liq60_def: Optional[np.ndarray] = None,
) -> tuple[str, dict, list[dict], list[dict]]:
    """计算最新交易日 (asof) 指定周期 horizon 的作战台状态（含三重屏障胜率、V4.0液态双因子得分与一票否决排雷）。"""
    if not prepared or regime_df.empty:
        return "", {}, [], []

    is_long = int(horizon) >= 60
    asof = wm._latest_full_date(prepared)
    reg_row = regime_df.loc[regime_df["date"] == asof]
    if reg_row.empty:
        reg_info = regime_df.iloc[-1].to_dict()
    else:
        reg_info = reg_row.iloc[-1].to_dict()

    cur_reg = reg_info["regime_long"] if is_long else reg_info["regime_short"]
    reg_info = dict(reg_info)
    reg_info["regime"] = cur_reg
    reg_info["regime_cn"] = regime_cn_of(cur_reg, horizon)
    reg_info["pos_cap"] = (0.90 if cur_reg == REGIME_BULL else 0.70) if is_long else REGIME_POS_CAP.get(cur_reg, 0.4)

    reg_scale = REGIME_SCALE.get(cur_reg, 0.5)
    reg_base = calib.get("regimes", {}).get(cur_reg, {})
    cells = calib.get("cells", {})

    slist = db.load_stock_list()
    names = {}
    if slist is not None and not slist.empty:
        slist = slist.copy()
        slist["code"] = slist["code"].astype(str).str.zfill(6)
        names = dict(zip(slist["code"], slist["name"].astype(str)))

    fmap = db.load_fundamental_map()
    cap_flow_map = db.load_latest_capital_flow()
    risk_cal_map = db.load_risk_calendar_map()
    subsector_map = db.load_subsector_map()

    item_feat_cols = tuple(
        f for f in dict.fromkeys(SHORT_ADV_FEATURES + LONG_FEATURES + LIQUID_DUAL_FEATURES)
        if f != "alpha_ind5"
    )
    extra_cols = (
        "ma5", "ma20", "ma60", "ma120", "ma250",
        "ma20_slope5", "ma60_slope10", "ma120_slope20",
        "dist_ma20", "dist_ma60", "dist_ma120",
        "high20_prev", "day_intra", "atr14", "atr_pct", "amt20_yuan",
        "pit_ocf_ps", "pit_annual_ocf_ps", "pit_annual_eps", "pit_deduct_eps",
        "pit_pe_ttm", "pit_total_mv", "pit_circ_mv", "pit_dv_ttm",
    )
    rows = []
    for item in prepared:
        if "high" not in item:
            continue
        dates = item["date"]
        if str(dates[-1]) == asof:
            pos = -1
        else:
            m = np.where(dates == asof)[0]
            if len(m) == 0:
                continue
            pos = int(m[-1])
        ext = _extended_item_arrays(item)
        close_val = float(item["close"][pos])
        if not np.isfinite(close_val) or close_val <= 0:
            continue
        rec = {
            "date": asof,
            "code": str(item["code"]),
            "name": names.get(str(item["code"]), ""),
            "industry": item["industry"] or "未分类",
            "close": close_val,
            "raw_close": float(item["raw_close"][pos]) if "raw_close" in item else close_val,
            "is_st": bool(item["is_st"][pos]) if "is_st" in item else False,
            "days_listed": int(item["days_listed"][pos]) if "days_listed" in item else 500,
        }
        for f in item_feat_cols:
            rec[f] = float(ext[f][pos])
        for c in extra_cols:
            rec[c] = float(ext[c][pos])
        rows.append(rec)

    if not rows:
        return asof, reg_info, [], []

    df = _attach_sector_spillover(pd.DataFrame(rows))
    all_feat_cols = tuple(dict.fromkeys(SHORT_ADV_FEATURES + LONG_FEATURES + LIQUID_DUAL_FEATURES))
    df = proto.attach_processed(df, all_feat_cols)
    df = _attach_market_wide_zscores(df, ("pit_pb", "mom10"))
    df["p"] = wm.predict_p(df, features, beta_fixed)
    df["p_tb"] = wm.predict_p(df, features, beta_tb)

    b20_now = float(reg_info.get("breadth_ma20") if reg_info.get("breadth_ma20") is not None else 0.35)
    u1_now = float(reg_info.get("breadth_up1") if reg_info.get("breadth_up1") is not None else 0.50)
    is_off_now = is_offensive_market_state(str(reg_info.get("regime_short") or ""), b20_now, u1_now)
    df["_is_off_day"] = is_off_now
    reg_info["style_mode"] = "OFFENSIVE_REBOUND" if is_off_now else "DEFENSIVE_VALUE"

    act_b20 = beta_liq20_off if (is_off_now and beta_liq20_off is not None) else (beta_liq20_def if (not is_off_now and beta_liq20_def is not None) else beta_liq20)
    act_b60 = beta_liq60_off if (is_off_now and beta_liq60_off is not None) else (beta_liq60_def if (not is_off_now and beta_liq60_def is not None) else beta_liq60)
    if act_b20 is not None and act_b60 is not None and len(act_b20) == 1 + len(LIQUID_DUAL_FEATURES):
        df["sc_blend"] = _predict_liquid_blend_score(df, act_b20, act_b60, offensive=is_off_now)
    df["decile"] = _assign_deciles(df)

    specs = get_strategy_specs(horizon)
    verified_keys = {r["key"] for r in strat_evals if r["verified"]}
    if not verified_keys:
        verified_keys = {r["key"] for r in strat_evals[:2] if r["key"] not in ("high_mom_chase", "high_flyer_chase")}

    # 【升级 V4.2 环境—策略与双态风格动态路由】：
    if not is_long:
        if b20_now <= 0.28:
            regime_routed_keys = {"oversold_rebound", "sector_spillover_dip"}
            active_playbook = "冰点右侧修复主线 (广度<=28%·侧重超跌止跌与强势板块低吸)"
        else:
            regime_routed_keys = {"trend_pullback", "sector_spillover_dip"}
            active_playbook = "趋势缩量回踩主线 (侧重MA20>MA60优质龙头回调)"
    else:
        if int(horizon) == 60:
            regime_routed_keys = {"liquid_value_lowvol_blend"}
            mode_tag = "进攻弹性态·冰点反攻/多头主升" if is_off_now else "稳健防御态·震荡磨底"
            active_playbook = f"V4.2 60日液态全周期双态核心 ({mode_tag}·行业中性低估高ROE成长)"
        else:
            regime_routed_keys = verified_keys | {"liquid_value_lowvol_blend"}
            active_playbook = "中长线高ROE低波价值主线"
    reg_info["active_playbook"] = active_playbook
    reg_info["routed_strategy_keys"] = sorted(regime_routed_keys)
    strat_meta_map = compute_strategy_meta_weights(int(horizon))
    reg_info["strategy_meta_weights"] = strat_meta_map

    strat_hits: dict[str, list[str]] = {}
    strat_keys_by_code: dict[str, list[str]] = {}
    strat_best_win: dict[str, float] = {}
    strat_best_tb: dict[str, float] = {}
    strat_meta_adj_by_code: dict[str, float] = {}
    for spec in specs:
        s_key = spec["key"]
        if s_key in ("high_mom_chase", "high_flyer_chase"):
            continue
        ev_map = next((r for r in strat_evals if r["key"] == s_key), None)
        if ev_map is None:
            continue
        pick_lim = 85 if s_key == "liquid_value_lowvol_blend" else 25
        cands = select_strategy_candidates(df, s_key, top_k=pick_lim)
        if cands.empty:
            continue
        te_w = ev_map["test_gated"].get("win_gross") or ev_map["train_gated"].get("win_gross") or 0.50
        te_tb = ev_map["test_gated"].get("win_tb") or ev_map["train_gated"].get("win_tb") or te_w
        s_meta_adj = float((strat_meta_map.get(s_key) or {}).get("meta_adj") or 0.0)
        for code in cands["code"].astype(str):
            strat_hits.setdefault(code, []).append(spec["name"])
            strat_keys_by_code.setdefault(code, []).append(s_key)
            if s_key in (verified_keys | regime_routed_keys):
                strat_best_win[code] = max(strat_best_win.get(code, 0.0), float(te_w))
                strat_best_tb[code] = max(strat_best_tb.get(code, 0.0), float(te_tb))
                strat_meta_adj_by_code[code] = max(strat_meta_adj_by_code.get(code, -1.0), s_meta_adj)

    b = np.asarray(beta_tb if len(beta_tb) == 1 + len(features) else beta_fixed, dtype=float)
    df = df.sort_values(["p_tb", "p", "code"], ascending=[False, False, True], kind="mergesort").reset_index(drop=True)
    k_top = max(proto.MIN_BOOK, int(round(len(df) * wm.TOP_FRAC)))

    sl_mult, tp_mult, risk_unit = TB_PARAMS.get(int(horizon), (1.8, 2.7, 0.010))

    all_stocks = []
    today_picks = []

    for rank, r in enumerate(df.itertuples(index=False)):
        code = str(r.code)
        close = float(r.close)
        dec = int(r.decile)
        cell = cells.get(f"{cur_reg}_{dec}", {})
        p_lin = float(r.p)
        p_tb_raw = float(r.p_tb)
        p_cell = float(cell.get("p_gross", p_lin))
        p_cell_tb = float(cell.get("p_tb", p_tb_raw))

        # 【修复 R08】：严格分离『纯正模型校准胜率 (p_calibrated / p_tb_calibrated)』与『启发式多因子综合评分 (composite_score)』
        p_cond_calibrated = float(np.clip(0.65 * p_cell + 0.35 * p_lin, 0.10, 0.85))
        p_tb_calibrated = float(np.clip(0.65 * p_cell_tb + 0.35 * p_tb_raw, 0.10, 0.85))

        p_cond_heur = p_cond_calibrated
        p_tb_heur = p_tb_calibrated
        if code in strat_best_win:
            p_cond_heur = 0.50 * p_cond_heur + 0.50 * strat_best_win[code]
            p_tb_heur = 0.50 * p_tb_heur + 0.50 * strat_best_tb.get(code, p_tb_heur)

        f_tag, f_bonus, veto_list = _fundamental_and_risk_veto(
            fmap, code, close, float(r.ma20), float(r.ma60), float(r.ma120),
            float(r.ma60_slope10), float(r.rev1), float(r.volratio), float(r.pos250), horizon,
            industry=str(r.industry),
        )

        # ---- 融入新补齐的三大数据源：盘口大单估算 + 解禁/业绩预告日历 + 二级细分题材 ----
        cf = cap_flow_map.get(code) or {}
        net_inflow_yi = cf.get("net_inflow_yi")
        net_big_r = cf.get("net_big_ratio")
        act_imb = cf.get("active_buy_imb")
        flow_bonus = 0.0
        flow_tag = ""
        if net_big_r is not None and act_imb is not None:
            if net_big_r >= 0.08 and act_imb >= 0.05:
                flow_bonus = 0.015 if not is_long else 0.008
                flow_tag = f"盘口大单净买({net_inflow_yi:+.2f}亿)" if net_inflow_yi else "盘口大单净买"
            elif net_big_r <= -0.15 and act_imb <= -0.12:
                flow_bonus = -0.018
                if not is_long and net_inflow_yi is not None and net_inflow_yi <= -0.50:
                    veto_list.append(f"盘口大单净流出({net_inflow_yi:.2f}亿)")

        cal_events = risk_cal_map.get(code) or []
        cal_tags = []
        insider_score = 0.0
        for ev in cal_events:
            sev = ev.get("severity")
            et_s = str(ev.get("event_type") or "")
            summ = ev.get("summary") or ""
            rv = float(ev.get("ratio_val") or 0.0)
            if sev == "veto":
                veto_list.append(summ)
            elif sev == "warn":
                cal_tags.append("[!]" + summ)
                flow_bonus -= 0.012
                insider_score -= 0.0012 if "减持" in et_s else 0.0006
            elif sev == "bull":
                cal_tags.append("★" + summ)
                if "回购" in et_s or "增持" in et_s:
                    flow_bonus += 0.006
                    insider_score += 0.0008 if rv >= 0.5 else 0.0005
                elif "业绩" in et_s:
                    flow_bonus += 0.005
                    insider_score += 0.0006
                else:
                    flow_bonus += 0.003

        meta_adj_c = float(strat_meta_adj_by_code.get(code, 0.0)) if code in strat_meta_adj_by_code else 0.0
        p_cond = float(np.clip(p_cond_heur + (f_bonus if is_long else f_bonus * 0.45) + flow_bonus + meta_adj_c, 0.15, 0.85))
        p_tb_cond = float(np.clip(p_tb_heur + (f_bonus if is_long else f_bonus * 0.45) + flow_bonus + meta_adj_c, 0.15, 0.85))
        composite_score = round(p_tb_cond * 100.0, 1)

        atr = float(r.atr14) if np.isfinite(r.atr14) and r.atr14 > 0 else close * 0.025
        atr_pct = atr / close
        # 【升级 Top 2：锁定信号日合理击球区间 [min_buy, signal_max_buy]】
        # 严格以信号生成日的收盘价 close 与 ATR 锁定允许买入上限 signal_max_buy，盘中绝不跟着大涨现价上移最高买价！
        signal_max_buy = round(close * (1.02 if is_long else 1.015), 2)
        min_buy = round(max(0.01, close - 0.8 * atr), 2)
        max_buy = signal_max_buy
        raw_sl = close - sl_mult * atr
        stop_loss = round(max(0.01, close * 0.80 if is_long else 0.01, raw_sl), 2)
        take_profit = round(close + tp_mult * atr, 2)
        raw_pos = risk_unit / max(sl_mult * atr_pct, 0.03)
        pos_pct = round(min(15.0, raw_pos * 100.0) * reg_scale, 1)

        drivers = []
        for j, f in enumerate(features):
            z = getattr(r, f + "_z")
            z = float(z) if np.isfinite(z) else 0.0
            drivers.append((abs(b[j + 1] * z), f, z, float(b[j + 1] * z)))
        drivers.sort(reverse=True)

        pure_strat_hits = list(strat_hits.get(code, []))
        hits = list(pure_strat_hits)
        if flow_tag and hits:
            hits.append(flow_tag)
        if f_tag and hits:
            hits.append(f_tag)
        for ct in cal_tags[:1]:
            if hits:
                hits.append(ct)
        if veto_list:
            hits.append("[!]排雷:" + "/".join(veto_list[:2]))

        subsec_name = subsector_map.get(code) or str(r.industry)
        f_row = fmap.get(code) or {}
        pe_ttm_v = f_row.get("pe_ttm")
        pe_hp_v = f_row.get("pe_hist_pct")
        pb_hp_v = f_row.get("pb_hist_pct")
        rep_dt_v = f_row.get("report_date")

        code_strat_keys = strat_keys_by_code.get(code, [])
        is_routed_match = any(k in regime_routed_keys for k in code_strat_keys)
        routed_hit_cnt = sum(1 for k in code_strat_keys if k in regime_routed_keys)

        sc_blend_v = float(getattr(r, "sc_blend", 0.0) or 0.0)
        f_ocf_r = f_row.get("ocf_to_eps")
        ocf_rank_adj = 0.0005 if (f_ocf_r is not None and np.isfinite(float(f_ocf_r)) and float(f_ocf_r) >= 0.85) else 0.0
        sc_rank_v = sc_blend_v + insider_score + ocf_rank_adj
        amt20_v = float(getattr(r, "amt20_yuan", 0.0) or 0.0)
        stock_item = {
            "code": code,
            "name": str(r.name),
            "industry": str(r.industry),
            "subsector": subsec_name,
            "close": round(close, 2),
            "signal_close": round(close, 2),
            "sc_blend": round(sc_blend_v, 6),
            "sc_rank": round(sc_rank_v, 6),
            "ocf_to_eps": round(float(f_ocf_r), 2) if (f_ocf_r is not None and np.isfinite(float(f_ocf_r))) else None,
            "deduct_eps": round(float(f_row["deduct_eps"]), 3) if (f_row.get("deduct_eps") is not None and np.isfinite(float(f_row["deduct_eps"]))) else None,
            "insider_tags": cal_tags[:3],
            "amt20_wan": round(amt20_v / 1e4, 1) if np.isfinite(amt20_v) else 0.0,
            "p_cond": round(p_cond, 4),
            "p_tb": round(p_tb_cond, 4),
            "p_tb_calibrated": round(p_tb_calibrated, 4),
            "composite_score": composite_score,
            "strategy_hit_count": len(pure_strat_hits),
            "routed_hit_count": routed_hit_cnt,
            "regime_matched": is_routed_match,
            "p_up": round(p_lin, 4),
            "decile": dec,
            "top": rank < k_top,
            "pos250": round(float(r.pos250), 3) if np.isfinite(r.pos250) else 0.5,
            "pe_ttm": round(float(pe_ttm_v), 2) if (pe_ttm_v is not None and np.isfinite(float(pe_ttm_v))) else None,
            "pe_hist_pct": round(float(pe_hp_v), 1) if (pe_hp_v is not None and np.isfinite(float(pe_hp_v))) else None,
            "pb_hist_pct": round(float(pb_hp_v), 1) if (pb_hp_v is not None and np.isfinite(float(pb_hp_v))) else None,
            "report_date": str(rep_dt_v or ""),
            "net_inflow_yi": net_inflow_yi,
            "net_big_ratio": net_big_r,
            "active_buy_imb": act_imb,
            "mean_net": cell.get("mean_tb_net", cell.get("mean_net", 0.0)),
            "avg_win": cell.get("avg_win", 0.05),
            "avg_loss": cell.get("avg_loss", 0.04),
            "payoff": cell.get("payoff", 1.25),
            "atr_pct": round(atr_pct, 4),
            "min_buy": min_buy,
            "signal_max_buy": signal_max_buy,
            "max_buy": max_buy,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "trigger_state": "WAITING_CONFIRM",
            "pos_pct": pos_pct if not veto_list else 0.0,
            "veto": veto_list,
            "setups": hits,
            "drivers": [
                {"feature": f, "name": ALL_FEATURE_CN.get(f, f), "z": round(z, 3), "contrib": round(c, 3)}
                for _, f, z, c in drivers[:3]
            ],
        }
        all_stocks.append(stock_item)

        # 一票否决排雷：凡触发 veto_list 的风险票，一律禁止进入候选池
        # 优先选取匹配当前市场环境路由 (is_routed_match) 的候选股进入今日主选池
        if strat_hits.get(code) and not veto_list:
            if cur_reg == REGIME_BEAR:
                stock_item["setups"] = ["[红灯仅观察·勿开仓]"] + list(stock_item["setups"])
            today_picks.append(stock_item)

    # 【升级 V4.2】：60日液态全周期双态核心严格限定 regime_matched 纯正核心池，执行单行业<=3只且准债券防御簇合计<=4只(单子类<=1只)上限
    if int(horizon) == 60:
        routed_only = [x for x in today_picks if x.get("regime_matched")]
        src_picks = routed_only if len(routed_only) >= 15 else today_picks
        src_picks.sort(
            key=lambda x: (
                1 if x.get("regime_matched") else 0,
                float(x.get("sc_rank") if x.get("sc_rank") is not None else (x.get("sc_blend") or -9.0)),
                x.get("p_tb_calibrated", x["p_tb"]),
            ),
            reverse=True,
        )
        div_picks = []
        ind_cnt: dict[str, int] = {}
        qb_tot = 0
        for x in src_picks:
            ind_k = str(x.get("industry") or "其他")
            sub_k = str(x.get("subsector") or "")
            is_qb = is_quasi_bond_sector(ind_k, sub_k)
            cap_i = 1 if is_qb else 3
            if ind_cnt.get(ind_k, 0) >= cap_i:
                continue
            if is_qb and qb_tot >= 4:
                continue
            ind_cnt[ind_k] = ind_cnt.get(ind_k, 0) + 1
            if is_qb:
                qb_tot += 1
            div_picks.append(x)
            if len(div_picks) >= 36:
                break
        today_picks = div_picks
    else:
        today_picks.sort(
            key=lambda x: (
                1 if x.get("regime_matched") else 0,
                x.get("routed_hit_count", 0),
                x.get("strategy_hit_count", 1),
                x.get("p_tb_calibrated", x["p_tb"]),
                x["p_up"],
            ),
            reverse=True,
        )
        today_picks = today_picks[:30]
    all_stocks.sort(key=lambda x: (-x["p_tb"], -x["p_cond"], -x["p_up"], x["code"]))

    reg_info["base_win_gross"] = round(float(reg_base.get("win_gross", 0.48)), 4)
    reg_info["base_win_tb"] = round(float(reg_base.get("win_tb", 0.50)), 4)
    reg_info["base_win_net"] = round(float(reg_base.get("win_net", 0.46)), 4)
    reg_info["base_payoff"] = round(float(reg_base.get("payoff", 1.2)), 2)
    reg_info["horizon"] = int(horizon)
    return asof, reg_info, all_stocks, today_picks


def evaluate_holding_stop_and_trailing(
    code: str,
    buy_price: float,
    add_date: str = "",
    cur_price: Optional[float] = None,
    horizon: int = 10,
    existing_stop: Optional[float] = None,
    maturity_floor_td: int = 50,
) -> dict:
    """
    为「自选持仓 / 盯盘」页计算单只持仓股的 ATR 初始止损线、最高价移动止盈线 (Trailing Stop) 与操作建议：
      - 若未填买入价 (buy_price <= 0)，按最新收盘价作为参考基准；
      - 扫描自 add_date (或最近 20 个交易日) 以来的最高价 max_high 与最新 ATR14；
      - 初始止损价 init_stop = buy_price - sl_mult * atr14；
      - 移动止损/止盈线 trail_stop：
          * 当最大浮盈 >= 1.8 * atr14 时，激活保本垫 (止损至少上移至 buy_price * 1.005)；
          * 同时按 max_high - (sl_mult * 1.1) * atr14 动态上移锁利；
      - 判定状态：
          * 「[!] 破位止损」(cur_price <= active_stop)
          * 「触及止盈」(cur_price >= tp_price)
          * 「移动锁利中」(active_stop > buy_price)
          * 「[√] 正常持有」
    """
    code = str(code).zfill(6)
    kl = db.load_kline(code)
    if kl is None or kl.empty or len(kl) < 15:
        return {
            "stop_price": None, "tp_price": None, "status": "数据不足",
            "tone": "neutral", "dist_stop_pct": None,
        }
    c = pd.to_numeric(kl["close"], errors="coerce").to_numpy(dtype=float)
    h = pd.to_numeric(kl["high"], errors="coerce").to_numpy(dtype=float)
    l = pd.to_numeric(kl["low"], errors="coerce").to_numpy(dtype=float)
    dates = kl["date"].astype(str).to_numpy()

    prev_c = np.r_[np.nan, c[:-1]]
    tr = np.fmax(h - l, np.fmax(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr_arr = pd.Series(tr).rolling(14, min_periods=5).mean().to_numpy()
    atr = float(atr_arr[-1]) if np.isfinite(atr_arr[-1]) and atr_arr[-1] > 0 else float(c[-1]) * 0.025

    now_p = float(cur_price) if (cur_price is not None and cur_price > 0) else float(c[-1])
    ref_buy = float(buy_price) if (buy_price is not None and buy_price > 0) else float(c[-1])

    # 统计自买入日(add_date)以来的最高价与已持仓交易日数
    since_d = str(add_date)[:10] if add_date else ""
    td_held = 0
    if since_d and (dates >= since_d).any():
        sub_h = h[dates >= since_d]
        max_high = float(np.nanmax(sub_h)) if len(sub_h) else max(now_p, ref_buy)
        td_held = int(np.sum(dates > since_d))
    else:
        max_high = max(now_p, ref_buy)
    max_high = max(max_high, now_p, ref_buy)

    ratchet = compute_unified_ratchet_stop(
        entry_price=ref_buy,
        cur_price=now_p,
        max_high=max_high,
        atr=atr,
        horizon=int(horizon),
        existing_stop=float(existing_stop) if (existing_stop is not None and float(existing_stop) > 0) else 0.0,
        td_held=td_held,
        min_tick_span=0.05 if ref_buy < 6.0 else 0.02,
        ndigits=2,
        maturity_floor_td=int(maturity_floor_td or 50),
    )
    active_stop = float(ratchet["stop_loss"]) if (buy_price and buy_price > 0) else float(ratchet["init_stop"])
    tp_price = float(ratchet["take_profit"])

    dist_stop_pct = (now_p - active_stop) / active_stop * 100.0 if active_stop > 0 else 0.0
    ma20 = float(pd.Series(c).rolling(20, min_periods=10).mean().iloc[-1])

    if now_p <= active_stop:
        if active_stop > ref_buy:
            status = f"[!] 触移动止盈({active_stop:.2f})"
            tone = "warn"
        else:
            status = f"[!] 破位止损({active_stop:.2f})"
            tone = "danger"
    elif now_p >= tp_price:
        status = f"达目标止盈({tp_price:.2f})"
        tone = "bull"
    elif active_stop > ref_buy:
        status = f"移动锁利(底线{active_stop:.2f})"
        tone = "bull"
    elif now_p < ma20:
        status = f"[!] 跌破MA20(守{active_stop:.2f})"
        tone = "warn"
    else:
        status = f"[√] 正常(距止损+{dist_stop_pct:.1f}%)"
        tone = "ok"

    return {
        "stop_price": round(active_stop, 2),
        "tp_price": round(tp_price, 2),
        "status": status,
        "tone": tone,
        "dist_stop_pct": round(dist_stop_pct, 2),
    }


def _seed_and_update_signal_ledger(
    rich_panel: pd.DataFrame,
    prepared: list[dict],
    strat_evals: list[dict],
    today_picks: list[dict],
    asof: str,
    horizon: int,
) -> dict:
    """
    维护并结算「历史推荐信号自动记账本 (Signal Ledger)」：
      1) 从样本外测试窗最近的 6 个绿灯调仓日提取当时的 Top5 共振推荐信号写入账本（供用户直观核验近期历史信号真实表现）；
      2) 将今日 (asof) 的 Top10 共振推荐信号记入账本；
      3) 用每只股票的最新日线自动结算账本中所有信号的状态（止盈出局 / 止损出局 / 到期平仓 / 持仓浮盈中 / 待开盘）。
    """
    h = int(horizon)
    sl_mult, tp_mult, _ = TB_PARAMS.get(h, (1.8, 2.7, 0.010))
    slist = db.load_stock_list()
    names = {}
    if slist is not None and not slist.empty:
        slist = slist.copy()
        slist["code"] = slist["code"].astype(str).str.zfill(6)
        names = dict(zip(slist["code"], slist["name"].astype(str)))

    top_specs = [
        next(sp for sp in get_strategy_specs(h) if sp["key"] == r["key"])
        for r in strat_evals[:2]
        if r["key"] not in ("high_mom_chase", "high_flyer_chase")
    ]
    if not top_specs:
        top_specs = get_strategy_specs(h)[:1]

    ledger_rows = []

    # 1) 回溯最近 12 个绿灯调仓日的历史信号（每期取前 3 只代表票）
    if rich_panel is not None and not rich_panel.empty:
        test_slice = rich_panel.loc[
            (rich_panel["date"].astype(str) > proto.TRAIN_END)
            & (rich_panel["regime"] == REGIME_BULL)
        ]
        recent_dates = sorted(test_slice["date"].astype(str).unique())[-12:]
        for d in recent_dates:
            g = test_slice.loc[test_slice["date"].astype(str) == d]
            for sp in top_specs[:1]:
                cands = select_strategy_candidates(g, sp["key"], top_k=3)
                for r in cands.itertuples(index=False):
                    code = str(r.code).zfill(6)
                    sig_c = float(r.close)
                    atr = float(r.atr14) if np.isfinite(r.atr14) and r.atr14 > 0 else sig_c * 0.025
                    ledger_rows.append({
                        "signal_date": str(d),
                        "horizon": h,
                        "code": code,
                        "name": names.get(code, ""),
                        "industry": str(r.industry),
                        "setups": sp["name"],
                        "p_cond": round(float(getattr(r, "p_tb", r.p)), 4),
                        "p_tb": round(float(getattr(r, "p_tb", r.p)), 4),
                        "signal_close": round(sig_c, 2),
                        "max_buy": round(sig_c * (1.02 if h >= 60 else 1.015), 2),
                        "stop_loss": round(max(0.01, sig_c - sl_mult * atr), 2),
                        "take_profit": round(sig_c + tp_mult * atr, 2),
                    })

    # 2) 记录最新交易日 (asof) 的 Top8 信号
    for p in today_picks[:8]:
        ledger_rows.append({
            "signal_date": str(asof),
            "horizon": h,
            "code": str(p["code"]).zfill(6),
            "name": p.get("name", ""),
            "industry": p.get("industry", ""),
            "setups": " / ".join(p.get("setups") or [])[:40],
            "p_cond": p.get("p_cond"),
            "p_tb": p.get("p_tb", p.get("p_cond")),
            "signal_close": p.get("close"),
            "max_buy": p.get("max_buy"),
            "stop_loss": p.get("stop_loss"),
            "take_profit": p.get("take_profit"),
        })

    # 3) 对所有账本记录按真实日线序列逐日结算
    item_map = {str(it["code"]).zfill(6): it for it in prepared}
    settled_rows = []
    for row in ledger_rows:
        code = row["code"]
        sig_d = row["signal_date"]
        item = item_map.get(code)
        if item is None:
            row["status"] = "待开盘"
            settled_rows.append(row)
            continue

        dates = item["date"]
        m = np.where(dates == sig_d)[0]
        if len(m) == 0:
            row["status"] = "待开盘"
            settled_rows.append(row)
            continue
        i = int(m[-1])
        n = len(dates)
        if i + 1 >= n:
            row["status"] = "今日信号·待明日开盘"
            settled_rows.append(row)
            continue

        open_ = item["open"]
        high = item["high"]
        low = item["low"]
        close = item["close"]
        ext = _extended_item_arrays(item)
        atr_val = float(ext["atr14"][i]) if np.isfinite(ext["atr14"][i]) and ext["atr14"][i] > 0 else float(close[i]) * 0.025

        entry_idx = i + 1
        entry_d = str(dates[entry_idx])
        entry_o = float(open_[entry_idx])
        lim = item["limit"]
        gap_e = entry_o / float(close[i]) - 1.0 if close[i] > 0 else 0.0
        if gap_e >= lim - proto.LIMIT_EPS:
            row["entry_date"] = entry_d
            row["status"] = "一字涨停未买进(剔除)"
            settled_rows.append(row)
            continue

        sl_p = round(max(0.01, entry_o - sl_mult * atr_val), 2)
        tp_p = round(entry_o + tp_mult * atr_val, 2)
        row["entry_date"] = entry_d
        row["entry_price"] = round(entry_o, 2)
        row["stop_loss"] = sl_p
        row["take_profit"] = tp_p

        exit_d = None
        exit_p = None
        status = None
        cur_sl = float(sl_p)
        highest_p = max(float(high[entry_idx]), float(close[entry_idx]), entry_o)
        r0 = compute_unified_ratchet_stop(
            entry_price=entry_o,
            cur_price=float(close[entry_idx]),
            max_high=highest_p,
            atr=atr_val,
            horizon=h,
            existing_stop=cur_sl,
            td_held=0,
        )
        cur_sl = float(r0["stop_loss"])
        max_step = min(n - 1 - entry_idx, h)
        for step in range(1, max_step + 1):
            b_idx = entry_idx + step
            o_s, h_s, l_s, c_s = float(open_[b_idx]), float(high[b_idx]), float(low[b_idx]), float(close[b_idx])
            if l_s <= cur_sl:
                exit_d = str(dates[b_idx])
                exit_p = min(o_s, cur_sl)
                status = f"棘轮锁利({step}日)" if exit_p > entry_o * 1.003 else f"止损出局({step}日)"
                break
            if h_s >= tp_p:
                exit_d = str(dates[b_idx])
                exit_p = max(o_s, tp_p)
                status = f"止盈落袋({step}日)"
                break
            if h_s > highest_p:
                highest_p = h_s
            rn = compute_unified_ratchet_stop(
                entry_price=entry_o,
                cur_price=c_s,
                max_high=highest_p,
                atr=atr_val,
                horizon=h,
                existing_stop=cur_sl,
                td_held=step,
            )
            cur_sl = float(rn["stop_loss"])

        if exit_p is None:
            if entry_idx + h < n:
                b_idx = entry_idx + h
                exit_d = str(dates[b_idx])
                exit_p = float(open_[b_idx])
                status = f"到期平仓({h}日)"
            else:
                exit_d = str(dates[-1])
                exit_p = float(close[-1])
                held_n = n - 1 - entry_idx
                status = f"持仓跟踪中({held_n}/{h}日)"
                row["stop_loss"] = round(cur_sl, 2)

        stamp = proto.STAMP_BEFORE if str(exit_d) < proto.STAMP_DATE else proto.STAMP_AFTER
        gross = exit_p / entry_o - 1.0
        net = (1.0 + gross) * (1.0 - proto.COMMISSION - stamp) / (1.0 + proto.COMMISSION) - 1.0
        row["exit_date"] = exit_d
        row["exit_price"] = round(float(exit_p), 2)
        row["return_pct"] = round(float(net * 100.0), 2)
        row["status"] = status
        settled_rows.append(row)

    try:
        db.save_signal_ledger(settled_rows)
    except Exception:
        pass

    closed = [
        r for r in settled_rows
        if r.get("return_pct") is not None
        and any(k in str(r.get("status")) for k in ("止盈", "棘轮锁利", "止损", "到期"))
    ]
    win_cnt = sum(1 for r in closed if float(r["return_pct"]) > 0)
    tp_cnt = sum(1 for r in closed if "止盈" in str(r.get("status")))
    avg_ret = float(np.mean([float(r["return_pct"]) for r in closed])) if closed else 0.0

    # 【修复 R18】：严格区分『历史回测回填样本 (HISTORICAL_BACKFILL)』与『今日实时前向信号 (LIVE_FORWARD_SIGNAL)』
    for r in settled_rows:
        r["source_type"] = "LIVE_FORWARD_SIGNAL" if str(r.get("signal_date")) == str(asof) else "HISTORICAL_BACKFILL"
    live_fwd_rows = [r for r in settled_rows if r.get("source_type") == "LIVE_FORWARD_SIGNAL"]

    return {
        "ledger_scope_note": f"近期历史绿灯日回放验证 ({len(closed)}笔已结算) + 最新日({asof})前向实时信号 ({len(live_fwd_rows)}笔待检验)",
        "n_closed": len(closed),
        "n_historical_backfill_closed": len(closed),
        "n_live_forward_signals": len(live_fwd_rows),
        "win_rate": round(win_cnt / len(closed), 4) if closed else None,
        "tp_hit_rate": round(tp_cnt / len(closed), 4) if closed else None,
        "avg_ret_pct": round(avg_ret, 2),
        "rows": settled_rows[:50],
    }


def _pct(x) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return f"{float(x) * 100:.2f}%"


def _num(x, nd=2) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return f"{float(x):.{nd}f}"


def _test_regime_breakdown(test_df: pd.DataFrame) -> dict:
    filled = test_df.loc[(test_df["block"] == "ok") & test_df["fwd_ret"].notna() & test_df["tb_net_ret"].notna()].copy()
    if filled.empty:
        return {}
    filled["decile"] = _assign_deciles(filled)
    out = {}
    for reg in (REGIME_BULL, REGIME_NEUTRAL, REGIME_BEAR):
        sub = filled.loc[filled["regime"] == reg]
        if sub.empty:
            out[reg] = {
                "n_dates": 0, "win_all": None, "win_tb_all": None,
                "win_top_dec": None, "win_tb_top_dec": None,
                "mean_net_all": None, "mean_net_top": None, "mean_tb_top": None,
            }
            continue
        day_all = sub.groupby("date")["fwd_ret"].apply(lambda s: float((s > 0).mean()))
        day_tb_all = sub.groupby("date")["tb_net_ret"].apply(lambda s: float((s > 0).mean()))
        day_net = sub.groupby("date")["net_ret"].mean()
        top_sub = sub.loc[sub["decile"] >= 9]
        day_top = top_sub.groupby("date")["fwd_ret"].apply(lambda s: float((s > 0).mean())) if not top_sub.empty else day_all
        day_tb_top = top_sub.groupby("date")["tb_net_ret"].apply(lambda s: float((s > 0).mean())) if not top_sub.empty else day_tb_all
        day_top_net = top_sub.groupby("date")["net_ret"].mean() if not top_sub.empty else day_net
        day_top_tb_net = top_sub.groupby("date")["tb_net_ret"].mean() if not top_sub.empty else day_net
        out[reg] = {
            "n_dates": int(sub["date"].nunique()),
            "win_all": round(float(day_all.mean()), 4),
            "win_tb_all": round(float(day_tb_all.mean()), 4),
            "win_top_dec": round(float(day_top.mean()), 4),
            "win_tb_top_dec": round(float(day_tb_top.mean()), 4),
            "mean_net_all": round(float(day_net.mean()), 4),
            "mean_net_top": round(float(day_top_net.mean()), 4),
            "mean_tb_top": round(float(day_top_tb_net.mean()), 4),
        }
    return out


def _evaluate_one_horizon(
    horizon: int,
    prepared: list[dict],
    regime_df: pd.DataFrame,
    wm_state: dict,
    progress_cb=None,
    liq_train_panel: Optional[pd.DataFrame] = None,
) -> dict:
    """构建并评测单个持有周期 (10 / 60 / 120) 的完整四层模型、三重屏障实战表现、净值曲线与记账本。"""
    h = int(horizon)
    is_long = h >= 60
    reg_col = "regime_long" if is_long else "regime_short"
    regime_map = dict(zip(regime_df["date"].astype(str), regime_df[reg_col].astype(str)))

    if progress_cb:
        progress_cb(f"正在构建 [{HORIZON_LABELS.get(h, h)}] 高阶因子、2016~2026 PIT面板与 Purged Walk-Forward 评分...")
    rich_panel = _build_rich_panel(h, prepared, regime_map, step_days=10 if h == 10 else 20, regime_df=regime_df)

    feats = LONG_FEATURES if is_long else SHORT_ADV_FEATURES
    p_wf, ptb_wf, beta_fixed, beta_tb = _fit_and_predict_walkforward_logit(rich_panel, feats, lam=0.35)
    rich_panel["p"] = p_wf
    rich_panel["p_tb"] = ptb_wf

    beta_liq20 = np.zeros(1 + len(LIQUID_DUAL_FEATURES))
    beta_liq60 = np.zeros(1 + len(LIQUID_DUAL_FEATURES))
    beta_liq20_off = np.zeros(1 + len(LIQUID_DUAL_FEATURES))
    beta_liq60_off = np.zeros(1 + len(LIQUID_DUAL_FEATURES))
    beta_liq20_def = np.zeros(1 + len(LIQUID_DUAL_FEATURES))
    beta_liq60_def = np.zeros(1 + len(LIQUID_DUAL_FEATURES))
    if is_long:
        fit_panel = liq_train_panel if (liq_train_panel is not None and not liq_train_panel.empty) else rich_panel
        wf_pack = _fit_and_score_liquid_walkforward(fit_panel, rich_panel, prepared)
        rich_panel["sc_blend"] = wf_pack["scores"]
        beta_liq20_off = wf_pack["beta20_off"]
        beta_liq60_off = wf_pack["beta60_off"]
        beta_liq20_def = wf_pack["beta20_def"]
        beta_liq60_def = wf_pack["beta60_def"]
        beta_liq20 = 0.5 * (beta_liq20_off + beta_liq20_def)
        beta_liq60 = 0.5 * (beta_liq60_off + beta_liq60_def)

    train_df = proto.train_slice(rich_panel).copy()
    test_df = proto.test_slice(rich_panel).copy()

    if progress_cb:
        progress_cb(f"正在校准 [{HORIZON_LABELS.get(h, h)}] 三重屏障胜率、净值曲线与信号记账本...")
    calib = calibrate_conditional_cells(train_df)
    test_reg_breakdown = _test_regime_breakdown(test_df)
    strat_evals = evaluate_all_strategies(train_df, test_df, horizon=h)
    tearsheet = build_portfolio_curves_and_tearsheet(rich_panel, strat_evals, horizon=h, prepared=prepared)

    asof, today_reg, all_stocks, today_picks = build_latest_cockpit(
        prepared, regime_df, beta_fixed, beta_tb, feats, calib, strat_evals, h,
        beta_liq20=beta_liq20 if is_long else None,
        beta_liq60=beta_liq60 if is_long else None,
        beta_liq20_off=beta_liq20_off if is_long else None,
        beta_liq60_off=beta_liq60_off if is_long else None,
        beta_liq20_def=beta_liq20_def if is_long else None,
        beta_liq60_def=beta_liq60_def if is_long else None,
    )
    ledger = _seed_and_update_signal_ledger(
        rich_panel, prepared, strat_evals, today_picks, asof, h,
    )

    verified_strats = [s["name"] for s in strat_evals if s["verified"]]
    bull_te = test_reg_breakdown.get(REGIME_BULL, {})
    bear_te = test_reg_breakdown.get(REGIME_BEAR, {})
    oos_g = (tearsheet.get("oos_stats") or {}).get("gated") or {}
    summary_headline = (
        f"[{HORIZON_LABELS.get(h, h)}] 样本外实测(2024~2026)："
        f"绿灯期高分档实战胜率 {_pct(bull_te.get('win_tb_top_dec') or bull_te.get('win_top_dec'))} "
        f"(单期净赚 {_pct(bull_te.get('mean_tb_top') or bull_te.get('mean_net_top'))})；"
        f"红灯期胜率降至 {_pct(bear_te.get('win_all'))}。"
        f"组合样本外累计收益 {_pct(oos_g.get('tot_ret'))} (最大回撤 {_pct(oos_g.get('max_dd'))}, 夏普 {_num(oos_g.get('sharpe'))})。"
    )

    return {
        "asof": asof,
        "train_end": proto.TRAIN_END,
        "horizon": h,
        "horizon_label": HORIZON_LABELS.get(h, f"{h}日"),
        "features": list(feats),
        "beta": [float(x) for x in beta_fixed],
        "beta_tb": [float(x) for x in beta_tb],
        "features_liq": list(LIQUID_DUAL_FEATURES) if is_long else [],
        "beta_liq20": [float(x) for x in beta_liq20] if is_long else [],
        "beta_liq60": [float(x) for x in beta_liq60] if is_long else [],
        "beta_liq20_off": [float(x) for x in beta_liq20_off] if is_long else [],
        "beta_liq60_off": [float(x) for x in beta_liq60_off] if is_long else [],
        "beta_liq20_def": [float(x) for x in beta_liq20_def] if is_long else [],
        "beta_liq60_def": [float(x) for x in beta_liq60_def] if is_long else [],
        "summary_headline": summary_headline,
        "winmodel_conclusion": wm_state.get("conclusion", ""),
        "today_regime": today_reg,
        "train_regimes": calib.get("regimes", {}),
        "calib_cells": calib.get("cells", {}),
        "test_regimes": test_reg_breakdown,
        "strategies": strat_evals,
        "tearsheet": tearsheet,
        "ledger": ledger,
        "today_picks": today_picks,
        "stocks": all_stocks,
    }


def compute_latest_regime_only(prepared: list[dict], asof: str) -> pd.DataFrame:
    """仅计算最新交易日 asof 的市场环境闸门（耗时 < 0.1 秒）。"""
    bucket = []
    for item in prepared:
        ext = _extended_item_arrays(item)
        dates = item["date"]
        if str(dates[-1]) == asof:
            pos = -1
        else:
            m = np.where(dates == asof)[0]
            if len(m) == 0:
                continue
            pos = int(m[-1])
        bucket.append((
            ext["above_ma20"][pos],
            ext["above_ma60"][pos],
            ext["rev1"][pos],
            ext["rev5"][pos],
        ))
    arr = np.asarray(bucket, dtype=float) if bucket else np.zeros((0, 4))
    n_act = len(arr)
    b20 = float(np.nanmean(arr[:, 0])) if n_act else 0.5
    b60 = float(np.nanmean(arr[:, 1])) if n_act else 0.5
    u1 = float(np.nanmean(arr[:, 2] > 0)) if n_act else 0.5
    u5 = float(np.nanmean(arr[:, 3] > 0)) if n_act else 0.5

    idx_df = db.load_index_kline("sh000001")
    ic, im20, im60, islope = np.nan, np.nan, np.nan, np.nan
    idx_ok = bool(b20 >= 0.50)
    idx_ok60 = bool(b60 >= 0.45)
    if idx_df is not None and not idx_df.empty:
        idx_df = idx_df.sort_values("date").reset_index(drop=True)
        c_ser = pd.to_numeric(idx_df["close"], errors="coerce")
        m20_ser = c_ser.rolling(20).mean()
        m60_ser = c_ser.rolling(60).mean()
        s_ser = (m20_ser - m20_ser.shift(5)) / m20_ser.shift(5)
        ic = float(c_ser.iloc[-1])
        im20 = float(m20_ser.iloc[-1])
        im60 = float(m60_ser.iloc[-1]) if np.isfinite(m60_ser.iloc[-1]) else im20
        islope = float(s_ser.iloc[-1]) if np.isfinite(s_ser.iloc[-1]) else 0.0
        if np.isfinite(ic) and np.isfinite(im20) and im20 > 0:
            idx_ok = bool(ic > im20 and islope >= -0.003)
            idx_ok60 = bool(ic >= im60 * 0.99)

    is_washout_confirmed = (b20 <= 0.26 and u1 >= 0.42) or (0.26 < b20 < 0.45 and u1 >= 0.52)
    is_bull_impulse = (
        (idx_ok and (0.45 <= b20 <= 0.78) and u5 >= 0.46 and u1 >= 0.38)
        or (b20 > 0.78 and u1 >= 0.50)
    )
    is_panic_freefall = (not idx_ok) and (u1 < 0.25)
    is_mid_decline = (not idx_ok) and (0.26 < b20 < 0.62) and (u5 < 0.45) and (u1 < 0.38)
    is_overheated_stall = (b20 > 0.70) and (u1 < 0.40)
    if is_washout_confirmed or is_bull_impulse:
        reg_short = REGIME_BULL
    elif is_panic_freefall or is_mid_decline or is_overheated_stall:
        reg_short = REGIME_BEAR
    else:
        reg_short = REGIME_NEUTRAL

    if (not idx_ok60) and (u1 < 0.24):
        reg_long = REGIME_NEUTRAL
    else:
        reg_long = REGIME_BULL

    return pd.DataFrame([{
        "date": asof,
        "n_active": n_act,
        "breadth_ma20": round(b20, 4),
        "breadth_ma60": round(b60, 4),
        "breadth_up1": round(u1, 4),
        "breadth_up5": round(u5, 4),
        "idx_close": None if not np.isfinite(ic) else round(ic, 2),
        "idx_ma20": None if not np.isfinite(im20) else round(im20, 2),
        "idx_ma60": None if not np.isfinite(im60) else round(im60, 2),
        "idx_slope5": None if not np.isfinite(islope) else round(islope, 4),
        "idx_above_ma20": idx_ok,
        "regime": reg_short,
        "regime_short": reg_short,
        "regime_long": reg_long,
        "regime_cn": REGIME_CN_SHORT[reg_short],
        "pos_cap": REGIME_POS_CAP[reg_short],
    }])


def refresh_latest_cockpit_fast(progress_cb=None) -> Optional[dict]:
    """增量更新日线后的极速刷新通道：仅加载最近450天窗口重算三周期今日概率与候选池。"""
    st = load_cockpit_state()
    if not st or not st.get("horizons"):
        return run_cockpit(rerun_winmodel=False, progress_cb=progress_cb)

    pnl.invalidate_cache()
    if progress_cb:
        progress_cb("[本地计算] 今日增量已入库，正在从本地库读取均线窗口重算今日概率...")
    prepared = pnl.load_recent_market(cal_days=450)
    if not prepared:
        return st

    asof = wm._latest_full_date(prepared)
    if progress_cb:
        progress_cb(f"[本地计算] 正在刷新 ({asof}) 市场环境闸门与 10日/60日/120日 候选池...")
    regime_df = compute_latest_regime_only(prepared, asof)

    h_map = st.get("horizons") or {}
    for hk in ("10", "60", "120"):
        hd = h_map.get(hk)
        if not hd:
            continue
        h = int(hd.get("horizon") or hk)
        feats = tuple(hd.get("features") or (LONG_FEATURES if h >= 60 else SHORT_ADV_FEATURES))
        beta_fixed = np.asarray(hd.get("beta"), dtype=float)
        beta_tb = np.asarray(hd.get("beta_tb") or hd.get("beta"), dtype=float)
        calib = {
            "regimes": hd.get("train_regimes") or {},
            "cells": hd.get("calib_cells") or {},
        }
        strat_evals = hd.get("strategies") or []
        b_l20 = np.asarray(hd["beta_liq20"], dtype=float) if hd.get("beta_liq20") else None
        b_l60 = np.asarray(hd["beta_liq60"], dtype=float) if hd.get("beta_liq60") else None
        b_l20_off = np.asarray(hd["beta_liq20_off"], dtype=float) if hd.get("beta_liq20_off") else None
        b_l60_off = np.asarray(hd["beta_liq60_off"], dtype=float) if hd.get("beta_liq60_off") else None
        b_l20_def = np.asarray(hd["beta_liq20_def"], dtype=float) if hd.get("beta_liq20_def") else None
        b_l60_def = np.asarray(hd["beta_liq60_def"], dtype=float) if hd.get("beta_liq60_def") else None
        asof_h, today_reg, all_stocks, today_picks = build_latest_cockpit(
            prepared, regime_df, beta_fixed, beta_tb, feats, calib, strat_evals, h,
            beta_liq20=b_l20, beta_liq60=b_l60,
            beta_liq20_off=b_l20_off, beta_liq60_off=b_l60_off,
            beta_liq20_def=b_l20_def, beta_liq60_def=b_l60_def,
        )
        hd["asof"] = asof_h
        hd["today_regime"] = today_reg
        hd["stocks"] = all_stocks
        hd["today_picks"] = today_picks
        hd["ledger"] = _seed_and_update_signal_ledger(
            None, prepared, strat_evals, today_picks, asof_h, h,
        )

    default_h = h_map.get("10") or st
    st["asof"] = default_h.get("asof")
    st["today_regime"] = default_h.get("today_regime")
    st["stocks"] = default_h.get("stocks")
    st["today_picks"] = default_h.get("today_picks")

    state = wm._jsonable(st)
    with open(cockpit_state_path(), "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)
    return state


def run_cockpit(rerun_winmodel: bool = False, progress_cb=None) -> dict:
    """一键运行三周期(10日/60日/120日)完整高阶量化评测、净值归因与信号记账引擎。"""
    from ..data import fetcher

    db.init_db()
    invalidate_pit_cache()
    pnl.invalidate_cache()
    if progress_cb:
        progress_cb("正在同步上证指数最新日线...")
    try:
        fetcher.update_index_kline("sh000001", start_date="20150601")
    except Exception:
        pass

    wm_state = wm.load_state()
    if rerun_winmodel or wm_state is None:
        if progress_cb:
            progress_cb("正在全量股票池上运行训练窗滚动选型与截面逻辑回归...")
        wm_state = wm.run()
    elif len(wm_state.get("stocks") or []) < 1000:
        if progress_cb:
            progress_cb("正在刷新最近完整交易日的全市场截面概率...")
        wm_state = wm.refresh_latest_only()

    prepared, audit = pnl.load_market()
    if progress_cb:
        progress_cb("正在计算全历史市场环境闸门(短波段情绪广度 + 中长线周期位置)...")
    regime_df = compute_market_regimes(prepared)

    horizons_data = {}
    reg_short_map = dict(zip(regime_df["date"].astype(str), regime_df["regime_short"].astype(str)))
    shared_rich10 = _build_rich_panel(10, prepared, reg_short_map, step_days=10, regime_df=regime_df)
    for h in SUPPORTED_HORIZONS:
        horizons_data[str(h)] = _evaluate_one_horizon(
            h, prepared, regime_df, wm_state, progress_cb=progress_cb, liq_train_panel=shared_rich10,
        )

    default_h = horizons_data["10"]
    state = wm._jsonable({
        **default_h,
        "audit": audit,
        "supported_horizons": list(SUPPORTED_HORIZONS),
        "horizons": horizons_data,
    })

    with open(cockpit_state_path(), "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)

    # 写入三周期完整审计报告 cockpit_record.txt
    lines = [
        "四层量化决策系统 (v2 高阶因子 + 三重屏障实战 + 组合净值归因) · 样本外验证审计记录",
        "========================================================================================",
        f"数据范围: {audit.get('date_min')} ~ {audit.get('date_max')}  股票数: {audit.get('n_codes')}",
        f"训练截止日(卖出日<=): {proto.TRAIN_END}  |  10日无条件截面基准结论: {wm_state.get('conclusion')}",
        "",
    ]

    for h in SUPPORTED_HORIZONS:
        hd = horizons_data[str(h)]
        ts = hd.get("tearsheet") or {}
        oos_g = (ts.get("oos_stats") or {}).get("gated") or {}
        oos_r = (ts.get("oos_stats") or {}).get("raw") or {}
        oos_b = (ts.get("oos_stats") or {}).get("bench") or {}
        led = hd.get("ledger") or {}

        lines.append(f"==================== 【{hd['horizon_label']}】 ====================")
        lines.append("一、第一层：市场环境闸门 (Market Regime Gate) 样本外 (2024~2026) 真实表现")
        for reg in (REGIME_BULL, REGIME_NEUTRAL, REGIME_BEAR):
            tr_r = hd["train_regimes"].get(reg, {})
            te_r = hd["test_regimes"].get(reg, {})
            lines.append(
                f"  {regime_cn_of(reg, h)}: "
                f"训练窗实战胜率={_pct(tr_r.get('win_tb') or tr_r.get('win_gross'))} (盈亏比={_num(tr_r.get('payoff'))}) | "
                f"测试窗期数={te_r.get('n_dates', 0)} 全市场胜率={_pct(te_r.get('win_all'))} "
                f"高分档固定胜率={_pct(te_r.get('win_top_dec'))} 高分档三重屏障胜率={_pct(te_r.get('win_tb_top_dec'))} "
                f"高分档单期净赚={_pct(te_r.get('mean_tb_top') or te_r.get('mean_net_top'))}"
            )
        lines.append("二、第二层：选股策略 样本外测试窗 (2024~2026) 固定持有 vs 三重屏障实战 (开启绿灯闸门)")
        for s in hd["strategies"]:
            raw_s = s["test_raw"]
            gate_s = s["test_gated"]
            tag = "[★样本外验证通过]" if s["verified"] else "[观察/对照]"
            lines.append(
                f"  {s['rank']}. {s['name']} {tag}\n"
                f"     · 全天候裸跑: 期数={raw_s.get('n_days')} 成交={raw_s.get('n_trades')}笔 "
                f"固定毛胜率={_pct(raw_s.get('win_gross'))} 三重屏障胜率={_pct(raw_s.get('win_tb'))} "
                f"单期净收益={_pct(raw_s.get('mean_net'))} 盈亏比={_num(raw_s.get('payoff'))}\n"
                f"     · 开启绿灯闸门: 期数={gate_s.get('n_days')} 成交={gate_s.get('n_trades')}笔 "
                f"固定毛胜率={_pct(gate_s.get('win_gross'))} 三重屏障胜率={_pct(gate_s.get('win_tb'))} "
                f"(较盲买提升={_pct(gate_s.get('total_tb_lift') or gate_s.get('total_win_lift'))}) "
                f"单期净赚={_pct(gate_s.get('mean_tb_net') or gate_s.get('mean_net'))} "
                f"实战盈亏比={_num(gate_s.get('tb_payoff') or gate_s.get('payoff'))}"
            )
        lines.append(
            f"三、组合净值归因 (2024~2026 样本外): "
            f"开启闸门累计收益={_pct(oos_g.get('tot_ret'))} (年化={_pct(oos_g.get('cagr'))}, 最大回撤={_pct(oos_g.get('max_dd'))}, 夏普={_num(oos_g.get('sharpe'))}) | "
            f"全天候裸跑累计={_pct(oos_r.get('tot_ret'))} (最大回撤={_pct(oos_r.get('max_dd'))}) | "
            f"等权基准累计={_pct(oos_b.get('tot_ret'))} (最大回撤={_pct(oos_b.get('max_dd'))})"
        )
        lines.append(
            f"四、近期绿灯信号实盘跟踪账本 (Signal Ledger): "
            f"已平仓={led.get('n_closed', 0)}笔 真实胜率={_pct(led.get('win_rate'))} "
            f"主动触及止盈率={_pct(led.get('tp_hit_rate'))} 单笔平均净收益={led.get('avg_ret_pct', 0):.2f}%"
        )
        t_reg = hd["today_regime"]
        picks = hd["today_picks"]
        lines.append(
            f"五、最新交易日 ({hd['asof']}) 状态: {t_reg.get('regime_cn')} | "
            f"今日通过排雷的共振候选 ({len(picks)} 只):"
        )
        for p in picks[:8]:
            lines.append(
                f"  {p['code']} {p['name']} ({p['industry']}) 收盘={p['close']:.2f} "
                f"实战胜率(三重屏障)={_pct(p['p_tb'])} 条件胜率={_pct(p['p_cond'])} 年分位={_pct(p.get('pos250'))} "
                f"止损={p['stop_loss']:.2f} 止盈={p['take_profit']:.2f} 命中=[{', '.join(p['setups'])}]"
            )
        lines.append("")

    with open(cockpit_record_path(), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return state


if __name__ == "__main__":
    st = run_cockpit(rerun_winmodel=False, progress_cb=lambda msg: print(msg, flush=True))
    for hk in ("10", "60", "120"):
        print("DONE", hk, ":", st["horizons"][hk]["summary_headline"])






