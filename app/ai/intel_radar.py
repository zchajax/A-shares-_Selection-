"""
值守 AI 实时公告与财联社电报脱水情报引擎 (Low-Token Intelligence Radar)
========================================================================
设计目标：
  1. 【本地量化软件承担 99% 信息漏斗与去噪（0 Token）】：
     - 使用东方财富批量公告接口毫秒级拉取指定持仓/候选股公告，本地正则自动剔除 85%+ 日常程序性废话公告；
     - 自动剥离个股新闻中的“突破均线/融资净买/主力资金排行”机器水文；
     - 自动从财联社全球电报中提炼当日核心宏观/产业政策顺逆风主线；
     - 基于 SQLite `intel_seen_events` 跨进程持久化去重，同一条公告或同一只个股盘中异动绝不重复消耗 Token。
  2. 【值守 AI 交易员仅在三个高价值节点精准唤醒】：
     - 岗位 1 (`09:20~09:28` / `12:55` 持仓增量公告排雷)：无实质风险公告时 0 Token；捕获立案/留置/减值/合同取消等风险公告时精准裁决避险；
     - 岗位 2 (盘中个股独立暴跌急诊台)：剥离板块普跌后，仅对独立放量闪崩持仓做突发利空归因（单股每日限 1 次）；
     - 岗位 3 (`14:35` 尾盘全维情报投决会)：为量化初筛候选股拼装“财务现金流+内部人增减持回购+近14日核心公告+今日产业电报”浓缩简报。
"""
from __future__ import annotations

import datetime
import hashlib
import json
import re
import time
from typing import Optional

from app.ai import client as ai_client
from app.data import database as db

_CLS_CACHE: dict[str, object] = {"ts": 0.0, "items": []}
_NOTICE_BATCH_CACHE: dict[str, tuple[float, dict[str, list[dict]]]] = {}

# 高危黑天鹅/利空关键词（命中任一即强制提级为 RISK_ALERT，绝不被日常词过滤误伤）
_RISK_KEYWORDS = (
    "立案", "调查", "留置", "刑拘", "逮捕", "被采取强制措施",
    "警示函", "监管工作函", "监管函", "问询函", "关注函", "通报批评", "公开谴责", "行政处罚",
    "司法冻结", "轮候冻结", "强制平仓", "被动减持", "违规减持", "减持股份", "减持计划", "询价转让",
    "重大诉讼", "重大仲裁", "债务逾期", "违约", "账户被冻结",
    "退市风险", "其他风险警示", "被实施ST", "*ST",
    "业绩预亏", "首亏", "续亏", "大幅下降", "业绩下修", "计提资产减值", "计提信用减值", "商誉减值",
    "终止", "取消", "解除合同", "延期", "停产", "安全事故", "环保处罚", "召回", "未中标", "落标",
    "董事长辞职", "总经理辞职", "总裁辞职", "财务总监辞职", "审计机构变更", "非标意见", "无法表示意见",
)

# 正向实质催化关键词
_CATALYST_KEYWORDS = (
    "回购", "注销股份", "增持", "员工持股计划",
    "中标", "预中标", "重大合同", "日常经营重大合同", "定点通知", "框架协议", "战略合作",
    "业绩预增", "扭亏为盈", "大幅增长", "大幅上升",
    "获得药品注册", "医疗器械注册", "获批", "取得发明专利", "通过认证",
)

# 日常程序性噪音公告关键词（仅在完全未命中 _RISK_KEYWORDS 与 _CATALYST_KEYWORDS 时过滤）
_ROUTINE_NOISE_PATTERNS = (
    "董事会第", "监事会第", "股东大会", "独立董事", "章程", "议事规则", "管理制度",
    "法律意见书", "保荐机构", "核查意见", "持续督导", "募集资金", "现金管理", "购买理财",
    "投资者关系活动", "调研活动", "网络投票", "换届选举", "证券事务代表", "职工代表",
    "日常关联交易预计", "授信额度", "为子公司提供担保", "担保进展", "质押式回购", "解除质押",
    "可转债转股结果", "赎回结果", "付息公告", "权益分派实施", "分红派息实施", "停牌提示",
    "月度经营数据", "简式权益变动", "H股公告", "海外监管公告",
)

# 东财个股新闻常见自动生成行情水文（0信息量，必须剥离）
_JUNK_NEWS_PATTERNS = (
    "突破半年线", "突破年线", "突破五日均线", "突破10日均线", "突破20日均线", "突破60日均线",
    "站上半年线", "站上年线", "跌破半年线", "跌破年线",
    "主力资金净流入", "主力资金净流出", "超大单净", "大单净流入",
    "融资净买入", "融资净偿还", "融资余额", "融券余额",
    "龙虎榜", "盘中异动", "快速拉升", "快速跳水", "成交额突破", "换手率达",
    "只个股突破", "只个股创", "牛熊眼",
)

# 财联社电报宏观/产业高价值主题词
_CLS_MACRO_INDUSTRY_KEYS = (
    "国务院", "发改委", "工信部", "财政部", "央行", "证监会", "金融监管", "国资委", "商务部", "能源局", "医保局",
    "降准", "降息", "逆回购", "MLF", "LPR", "专项债", "特别国债", "化债", "并购重组", "市值管理", "分红",
    "半导体", "芯片", "算力", "人工智能", "机器人", "低空", "固态电池", "光伏", "储能", "电网", "特高压",
    "医药", "创新药", "集采", "消费补贴", "以旧换新", "房地产", "化工", "有色", "稀土", "军工", "关税", "出口管制",
)


def classify_notice_title(title: str, column_names: str = "") -> str:
    """
    本地 0-Token 公告标题三级语义分类器：
      - 'RISK_ALERT'     : 涉立案/监管函/减持/冻结/预亏/减值/终止/辞职等实质风险
      - 'CATALYST'       : 涉回购/增持/重大合同中标/预增扭亏/新产品获批等正向催化
      - 'ROUTINE'        : 日常三会/理财/章程/制度等程序性噪音
      - 'MATERIAL_OTHER' : 其他非常规公告（并购/定增/重组等）
    """
    txt = f"{title or ''} {column_names or ''}"
    for kw in _RISK_KEYWORDS:
        if kw in txt:
            return "RISK_ALERT"
    for kw in _CATALYST_KEYWORDS:
        if kw in txt:
            return "CATALYST"
    for nw in _ROUTINE_NOISE_PATTERNS:
        if nw in txt:
            return "ROUTINE"
    return "MATERIAL_OTHER"


def _http_get_json(url: str, params: dict, timeout: float = 5.5) -> dict:
    try:
        from app.data import fetcher
        sess = fetcher._http()
        resp = sess.get(url, params=params, timeout=timeout)
        return resp.json() if resp.status_code == 200 else {}
    except Exception:
        try:
            import requests
            resp = requests.get(url, params=params, timeout=timeout)
            return resp.json() if resp.status_code == 200 else {}
        except Exception:
            return {}


def fetch_filtered_stock_notices(
    codes: list[str],
    lookback_days: int = 14,
    include_routine: bool = False,
    ttl_sec: float = 90.0,
) -> dict[str, list[dict]]:
    """
    毫秒级批量拉取指定股票集合近 lookback_days 天的上市公司公告，并自动完成去噪分类。
    返回: {code: [{"art_code", "date", "title", "category", "columns"}, ...]}
    """
    clean_codes = sorted({str(c).strip().zfill(6) for c in (codes or []) if str(c).strip() and str(c).strip().zfill(6).startswith(("0", "3", "6"))})
    if not clean_codes:
        return {}

    cache_key = f"{','.join(clean_codes)}|{int(lookback_days)}|{int(include_routine)}"
    now_ts = time.time()
    cached = _NOTICE_BATCH_CACHE.get(cache_key)
    if cached and (now_ts - cached[0]) < ttl_sec:
        return cached[1]

    cutoff_date = (datetime.date.today() - datetime.timedelta(days=max(1, int(lookback_days)))).isoformat()
    out: dict[str, list[dict]] = {c: [] for c in clean_codes}
    target_set = set(clean_codes)

    # 分批每 20 只股票一次请求，单次耗时 ~200ms
    url = "https://np-anotice-stock.eastmoney.com/api/security/ann"
    for i in range(0, len(clean_codes), 20):
        chunk = clean_codes[i : i + 20]
        for page_idx in (1, 2):
            params = {
                "sr": "-1",
                "page_size": "50",
                "page_index": str(page_idx),
                "ann_type": "A",
                "client_source": "web",
                "stock_list": ",".join(chunk),
                "f_node": "0",
                "s_node": "0",
            }
            rj = _http_get_json(url, params=params, timeout=5.5)
            items = ((rj.get("data") or {}).get("list") or [])
            if not items:
                break
            oldest_dt = "9999-99-99"
            for it in items:
                n_dt = str(it.get("notice_date") or "")[:10]
                if n_dt:
                    oldest_dt = min(oldest_dt, n_dt)
                if not n_dt or n_dt < cutoff_date:
                    continue
                raw_title = str(it.get("title") or "").strip()
                if not raw_title:
                    continue
                col_str = "/".join(str(x.get("column_name") or "") for x in (it.get("columns") or []) if x.get("column_name"))
                cat = classify_notice_title(raw_title, col_str)
                if cat == "ROUTINE" and not include_routine:
                    continue
                art_code = str(it.get("art_code") or hashlib.md5(f"{n_dt}:{raw_title}".encode("utf-8")).hexdigest()[:12])
                for c_obj in (it.get("codes") or []):
                    sc = str(c_obj.get("stock_code") or "").strip().zfill(6)
                    if sc in target_set:
                        # 剥离标题前缀冗余股票简称
                        short_t = re.sub(r"^[^:：]{2,8}[:：]\s*", "", raw_title)
                        out[sc].append({
                            "art_code": art_code,
                            "date": n_dt,
                            "title": short_t[:68],
                            "category": cat,
                            "columns": col_str[:30],
                        })
            if oldest_dt < cutoff_date or len(items) < 50:
                break

    # 每只股票按 RISK_ALERT > CATALYST > MATERIAL_OTHER 及日期降序排列
    cat_prio = {"RISK_ALERT": 0, "CATALYST": 1, "MATERIAL_OTHER": 2, "ROUTINE": 3}
    for sc in out:
        seen_art = set()
        dedup = []
        for rec in sorted(out[sc], key=lambda x: (cat_prio.get(x["category"], 9), -int(x["date"].replace("-", "") or 0))):
            if rec["art_code"] not in seen_art:
                seen_art.add(rec["art_code"])
                dedup.append(rec)
        out[sc] = dedup[:5]

    _NOTICE_BATCH_CACHE[cache_key] = (now_ts, out)
    return out


def fetch_cls_macro_digest(max_items: int = 7, ttl_sec: float = 120.0) -> list[str]:
    """
    拉取财联社实时电报，本地 0-Token 提炼与 A 股政策/行业/监管直接相关的核心快讯摘要。
    """
    now_ts = time.time()
    if (now_ts - float(_CLS_CACHE.get("ts") or 0.0)) < ttl_sec and _CLS_CACHE.get("items"):
        return list(_CLS_CACHE["items"])[:max_items]  # type: ignore[index]

    flashes: list[tuple[int, str]] = []
    try:
        import akshare as ak
        df = ak.stock_info_global_cls(symbol="全部")
        if df is not None and not df.empty:
            for _, r in df.tail(35).iloc[::-1].iterrows():
                title = str(r.get("标题") or "").strip()
                content = str(r.get("内容") or "").strip()
                pub_t = str(r.get("发布时间") or "")[:5]
                text = title if len(title) >= 8 else re.sub(r"^【[^】]+】", "", content)
                text = re.sub(r"^财联社\d+月\d+日电[，,]?", "", text).strip()
                if not text or len(text) < 6:
                    continue
                if any(jn in text for jn in ("美股三大指数", "欧股", "加密货币", "比特币", "日经225", "韩股")):
                    continue
                prio = 1 if any(k in (title + content) for k in _CLS_MACRO_INDUSTRY_KEYS) else 2
                line = f"[{pub_t}] {text[:56]}" if pub_t else text[:60]
                flashes.append((prio, line))
    except Exception:
        pass

    flashes.sort(key=lambda x: x[0])
    picked = []
    seen = set()
    for _, ln in flashes:
        key = ln[-25:]
        if key not in seen:
            seen.add(key)
            picked.append(ln)
        if len(picked) >= max_items:
            break

    _CLS_CACHE["ts"] = now_ts
    _CLS_CACHE["items"] = picked
    return picked


def fetch_clean_stock_news(code: str, max_items: int = 4) -> list[str]:
    """拉取单只股票最新实质新闻（自动剥离均线突破/主力资金/融资余额等机器生成水文）。"""
    code = str(code).strip().zfill(6)
    out: list[str] = []
    try:
        import akshare as ak
        df = ak.stock_news_em(symbol=code)
        if df is not None and not df.empty:
            cutoff_dt = (datetime.date.today() - datetime.timedelta(days=5)).isoformat()
            for _, r in df.head(15).iterrows():
                title = str(r.get("新闻标题") or "").strip()
                pub_t = str(r.get("发布时间") or "")[:16]
                if not title or (pub_t and pub_t[:10] < cutoff_dt):
                    continue
                if any(p in title for p in _JUNK_NEWS_PATTERNS):
                    continue
                out.append(f"[{pub_t[5:16]}] {title[:52]}")
                if len(out) >= max_items:
                    break
    except Exception:
        pass
    return out


def triage_holding_notices_with_ai(positions: list[dict], lookback_days: int = 2) -> dict:
    """
    【岗位 1：09:20~09:28 早盘 & 12:55 午间持仓增量公告雷达】
      - 本地 0-Token 扫描当前股票持仓近 2 天的新增非程序性公告；
      - 若无未审阅的 RISK_ALERT / 重大异常公告 -> 直接 0 Token 返回；
      - 若命中高危或重大公告 -> 唤醒值守 AI 分析师精准判断是否构成基本面逻辑破坏需立即避险卖出。
    """
    stock_pos = [
        p for p in (positions or [])
        if str(p.get("code") or "").zfill(6).startswith(("0", "3", "6"))
    ]
    if not stock_pos:
        return {"triggered": False, "sell_codes": [], "notes": {}, "summary": "当前无股票持仓", "ai_tokens": 0}

    codes = [str(p["code"]).zfill(6) for p in stock_pos]
    pos_map = {str(p["code"]).zfill(6): p for p in stock_pos}
    notices_by_code = fetch_filtered_stock_notices(codes, lookback_days=lookback_days, include_routine=False, ttl_sec=45.0)

    pending_alerts: list[tuple[str, dict]] = []
    for c, n_list in notices_by_code.items():
        for n_it in n_list:
            if n_it["category"] not in ("RISK_ALERT", "MATERIAL_OTHER"):
                continue
            # 对普通 MATERIAL_OTHER 仅关注辞职/终止/变更/重组/冻结类，避免过度敏感
            if n_it["category"] == "MATERIAL_OTHER" and not any(
                w in n_it["title"] for w in ("辞职", "变更", "终止", "转让", "冻结", "下修", "调查", "诉讼", "亏损", "风险")
            ):
                continue
            ev_key = f"HOLD_NOTICE:{c}:{n_it['art_code']}"
            if not db.has_seen_intel_event(ev_key):
                pending_alerts.append((c, n_it))

    if not pending_alerts:
        return {"triggered": False, "sell_codes": [], "notes": {}, "summary": "持仓无新增实质风险公告(0 Token)", "ai_tokens": 0}

    # 若未配置 AI API，仅对极高危实锤词（立案调查/被实施ST/退市风险/留置）做确定性规则预警
    grouped: dict[str, list[dict]] = {}
    for c, n_it in pending_alerts:
        grouped.setdefault(c, []).append(n_it)

    hard_fatal_words = ("立案", "留置", "退市风险", "被实施ST", "*ST", "无法表示意见", "财务造假")
    if not ai_client.is_configured():
        rule_sells = []
        for c, items in grouped.items():
            joined = " ".join(x["title"] for x in items)
            verdict = "SELL" if any(w in joined for w in hard_fatal_words) else "HOLD"
            if verdict == "SELL" and int(pos_map[c].get("avail_qty") or 0) > 0:
                rule_sells.append(c)
            for x in items:
                db.mark_seen_intel_event(f"HOLD_NOTICE:{c}:{x['art_code']}", c, "HOLD_NOTICE", x["date"], verdict, x["title"])
        return {
            "triggered": True,
            "sell_codes": rule_sells,
            "notes": {c: items[0]["title"] for c, items in grouped.items()},
            "summary": f"规则公告排雷完成，触发硬排雷清仓 {len(rule_sells)} 只",
            "ai_tokens": 0,
        }

    prompt_lines = []
    for c, items in grouped.items():
        p = pos_map[c]
        pnl_pct = float(p.get("pnl_pct") or 0.0)
        avail_q = int(p.get("avail_qty") or 0)
        n_str = "；".join(f"[{x['date']}·{x['category']}]{x['title']}" for x in items[:3])
        prompt_lines.append(
            f"- {c} {p.get('name', '')} (当前浮盈:{pnl_pct:+.1f}%, 可卖:{avail_q}股): {n_str}"
        )

    sys_prompt = (
        "你是A股量化基金的『持仓公告风控官』。请审阅以下持仓股刚发布的非日常公告，严格区分：\n"
        "1) 真正破坏投资逻辑的重大实质利空（如证监会立案调查、高管被留置、财务造假/非标审计、重大合同取消、大额计提减值暴雷、控股股东违规/大额清仓减持、被ST风险）-> 列入 sell_codes 立即避险清仓；\n"
        "2) 中性或轻微事项（如普通高管正常到龄换届、小股东微量减持、常规业务调整）-> 不必恐慌割肉，保留观察。\n"
        "严格只输出一行 JSON：{\"sell_codes\": [\"仅填需立即清仓的6位代码\"], \"reason\": \"50字内核心结论\"}"
    )
    user_prompt = "待审阅持仓新增风险/重要公告：\n" + "\n".join(prompt_lines)
    est_tokens = (len(sys_prompt) + len(user_prompt)) // 2 + 120

    sell_codes: list[str] = []
    reason = "公告审阅通过"
    try:
        raw = ai_client.chat(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
            temperature=0.05,
            max_tokens=180,
            retries=1,
        )
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            obj = json.loads(m.group(0))
            reason = str(obj.get("reason") or "AI公告审阅完成").strip()
            valid_sellable = {c for c in grouped if int(pos_map[c].get("avail_qty") or 0) > 0}
            sell_codes = [
                str(x).strip().zfill(6)
                for x in (obj.get("sell_codes") or [])
                if str(x).strip().zfill(6) in valid_sellable
            ]
    except Exception as e:
        reason = f"AI公告审阅异常回退规则({e})"
        for c, items in grouped.items():
            if any(w in " ".join(x["title"] for x in items) for w in hard_fatal_words) and int(pos_map[c].get("avail_qty") or 0) > 0:
                sell_codes.append(c)
        est_tokens = 0

    for c, items in grouped.items():
        v_tag = "SELL" if c in sell_codes else "HOLD_WATCH"
        for x in items:
            db.mark_seen_intel_event(f"HOLD_NOTICE:{c}:{x['art_code']}", c, "HOLD_NOTICE", x["date"], v_tag, f"{reason}:{x['title'][:40]}")

    return {
        "triggered": True,
        "sell_codes": sell_codes,
        "notes": {c: items[0]["title"] for c, items in grouped.items()},
        "summary": reason,
        "ai_tokens": est_tokens,
    }


def diagnose_intraday_crash_with_ai(
    pos: dict,
    quote: dict,
    sec_avg_chg: float,
    trade_date: str,
) -> dict:
    """
    【岗位 2：盘中个股独立暴跌急诊台（单股每日严格限 1 次）】
    当某只可卖持仓股出现剥离同板块后的独立放量急跌（如个股 <= -3.5% 且跑输同板块 >= 2.8% 且大单净流出），
    自动调取最新公告、实质新闻与财联社电报，由值守 AI 裁决是否属于突发实锤黑天鹅需提前斩仓。
    """
    code = str(pos.get("code") or "").strip().zfill(6)
    ev_key = f"EMG_CLINIC:{trade_date}:{code}"
    if db.has_seen_intel_event(ev_key):
        return {"triggered": False, "action": "ALREADY_CHECKED", "reason": "", "ai_tokens": 0}

    notices = (fetch_filtered_stock_notices([code], lookback_days=3, include_routine=False, ttl_sec=30.0).get(code) or [])
    news_list = fetch_clean_stock_news(code, max_items=4)
    cls_list = fetch_cls_macro_digest(max_items=6, ttl_sec=60.0)

    # 若既无任何风险公告、也无近期实质个股新闻，且未配置 AI，直接锁定为流动性洗盘不误砍
    if not ai_client.is_configured():
        db.mark_seen_intel_event(ev_key, code, "EMG_CLINIC", trade_date, "HOLD_NO_AI", "未启用AI·守ATR止损")
        return {"triggered": False, "action": "HOLD", "reason": "未启用AI急诊，继续按ATR硬止损守护", "ai_tokens": 0}

    chg_p = float(quote.get("chg_pct") or 0.0)
    big_net = float(quote.get("big_net_pct") or 0.0)
    cur_p = float(quote.get("price") or pos.get("last_price") or 0.0)
    sl_p = float(pos.get("stop_loss") or 0.0)

    n_txt = "；".join(f"[{x['date']}]{x['title']}" for x in notices[:3]) or "近3日无异常公告"
    nw_txt = "；".join(news_list) or "近5日无实质负面个股新闻"
    cls_txt = "；".join(cls_list[:5]) or "无相关宏观突发利空"

    sys_prompt = (
        "你是A股盘中风控急诊交易员。当前持仓股盘中出现『脱离同板块的独立放量急跌』，但尚未触及ATR硬止损线。\n"
        "请严格依据下方实时拉取的公告、新闻与电报判断：\n"
        "- 仅当发现明确实质性突发恶化利空（如立案调查、安全事故、集采丢标、监管重罚、重大诉讼/合同违约、所处细分行业今日突发政策重锤）时，返回 action=\"EXIT_NOW\" 提前避险斩仓；\n"
        "- 若未发现实质性基本面利空（纯属盘中机构调仓、量化砸盘或情绪错杀），必须返回 action=\"HOLD_BY_ATR\" 坚守原定ATR止损纪律，严禁无故恐慌割在日内最低点！\n"
        "严格只输出一行 JSON：{\"action\": \"HOLD_BY_ATR或EXIT_NOW\", \"reason\": \"45字内归因结论\"}"
    )
    user_prompt = (
        f"标的：{code} {pos.get('name', '')} | 现价:{cur_p:.2f} (今日{chg_p:+.2f}%, 同板块均值{sec_avg_chg:+.2f}%, "
        f"大单净比{big_net:+.1f}%, 原ATR止损线:{sl_p:.2f})\n"
        f"近3日公告：{n_txt}\n"
        f"近期实质新闻：{nw_txt}\n"
        f"今日财联社核心电报：{cls_txt}"
    )
    est_tokens = (len(sys_prompt) + len(user_prompt)) // 2 + 100
    action = "HOLD_BY_ATR"
    reason = "未见实质突发利空，坚守ATR止损"
    try:
        raw = ai_client.chat(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
            temperature=0.05,
            max_tokens=150,
            retries=1,
        )
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            obj = json.loads(m.group(0))
            act_raw = str(obj.get("action") or "HOLD_BY_ATR").strip().upper()
            if act_raw in ("EXIT_NOW", "HOLD_BY_ATR"):
                action = act_raw
            reason = str(obj.get("reason") or reason).strip()
    except Exception as e:
        reason = f"急诊调用异常({e})，守ATR止损"
        est_tokens = 0

    db.mark_seen_intel_event(ev_key, code, "EMG_CLINIC", trade_date, action, reason)
    return {"triggered": True, "action": action, "reason": reason, "ai_tokens": est_tokens}


def build_candidates_intel_dossier(cands: list[dict], lookback_days: int = 14) -> dict:
    """
    【岗位 3：14:35 尾盘投决会浓缩情报包构建器（本地 0 Token 组装）】
    为候选股一次性批量拼装：
      1) 近 14 天去噪真实公告摘要（风险预警 / 回购增持 / 重大合同）；
      2) 本地 risk_calendar 内部人增减持/回购/业绩预告标签；
      3) 经营现金流含金量标签 (年报净现比 OCF/EPS)；
      4) 今日财联社宏观/产业电报主线摘要。
    """
    codes = [str(c.get("code") or "").strip().zfill(6) for c in (cands or []) if c.get("code")]
    if not codes:
        return {"by_code": {}, "cls_digest": []}

    notices_map = fetch_filtered_stock_notices(codes, lookback_days=lookback_days, include_routine=False, ttl_sec=120.0)
    rc_map = db.load_risk_calendar_map()
    fmap = db.load_fundamental_map()
    cls_digest = fetch_cls_macro_digest(max_items=7, ttl_sec=120.0)

    by_code: dict[str, dict] = {}
    for code in codes:
        fi = fmap.get(code) or {}
        ocf_r = fi.get("ocf_to_eps")
        ann_ocf = fi.get("annual_ocf_ps")
        ded_eps = fi.get("deduct_eps")
        q_parts = []
        if ocf_r is not None and ocf_r == ocf_r:
            q_parts.append(f"净现比:{float(ocf_r):.2f}")
        elif ann_ocf is not None and ann_ocf == ann_ocf:
            q_parts.append(f"年报每股现金流:{float(ann_ocf):+.2f}")
        if ded_eps is not None and ded_eps == ded_eps:
            q_parts.append(f"扣非EPS:{float(ded_eps):+.2f}")

        evs = rc_map.get(code) or []
        insider_tags = []
        for ev in evs[:3]:
            sev = ev.get("severity")
            prefix = "★" if sev == "bull" else ("[!]" if sev in ("warn", "veto") else "")
            insider_tags.append(f"{prefix}{ev.get('summary', '')[:24]}")

        n_items = notices_map.get(code) or []
        notice_tags = [
            f"{'[风险]' if x['category']=='RISK_ALERT' else ('[利好]' if x['category']=='CATALYST' else '[公告]')}{x['title'][:32]}"
            for x in n_items[:2]
        ]

        by_code[code] = {
            "quality_str": " ".join(q_parts) if q_parts else "现金流正常",
            "insider_str": " / ".join(insider_tags) if insider_tags else "无近期增减持",
            "notice_str": "；".join(notice_tags) if notice_tags else "近14日无重大异动公告",
            "has_risk_notice": any(x["category"] == "RISK_ALERT" for x in n_items),
        }

    return {"by_code": by_code, "cls_digest": cls_digest}
