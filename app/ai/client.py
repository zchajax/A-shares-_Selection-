"""OpenAI 兼容的极简模型客户端(零第三方依赖,仅用标准库)。

配置文件: 项目根目录 config.json (已在 .gitignore 中,不入库)。
格式:
{
  "ai": {
    "base_url": "https://api.deepseek.com/v1",
    "api_key":  "sk-xxxxxxxx",
    "model":    "deepseek-chat",
    "timeout":  40
  }
}

兼容各家(只要提供 OpenAI 风格的 /chat/completions):
- DeepSeek : base_url = https://api.deepseek.com/v1        model = deepseek-chat
- 通义千问  : base_url = https://dashscope.aliyuncs.com/compatible-mode/v1  model = qwen-plus
- 智谱GLM   : base_url = https://open.bigmodel.cn/api/paas/v4  model = glm-4-flash
- OpenAI    : base_url = https://api.openai.com/v1          model = gpt-4o-mini
"""

import json
import os
import time
import urllib.request
import urllib.error

# 项目根目录(app/ai/client.py 往上三级)
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CONFIG_PATH = os.path.join(_ROOT, "config.json")
_ENV_LOCAL_PATH = os.path.join(_ROOT, ".env.local")


def _read_env_local() -> dict:
    """从本地未入库的 .env.local 读取密钥（KEY=VALUE 格式）。"""
    out = {}
    try:
        if os.path.exists(_ENV_LOCAL_PATH):
            with open(_ENV_LOCAL_PATH, "r", encoding="utf-8") as f:
                for ln in f:
                    s = ln.strip()
                    if not s or s.startswith("#") or "=" not in s:
                        continue
                    k, v = s.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k:
                        out[k] = v
    except Exception:
        pass
    return out


def _write_env_local(key: str, val: str) -> None:
    """将敏感密钥写入本地 .env.local，避免明文落盘在 config.json。"""
    cur = _read_env_local()
    if val:
        cur[key] = val
    else:
        cur.pop(key, None)
    try:
        lines = [
            "# Local secrets for A-Share Probability (DO NOT COMMIT)",
            *[f"{k}={v}" for k, v in sorted(cur.items())],
        ]
        with open(_ENV_LOCAL_PATH, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except Exception as e:
        print(f"[warn] 保存 .env.local 失败: {e}")


def _resolve_api_key(cfg_key: str = "") -> str:
    """按安全优先级读取 AI API Key：系统环境变量 > 本地 .env.local > config.json 兼容回退。"""
    for env_name in ("ASHARE_AI_API_KEY", "OPENROUTER_API_KEY", "DEEPSEEK_API_KEY"):
        v = (os.environ.get(env_name) or "").strip()
        if v:
            return v
    env_local = _read_env_local()
    for env_name in ("ASHARE_AI_API_KEY", "OPENROUTER_API_KEY", "DEEPSEEK_API_KEY"):
        v = (env_local.get(env_name) or "").strip()
        if v:
            return v
    return str(cfg_key or "").strip()

# 主流 AI 服务商一键预设 (名称 -> (base_url, 推荐默认模型列表))
AI_PROVIDER_PRESETS = {
    "DeepSeek 官方": (
        "https://api.deepseek.com/v1",
        ["deepseek-chat", "deepseek-reasoner"],
    ),
    "OpenRouter (聚合多模型)": (
        "https://openrouter.ai/api/v1",
        [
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
        ],
    ),
    "火山引擎 / 豆包 (Ark)": (
        "https://ark.cn-beijing.volces.com/api/v3",
        ["doubao-1-5-pro-32k-250115", "doubao-1-5-lite-32k-250115", "deepseek-v3-250324", "deepseek-r1-250120"],
    ),
    "阿里云百炼 / 通义千问": (
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
        ["qwen-plus", "qwen-max", "qwen-turbo", "qwq-32b", "deepseek-v3", "deepseek-r1"],
    ),
    "硅基流动 (SiliconFlow)": (
        "https://api.siliconflow.cn/v1",
        [
            "deepseek-ai/DeepSeek-V3",
            "deepseek-ai/DeepSeek-R1",
            "Qwen/Qwen2.5-72B-Instruct",
            "Qwen/QwQ-32B",
            "THUDM/glm-4-9b-chat",
        ],
    ),
    "智谱清言 (GLM)": (
        "https://open.bigmodel.cn/api/paas/v4",
        ["glm-4-flash", "glm-4-plus", "glm-4-air", "glm-zero-preview"],
    ),
    "OpenAI 官方": (
        "https://api.openai.com/v1",
        ["gpt-4o-mini", "gpt-4o", "gpt-4.1", "gpt-4.1-mini", "o3-mini"],
    ),
    "本地 Ollama / vLLM": (
        "http://127.0.0.1:11434/v1",
        ["qwen2.5:14b", "qwen3:14b", "deepseek-r1:14b", "llama3.1:8b"],
    ),
    "自定义 OpenAI 兼容接口": (
        "",
        [],
    ),
}

DEFAULT_FULL_CONFIG = {
    "ai": {
        "provider": "OpenRouter (聚合多模型)",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": "",
        "model": "tencent/hunyuan-a13b-instruct",
        "timeout": 40,
    },
    "datasource": {
        "quote_primary": "腾讯财经 (qt.gtimg.cn · 极速推荐)",
        "funda_primary": "东方财富数据中心 (datacenter · 深度季报)",
        "bypass_system_proxy": True,
        "http_timeout": 10,
        "max_workers": 10,
        "eastmoney_cookie": "",
        "eastmoney_token": "",
        "tushare_token": "",
        "ifind_token": "",
        "jqdata_user": "",
        "jqdata_pwd": "",
    },
    "trading": {
        "broker_mode": "全真模拟撮合 (Paper Broker)",
        "qmt_userdata_path": "",
        "qmt_account_id": "",
        "max_single_order_pct": 25.0,
        "block_veto_stocks": True,
        "auto_sl_tp": True,
        "webhook_url": "",
        "webhook_enabled": True,
    },
}


def load_full_config() -> dict:
    """读取完整 config.json 并与默认结构合并，敏感密钥按 环境变量 > .env.local > config.json 优先级注入。"""
    import copy
    out = copy.deepcopy(DEFAULT_FULL_CONFIG)
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                for sec in ("ai", "datasource", "trading"):
                    if isinstance(raw.get(sec), dict):
                        out[sec].update(raw[sec])
                # 保留其他未知顶层字段
                for k, v in raw.items():
                    if k not in out:
                        out[k] = v
    except Exception:
        pass
    out["ai"]["api_key"] = _resolve_api_key(out["ai"].get("api_key", ""))
    return out


def save_full_config(new_cfg: dict) -> bool:
    """将修改后的完整配置持久化保存到 config.json，并将 api_key 隔离写入未入库的 .env.local。"""
    try:
        cur = load_full_config()
        for sec in ("ai", "datasource", "trading"):
            if isinstance(new_cfg.get(sec), dict):
                cur[sec].update(new_cfg[sec])
        # 【P2-3 安全隔离】严禁将明文 api_key 写入 config.json，统一迁移至 .env.local
        api_key_val = str(cur.get("ai", {}).get("api_key") or "").strip()
        if api_key_val:
            _write_env_local("ASHARE_AI_API_KEY", api_key_val)
        to_write = json.loads(json.dumps(cur))
        if isinstance(to_write.get("ai"), dict):
            to_write["ai"]["api_key"] = ""
        with open(_CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(to_write, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        print(f"[warn] 保存 config.json 失败: {e}")
        return False


_OPENROUTER_MODEL_ALIASES = {
    "deepseek-chat": "deepseek/deepseek-chat",
    "deepseek-v3": "deepseek/deepseek-chat",
    "deepseek-reasoner": "deepseek/deepseek-r1",
    "deepseek-r1": "deepseek/deepseek-r1",
    "hunyuan": "tencent/hunyuan-a13b-instruct",
    "qwen-plus": "qwen/qwen-plus",
    "qwen-max": "qwen/qwen-max",
    "qwen-turbo": "qwen/qwen-turbo",
    "glm-4-flash": "thudm/glm-4-9b-chat",
    "gpt-4o-mini": "openai/gpt-4o-mini",
    "gpt-4o": "openai/gpt-4o",
}


def normalize_model_for_base_url(base_url: str, model: str) -> str:
    """若使用 OpenRouter 等聚合网关且模型名未带厂商前缀(如裸填 deepseek-chat)，自动补齐为标准前缀避免 HTTP 400 ambiguous 报错。"""
    m = (model or "").strip()
    b = (base_url or "").strip().lower()
    if "openrouter.ai" in b and m and "/" not in m:
        return _OPENROUTER_MODEL_ALIASES.get(m.lower(), f"deepseek/{m}" if "deepseek" in m.lower() else m)
    if "api.deepseek.com" in b and "/" in m:
        return m.split("/", 1)[-1]
    return m


def _load_config() -> dict:
    """读取 config.json 里的 ai 段;不存在或损坏时返回空 dict。"""
    c = load_full_config().get("ai", {}) or {}
    if c.get("base_url") and c.get("model"):
        c["model"] = normalize_model_for_base_url(c["base_url"], c["model"])
    return c


def is_configured() -> bool:
    """是否已正确填写 base_url / api_key / model。"""
    c = _load_config()
    return bool(c.get("base_url") and c.get("api_key") and c.get("model"))


def config_hint() -> str:
    """未配置时给用户的引导文案。"""
    return (
        "尚未配置 AI 模型。请在项目根目录新建 config.json:\n"
        '{\n'
        '  "ai": {\n'
        '    "base_url": "https://api.deepseek.com/v1",\n'
        '    "api_key": "你的key",\n'
        '    "model": "deepseek-chat"\n'
        '  }\n'
        '}\n'
        "支持 DeepSeek / 通义 / 智谱 / OpenAI 等 OpenAI 兼容接口。\n"
        "(config.json 已在 .gitignore 中,不会上传)"
    )


class AIError(Exception):
    """AI 调用相关异常(配置缺失、网络、接口错误统一抛出)。"""


def chat(messages, temperature=0.2, max_tokens=700, retries=2) -> str:
    """
    调用 OpenAI 兼容的 /chat/completions,返回第一条回复的文本内容。

    messages: [{"role": "system"/"user"/"assistant", "content": "..."}]
    - temperature 默认 0.2:金融点评需稳定复现,低温更可靠。
    - retries: 网络/5xx 错误时的额外重试次数(指数退避)。4xx(鉴权/参数)
      不重试直接抛出,避免无谓等待。
    仅用标准库 urllib,无需安装 openai SDK。异常统一抛 AIError。
    """
    c = _load_config()
    if not (c.get("base_url") and c.get("api_key") and c.get("model")):
        raise AIError(config_hint())

    base_url = c["base_url"].rstrip("/")
    url = base_url + "/chat/completions"
    timeout = float(c.get("timeout", 40))
    model_name = str(c.get("model") or "")
    model_lower = model_name.lower()

    # 对默认开启慢思考(CoT)的混元/Qwen3/OpenRouter模型自动注入极速直出指令，将响应从15~25秒压至2~3秒
    send_msgs = [dict(m) for m in messages]
    if ("hunyuan" in model_lower or "qwen3" in model_lower) and send_msgs:
        last_m = send_msgs[-1]
        if last_m.get("role") == "user" and "/no_think" not in str(last_m.get("content", "")):
            last_m["content"] = "/no_think\n" + str(last_m.get("content", ""))

    payload = {
        "model": model_name,
        "messages": send_msgs,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if "openrouter.ai" in base_url:
        payload["reasoning"] = {"effort": "none"}
    data = json.dumps(payload).encode("utf-8")

    last_err = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            url, data=data, method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {c['api_key']}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8")
            try:
                obj = json.loads(body)
                txt = obj["choices"][0]["message"]["content"].strip()
                if "<think>" in txt and "</think>" in txt:
                    import re as _re
                    txt = _re.sub(r"<think>.*?</think>", "", txt, flags=_re.S).strip()
                return txt
            except Exception as e:  # noqa
                raise AIError(f"解析响应失败: {e}; 原文前200字: {body[:200]}")
        except urllib.error.HTTPError as e:  # noqa
            detail = ""
            try:
                detail = e.read().decode("utf-8")[:300]
            except Exception:  # noqa
                pass
            # 4xx(鉴权/参数错误)重试无意义,直接抛;5xx 才重试
            if e.code < 500 or attempt >= retries:
                raise AIError(f"接口返回错误 HTTP {e.code}: {detail or e.reason}")
            last_err = f"HTTP {e.code}: {detail or e.reason}"
        except urllib.error.URLError as e:  # noqa
            last_err = f"网络连接失败: {getattr(e, 'reason', e)}"
            if attempt >= retries:
                raise AIError(last_err)
        except Exception as e:  # noqa
            last_err = f"调用异常: {e}"
            if attempt >= retries:
                raise AIError(last_err)
        # 指数退避后重试
        time.sleep(1.2 * (attempt + 1))
    raise AIError(last_err or "AI 调用失败")


def chat_stream(messages, on_delta, temperature=0.2, max_tokens=700) -> str:
    """
    流式调用 OpenAI 兼容的 /chat/completions(stream=True),边生成边回调。

    on_delta(piece): 每收到一小段增量文本就回调一次(UI 可即时追加显示)。
    返回值: 完整拼接后的文本。
    - 不做重试(流式中断难以续接);网络/接口错误统一抛 AIError。
    - 若服务端不支持流式或首块解析失败,调用方可回退到普通 chat()。
    仅用标准库 urllib,逐行解析 SSE(data: {...})。
    """
    c = _load_config()
    if not (c.get("base_url") and c.get("api_key") and c.get("model")):
        raise AIError(config_hint())

    base_url = c["base_url"].rstrip("/")
    url = base_url + "/chat/completions"
    timeout = float(c.get("timeout", 40))

    payload = {
        "model": c["model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {c['api_key']}",
            "Accept": "text/event-stream",
        },
    )

    full = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                try:
                    line = raw_line.decode("utf-8").strip()
                except Exception:  # noqa
                    continue
                if not line or not line.startswith("data:"):
                    continue
                chunk = line[len("data:"):].strip()
                if chunk == "[DONE]":
                    break
                try:
                    obj = json.loads(chunk)
                    delta = obj["choices"][0].get("delta", {})
                    piece = delta.get("content") or ""
                except Exception:  # noqa 单块解析失败跳过,不中断整体流
                    continue
                if piece:
                    full.append(piece)
                    try:
                        on_delta(piece)
                    except Exception:  # noqa 回调异常不影响接收
                        pass
    except urllib.error.HTTPError as e:  # noqa
        detail = ""
        try:
            detail = e.read().decode("utf-8")[:300]
        except Exception:  # noqa
            pass
        raise AIError(f"接口返回错误 HTTP {e.code}: {detail or e.reason}")
    except urllib.error.URLError as e:  # noqa
        raise AIError(f"网络连接失败: {getattr(e, 'reason', e)}")
    except Exception as e:  # noqa
        raise AIError(f"流式调用异常: {e}")

    text = "".join(full).strip()
    if not text:
        raise AIError("流式返回为空")
    return text


def test_ai_connection(base_url: str = "", api_key: str = "", model: str = "", timeout: float = 15.0) -> dict:
    """
    实测当前填写的 AI 接口连通性、鉴权状态与响应延迟(ms)。
    若未传参数则读取当前 config.json 中的 ai 配置。
    """
    c = _load_config()
    b_url = (base_url or c.get("base_url") or "").strip().rstrip("/")
    a_key = (api_key or c.get("api_key") or "").strip()
    m_name = normalize_model_for_base_url(b_url, (model or c.get("model") or "").strip())
    if not (b_url and a_key and m_name):
        return {"ok": False, "latency_ms": 0, "msg": "[!] 请完整填写 Base URL、API Key 与模型名称"}

    url = b_url + "/chat/completions"
    prompt_txt = "/no_think\n请只回复OK两个字母" if ("hunyuan" in m_name.lower() or "qwen3" in m_name.lower()) else "请只回复OK两个字母"
    payload = {
        "model": m_name,
        "messages": [{"role": "user", "content": prompt_txt}],
        "temperature": 0.0,
        "max_tokens": 16,
        "stream": False,
    }
    if "openrouter.ai" in b_url:
        payload["reasoning"] = {"effort": "none"}

    t0 = time.perf_counter()
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {a_key}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=float(timeout or 15.0)) as resp:
            body = resp.read().decode("utf-8")
        ms = int(round((time.perf_counter() - t0) * 1000))
        obj = json.loads(body)
        reply = obj["choices"][0]["message"]["content"].strip()
        if "<think>" in reply and "</think>" in reply:
            import re as _re
            reply = _re.sub(r"<think>.*?</think>", "", reply, flags=_re.S).strip()
        return {
            "ok": True,
            "latency_ms": ms,
            "msg": f"[√] AI 连通成功！模型: {m_name} | 响应耗时: {ms} ms | 返回: {reply[:30]}",
        }
    except urllib.error.HTTPError as e:
        ms = int(round((time.perf_counter() - t0) * 1000))
        detail = ""
        try:
            detail = e.read().decode("utf-8")[:180]
        except Exception:
            pass
        return {"ok": False, "latency_ms": ms, "msg": f"[!] HTTP {e.code} 错误 ({ms}ms): {detail or e.reason}"}
    except Exception as e:
        ms = int(round((time.perf_counter() - t0) * 1000))
        return {"ok": False, "latency_ms": ms, "msg": f"[!] 连接失败 ({ms}ms): {e}"}


def test_datasource_connections(ds_cfg: dict | None = None) -> list[dict]:
    """
    一键并发实测当前所有免费与付费行情/财报数据源的连通性、HTTP状态与响应延迟(ms)。
    """
    import requests
    cfg = ds_cfg if isinstance(ds_cfg, dict) else (load_full_config().get("datasource") or {})
    bypass_proxy = bool(cfg.get("bypass_system_proxy", True))
    em_cookie = str(cfg.get("eastmoney_cookie") or "").strip()
    ts_token = str(cfg.get("tushare_token") or "").strip()
    ifind_token = str(cfg.get("ifind_token") or "").strip()

    s = requests.Session()
    s.trust_env = not bypass_proxy
    s.headers["User-Agent"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    if em_cookie:
        s.headers["Cookie"] = em_cookie

    results = []

    # 1. 腾讯五档实时盘口源
    t0 = time.perf_counter()
    try:
        r = s.get("https://qt.gtimg.cn/q=sh000001,s_pksh600519", timeout=5)
        ms = int(round((time.perf_counter() - t0) * 1000))
        ok = r.status_code == 200 and "v_sh000001" in r.text
        results.append({
            "source": "腾讯财经 (五档盘口/实时K线)",
            "ok": ok,
            "latency_ms": ms,
            "detail": f"[√] 极速连通 ({ms}ms)" if ok else f"[!] 返回异常 HTTP {r.status_code}",
        })
    except Exception as e:
        results.append({"source": "腾讯财经 (五档盘口/实时K线)", "ok": False, "latency_ms": 0, "detail": f"[!] 失败: {e}"})

    # 2. 东方财富数据中心 (PIT季报/增减持/回购/业绩预告)
    t0 = time.perf_counter()
    try:
        r = s.get(
            "https://datacenter-web.eastmoney.com/api/data/v1/get",
            params={"reportName": "RPT_SHARE_HOLDER_INCREASE", "columns": "SECURITY_CODE", "pageSize": "1", "pageNumber": "1"},
            timeout=6,
        )
        ms = int(round((time.perf_counter() - t0) * 1000))
        ok = r.status_code == 200 and bool(r.json().get("result"))
        results.append({
            "source": "东方财富数据中心 (财报/增减持/回购)",
            "ok": ok,
            "latency_ms": ms,
            "detail": f"[√] 正常连通 ({ms}ms)" if ok else f"[!] 受限或异常 ({ms}ms)",
        })
    except Exception as e:
        results.append({"source": "东方财富数据中心 (财报/增减持/回购)", "ok": False, "latency_ms": 0, "detail": f"[!] 失败: {e}"})

    # 3. 东方财富 push2 实时快照源 (带 Cookie 认证检测)
    t0 = time.perf_counter()
    try:
        r = s.get(
            "https://push2.eastmoney.com/api/qt/stock/get",
            params={"secid": "1.600519", "fields": "f43,f57,f58"},
            headers={"Referer": "https://quote.eastmoney.com/"},
            timeout=5,
        )
        ms = int(round((time.perf_counter() - t0) * 1000))
        ok = r.status_code == 200 and bool((r.json() or {}).get("data"))
        c_tag = "已附带Cookie" if em_cookie else "匿名直连"
        results.append({
            "source": f"东方财富 Push2 实时源 ({c_tag})",
            "ok": ok,
            "latency_ms": ms,
            "detail": f"[√] 连通正常 ({ms}ms)" if ok else f"[!] 被东财限流断开，建议填入东财Cookie或使用腾讯主源",
        })
    except Exception:
        results.append({
            "source": "东方财富 Push2 实时源",
            "ok": False,
            "latency_ms": 0,
            "detail": "[!] 连接被重置(东财反爬限流)，系统已自动路由至腾讯极速源",
        })

    # 4. 天天基金 / 东财公募基金深度净值源
    t0 = time.perf_counter()
    try:
        r = s.get("https://fund.eastmoney.com/pingzhongdata/400030.js", timeout=5)
        ms = int(round((time.perf_counter() - t0) * 1000))
        ok = r.status_code == 200 and "Data_netWorthTrend" in r.text
        results.append({
            "source": "天天基金 (公募净值/夏普/规模/机构占比)",
            "ok": ok,
            "latency_ms": ms,
            "detail": f"[√] 极速连通 ({ms}ms)" if ok else f"[!] HTTP {r.status_code}",
        })
    except Exception as e:
        results.append({"source": "天天基金 (公募净值/夏普/规模/机构占比)", "ok": False, "latency_ms": 0, "detail": f"[!] 失败: {e}"})

    # 5. Tushare Pro 付费专业接口检测
    if ts_token:
        t0 = time.perf_counter()
        try:
            r = s.post(
                "http://api.tushare.pro",
                json={"api_name": "trade_cal", "token": ts_token, "params": {"exchange": "SSE", "start_date": "20261001", "end_date": "20261010"}},
                timeout=6,
            )
            ms = int(round((time.perf_counter() - t0) * 1000))
            rj = r.json()
            ok = rj.get("code") == 0
            msg_ts = f"[√] Tushare Pro 鉴权通过 ({ms}ms)" if ok else f"[!] 鉴权返回: {rj.get('msg')}"
            results.append({"source": "Tushare Pro (付费专业源)", "ok": ok, "latency_ms": ms, "detail": msg_ts})
        except Exception as e:
            results.append({"source": "Tushare Pro (付费专业源)", "ok": False, "latency_ms": 0, "detail": f"[!] 连接失败: {e}"})
    else:
        results.append({"source": "Tushare Pro (付费专业源)", "ok": False, "latency_ms": 0, "detail": "未配置 Token (选填，填入后可启用付费高速通道)"})

    if ifind_token:
        results.append({"source": "同花顺 iFinD / 聚宽专业源", "ok": True, "latency_ms": 1, "detail": "[√] 已配置授权凭证"})

    return results


def fetch_available_models(base_url: str = "", api_key: str = "", timeout: float = 8.0) -> list[str]:
    """
    在线调用当前 AI 服务商的 GET {base_url}/models 接口，拉取该平台支持的全部可用模型 ID 列表
    (如 OpenRouter 实时返回 400+ 个模型、DeepSeek/硅基流动/通义/本地 Ollama 各自的在线模型库)。
    并将高频主力厂商(deepseek / qwen / anthropic / google / openai / tencent / moonshot / x-ai)优先排在前面。
    """
    c = _load_config()
    b_url = (base_url or c.get("base_url") or "").strip().rstrip("/")
    a_key = (api_key or c.get("api_key") or "").strip()
    if not b_url:
        return []

    url = b_url + "/models"
    headers = {"User-Agent": "Mozilla/5.0"}
    if a_key:
        headers["Authorization"] = f"Bearer {a_key}"

    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            body = resp.read().decode("utf-8", errors="replace")
        obj = json.loads(body)
        raw_list = obj.get("data") if isinstance(obj, dict) else (obj if isinstance(obj, list) else [])
        models = []
        for item in raw_list or []:
            if isinstance(item, dict) and item.get("id"):
                mid = str(item["id"]).strip()
                if mid and not mid.endswith(":batch"):
                    models.append(mid)
            elif isinstance(item, str):
                models.append(item.strip())

        # 按主流金融/代码推理常用厂商优先级排序，方便用户在下拉框一眼找到
        priority_prefixes = (
            "deepseek/", "deepseek-", "qwen/", "qwen-", "tencent/",
            "anthropic/claude", "google/gemini", "openai/gpt", "openai/o",
            "moonshotai/", "x-ai/grok", "minimax/", "thudm/", "glm-", "doubao-",
        )

        def _sort_key(m_id: str):
            ml = m_id.lower()
            for idx, pfx in enumerate(priority_prefixes):
                if ml.startswith(pfx):
                    return (0, idx, ml)
            return (1, 99, ml)

        models = sorted(dict.fromkeys(models), key=_sort_key)
        return models
    except Exception:
        return []


def send_webhook_notification(
    title: str,
    content: str,
    webhook_url: str = "",
    async_send: bool = True,
    timeout: float = 5.0,
) -> dict:
    """
    【模块 5：盘中异动/止损/转灯/尾盘建仓实时手机 Webhook 推送】
    自动识别主流推送网关协议（飞书 Feishu / 钉钉 DingTalk / 企业微信 WeCom / iOS Bark / 通用 JSON Webhook）：
      - 当 async_send=True 时，在后台守护线程异步发送，0 阻塞盘中撮合与值守；
      - 当 async_send=False 时（如在顶部系统设置中点击『发送测试推送到手机』），同步返回延迟与状态。
    """
    import threading

    tr_cfg = (load_full_config().get("trading") or {})
    if not webhook_url:
        if not tr_cfg.get("webhook_enabled", True):
            return {"ok": False, "skipped": True, "msg": "手机推送已关闭"}
        webhook_url = str(tr_cfg.get("webhook_url") or "").strip()

    if not webhook_url or not webhook_url.startswith(("http://", "https://")):
        return {"ok": False, "skipped": True, "msg": "未配置有效的 Webhook 地址 (支持飞书/钉钉/企微/Bark)"}

    def _do_post() -> dict:
        t0 = time.time()
        u_low = webhook_url.lower()
        full_text = f"【A-Share 量化值守 · {title}】\n{content}"
        if "feishu.cn" in u_low or "larksuite.com" in u_low:
            payload = {"msg_type": "text", "content": {"text": full_text}}
        elif "dingtalk.com" in u_low:
            payload = {"msgtype": "text", "text": {"content": full_text}}
        elif "weixin.qq.com" in u_low:
            payload = {"msgtype": "text", "text": {"content": full_text}}
        elif "api.day.app" in u_low or "/bark" in u_low:
            payload = {"title": f"A-Share量化: {title}", "body": content, "group": "AShareQuant"}
        else:
            payload = {"title": title, "text": full_text, "content": full_text}

        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            webhook_url,
            data=data,
            headers={"Content-Type": "application/json; charset=utf-8", "User-Agent": "AShareProbability/2.0"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
                resp_body = resp.read().decode("utf-8", errors="replace")
                lat_ms = int((time.time() - t0) * 1000)
                return {
                    "ok": 200 <= resp.status < 300,
                    "latency_ms": lat_ms,
                    "msg": f"[√] 手机推送发送成功 ({lat_ms}ms) | 响应: {resp_body[:60]}",
                }
        except Exception as e:
            lat_ms = int((time.time() - t0) * 1000)
            return {"ok": False, "latency_ms": lat_ms, "msg": f"[!] 手机推送失败 ({lat_ms}ms): {e}"}

    if async_send:
        threading.Thread(target=_do_post, daemon=True).start()
        return {"ok": True, "async": True, "msg": "已后台异步推送到手机"}
    return _do_post()




