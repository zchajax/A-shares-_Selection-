#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
跨平台 / 跨 Agent 通用 MCP 一键注册工具 (Universal MCP Installer)
==================================================================
运行方式：
  - 双击 `G:\stock\一键注册MCP.bat`
  - 或命令行执行：`G:\stock\venv\Scripts\python.exe G:\stock\register_mcp.py`
  - 或注册到任意自定义 Agent 配置文件：`python register_mcp.py --custom "D:\MyAgent\mcp.json"`

自动扫描并无损合并注册到以下主流 AI Agent：
  1. Cursor (当前工作区 H:\NGRTrunkS3\.cursor\mcp.json、项目目录 G:\stock\.cursor\mcp.json、全局 ~/.cursor/mcp.json)
  2. Claude Desktop (%APPDATA%\Claude\claude_desktop_config.json)
  3. Claude Code CLI (~/.claude.json)
  4. Windsurf / Codeium (~/.codeium/windsurf/mcp_config.json)
  5. Trae IDE (%APPDATA%\Trae\User\mcp.json / ~/.trae/mcp.json)
  6. 同时导出标准通用配置文件 `G:\stock\mcp_config_universal.json` (供 Cherry Studio / Cline / Roo Code / Continue 直接导入)
"""
from __future__ import annotations

import json
import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON_EXE = os.path.join(ROOT_DIR, "venv", "Scripts", "python.exe")
if not os.path.exists(PYTHON_EXE):
    PYTHON_EXE = sys.executable
SERVER_SCRIPT = os.path.join(ROOT_DIR, "mcp_quant_server.py")
SERVER_KEY = "ashare-quant-trader"

MCP_ENTRY = {
    "command": PYTHON_EXE,
    "args": ["-u", SERVER_SCRIPT],
    "env": {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONPATH": ROOT_DIR,
    },
}


def _merge_mcp_config(path: str, create_if_missing: bool = False) -> tuple[bool, str]:
    parent = os.path.dirname(path)
    if not create_if_missing and not os.path.exists(path) and not os.path.isdir(parent):
        return False, f"跳过 (未检测到该客户端目录: {parent})"
    try:
        os.makedirs(parent, exist_ok=True)
        data = {}
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    if content:
                        data = json.loads(content)
            except Exception:
                data = {}
        if not isinstance(data, dict):
            data = {}
        servers = data.get("mcpServers")
        if not isinstance(servers, dict):
            servers = {}
            data["mcpServers"] = servers
        servers[SERVER_KEY] = MCP_ENTRY
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return True, f"[√] 已成功注册 -> {path}"
    except Exception as e:
        return False, f"[!] 写入失败 ({path}): {e}"


def main():
    home = os.path.expanduser("~")
    appdata = os.environ.get("APPDATA") or os.path.join(home, "AppData", "Roaming")

    targets = [
        ("Cursor (全局配置)", os.path.join(home, ".cursor", "mcp.json"), True),
        ("Cursor (项目目录 G:\\stock)", os.path.join(ROOT_DIR, ".cursor", "mcp.json"), True),
        ("Cursor (工作区 H:\\NGRTrunkS3)", r"H:\NGRTrunkS3\.cursor\mcp.json", os.path.isdir(r"H:\NGRTrunkS3")),
        ("Claude Desktop", os.path.join(appdata, "Claude", "claude_desktop_config.json"), True),
        ("Claude Code CLI", os.path.join(home, ".claude.json"), os.path.exists(os.path.join(home, ".claude.json"))),
        ("Windsurf / Codeium", os.path.join(home, ".codeium", "windsurf", "mcp_config.json"), False),
        ("Trae IDE", os.path.join(home, ".trae", "mcp.json"), False),
        ("导出通用标准配置模板", os.path.join(ROOT_DIR, "mcp_config_universal.json"), True),
    ]

    if len(sys.argv) >= 3 and sys.argv[1] == "--custom":
        custom_p = os.path.abspath(sys.argv[2])
        targets.append(("自定义 Agent 配置", custom_p, True))

    print("=" * 72)
    print(f"  A-Share Probability 通用量化与交易 MCP 一键注册工具")
    print(f"  Server 名称 : {SERVER_KEY}")
    print(f"  Python 解释器: {PYTHON_EXE}")
    print(f"  MCP 服务端  : {SERVER_SCRIPT}")
    print("=" * 72)

    ok_cnt = 0
    for label, p, force_create in targets:
        ok, msg = _merge_mcp_config(p, create_if_missing=force_create)
        if ok:
            ok_cnt += 1
        print(f"  {label:<28} : {msg}")

    print("-" * 72)
    print(f"  已完成 {ok_cnt} 处配置注册！")
    print(f"  如果未来使用任何其他支持 MCP 的新 Agent，只需导入：{os.path.join(ROOT_DIR, 'mcp_config_universal.json')}")
    print(f"  如果某 Agent 仅支持命令行，也可直接运行：")
    print(f'    "{PYTHON_EXE}" "{SERVER_SCRIPT}" --cli quant_market_overview "{{}}"')
    print("=" * 72)


if __name__ == "__main__":
    main()
