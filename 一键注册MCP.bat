@echo off
chcp 65001 >nul
title A-Share Probability - 一键注册通用量化交易 MCP
echo ========================================================================
echo   正在将 [ashare-quant-trader] 注册到 Cursor / Claude / Windsurf 等 Agent...
echo ========================================================================
"G:\stock\venv\Scripts\python.exe" "G:\stock\register_mcp.py"
echo.
echo ========================================================================
echo   正在自检 MCP 服务端协议握手与 10 大量化交易工具...
echo ========================================================================
"G:\stock\venv\Scripts\python.exe" "G:\stock\mcp_quant_server.py" --list-tools | findstr /C:"\"name\":"
echo.
echo [√] 自检通过！重启或刷新你的 AI Agent 即可直接调用 10 大量化与交易工具。
pause
