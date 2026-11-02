# A-Share Probability 量化与交易系统 Agent 协作指南 (AGENTS.md)

本项目（`G:\stock`）已内置标准通用 MCP 服务端 **`ashare-quant-trader`**（`G:\stock\mcp_quant_server.py`），与桌面端软件 **A-Share Probability** 共享同一个 SQLite WAL 实时数据库（`G:\stock\data_cache\stock.db`）。任何通过 MCP 执行的买入、卖出、撤单或条件单都会在 **1 秒内** 自动同步显示在桌面软件界面与 K 线图 `[B 买入]` / `[S 卖出]` 标记上。

- **一键注册 MCP 到新 Agent**：运行 `G:\stock\venv\Scripts\python.exe G:\stock\register_mcp.py` 或双击 `G:\stock\一键注册MCP.bat`。
- **无 MCP 环境命令行直调**：`G:\stock\venv\Scripts\python.exe G:\stock\mcp_quant_server.py --cli <tool_name> "<json_args>"`
- **10 大核心工具**：`quant_market_overview`、`quant_portfolio_status`、`quant_diagnose_symbol`、`quant_screen_stocks`、`quant_screen_funds`、`quant_generate_daily_plan`、`quant_place_order`、`quant_execute_batch_plan`、`quant_cancel_or_manage`、`quant_manage_intraday_rules`。
