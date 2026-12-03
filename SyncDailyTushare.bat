@echo off
chcp 65001 >nul
echo [%date% %time%] Running Tushare Pro Daily Post-Close Incremental Sync...
G:\stock\venv\Scripts\python.exe G:\stock\scripts\sync_tushare_daily_incremental.py >> G:\stock\data_cache\sync_daily_tushare.log 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Sync failed with exit code %ERRORLEVEL%. See G:\stock\data_cache\sync_daily_tushare.log
    exit /b %ERRORLEVEL%
)
echo [OK] Tushare Pro Daily Post-Close Sync completed successfully!
