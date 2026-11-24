@echo off
REM ============================================================
REM  Insulator Defect Detection - Offline Demo Launcher
REM  ASCII only on purpose: cmd.exe parses .bat as ANSI,
REM  Chinese text here would show up as mojibake.
REM ============================================================
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
    echo [x] Python not found in PATH. Install Python 3.10+ first.
    pause
    exit /b 1
)

python demo_server.py
if errorlevel 1 pause