@echo off
title NSO Institutional Quant Alpha — Operator Control Center (Stage 4)
cd /d "%~dp0"
set PYTHONPATH=%~dp0src

if not exist "venv\Scripts\python.exe" (
    echo [XATO] venv\Scripts\python.exe topilmadi! Virtual muhitni tekshiring.
    pause
    exit /b 1
)

echo ============================================================================
echo   NSO QUANT ALPHA — STAGE 4 OPERATOR BOSHQARUV MARKAZI ISHGA TUSHMOQDA...
echo   Sukut bo'yicha xavfsiz rejim: SHADOW MODE (Virtual sinov, real order yo'q)
echo ============================================================================

start "" "venv\Scripts\pythonw.exe" "src\gui\control_center.py"
exit /b 0
