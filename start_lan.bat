@echo off
chcp 65001 >nul
cd /d "%~dp0"
title CCTV YOLO (red local)
if not exist ".venv\Scripts\python.exe" (
    echo La aplicacion no esta instalada. Ejecuta primero install.bat
    pause
    exit /b 1
)

echo Direcciones IP de esta PC ^(para abrir desde otros equipos^):
ipconfig | findstr /i "IPv4"
echo   - CCTV YOLO : http://IP-DE-ESTA-PC:7860
echo   - Dashboard : http://IP-DE-ESTA-PC:4321
echo ^(Si no conecta desde otro equipo, permite Python y Node en el Firewall de Windows.^)
echo.

if exist "dashboard\dist\server\entry.mjs" (
    netstat -ano | findstr ":4321 " | findstr "LISTENING" >nul 2>&1
    if errorlevel 1 (
        start "CCTV YOLO - Dashboard Astro" /min cmd /c "cd /d "%~dp0dashboard" && set HOST=0.0.0.0&& set PORT=4321&& node dist\server\entry.mjs"
        timeout /t 2 /nobreak >nul
    )
    start "" "http://localhost:4321"
)

".venv\Scripts\python.exe" app.py --host 0.0.0.0 --inbrowser %*
if errorlevel 1 pause
