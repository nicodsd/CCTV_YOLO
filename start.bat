@echo off
chcp 65001 >nul
cd /d "%~dp0"
title CCTV YOLO
if not exist ".venv\Scripts\python.exe" (
    echo La aplicacion no esta instalada. Ejecuta primero install.bat
    pause
    exit /b 1
)

if exist "dashboard\dist\server\entry.mjs" (
    netstat -ano | findstr ":4321 " | findstr "LISTENING" >nul 2>&1
    if errorlevel 1 (
        echo Iniciando Dashboard Astro en http://localhost:4321 ...
        start "CCTV YOLO - Dashboard Astro" /min cmd /c "cd /d "%~dp0dashboard" && set HOST=0.0.0.0&& set PORT=4321&& node dist\server\entry.mjs"
        timeout /t 2 /nobreak >nul
    ) else (
        echo Dashboard Astro ya estaba corriendo en http://localhost:4321
    )
    start "" "http://localhost:4321"
)

echo Iniciando CCTV YOLO en http://127.0.0.1:7860 ...
echo Para cerrar todo, ejecuta stop.bat o cierra las ventanas.
echo.
".venv\Scripts\python.exe" app.py --inbrowser %*
if errorlevel 1 pause
