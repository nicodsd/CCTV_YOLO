@echo off
chcp 65001 >nul
title Detener CCTV YOLO y Dashboard
echo Deteniendo procesos en puertos 7860 ^(CCTV YOLO^) y 4321 ^(Dashboard Astro^)...
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 7860,4321 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue; Write-Host ('Detenido PID ' + $_) }"
echo Listo.
timeout /t 2 >nul
