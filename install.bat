@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"
title CCTV YOLO - Instalacion

echo ==========================================================
echo   CCTV YOLO + Dashboard Astro - Instalacion
echo ==========================================================
echo.

REM ---------------------------------------------------------- 1. Buscar Python 3.10-3.12
set "PY="
for %%V in (3.12 3.11 3.10) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import sys; exit(0 if (3,10)<=sys.version_info[:2]<=(3,12) else 1)" >nul 2>&1 && set "PY=python"
)

if not defined PY (
    echo [1/6] No se encontro Python 3.10-3.12. Instalando Python 3.12 con winget...
    winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
    if errorlevel 1 (
        echo.
        echo [ERROR] No se pudo instalar Python automaticamente.
        echo Instalalo a mano desde https://www.python.org/downloads/release/python-3120/
        echo marcando "Add python.exe to PATH", y vuelve a ejecutar install.bat
        pause
        exit /b 1
    )
    set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    if not exist "!PY!" (
        echo Python instalado. Cierra esta ventana y vuelve a ejecutar install.bat
        pause
        exit /b 0
    )
    set PY="!PY!"
)
echo [1/6] Python: %PY%

REM ---------------------------------------------------------- 2. Entorno virtual
if not exist ".venv\Scripts\python.exe" (
    echo [2/6] Creando entorno virtual .venv ...
    %PY% -m venv .venv
    if errorlevel 1 ( echo [ERROR] No se pudo crear el entorno virtual. & pause & exit /b 1 )
) else (
    echo [2/6] Entorno virtual ya existe.
)
set "VPY=.venv\Scripts\python.exe"
"%VPY%" -m pip install --upgrade pip --quiet

REM ---------------------------------------------------------- 3. PyTorch (GPU NVIDIA o CPU)
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo [3/6] No se detecto GPU NVIDIA: instalando PyTorch para CPU ...
    "%VPY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
) else (
    echo [3/6] GPU NVIDIA detectada: instalando PyTorch con CUDA ^(~2.5 GB^) ...
    "%VPY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
)
if errorlevel 1 ( echo [ERROR] Fallo la instalacion de PyTorch. Revisa tu conexion. & pause & exit /b 1 )

REM ---------------------------------------------------------- 4. Dependencias Python + modelo
echo [4/6] Instalando dependencias de CCTV YOLO ...
"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 ( echo [ERROR] Fallo la instalacion de dependencias. & pause & exit /b 1 )

if not exist "yolo11n.pt" (
    echo Descargando modelo yolo11n.pt ...
    "%VPY%" -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
)

REM ---------------------------------------------------------- 5 y 6. Dashboard Astro (Node.js >= 22)
if exist "dashboard\package.json" (
    set "NODE_OK="
    node -e "process.exit(parseInt(process.versions.node.split('.')[0],10)>=22?0:1)" >nul 2>&1 && set "NODE_OK=1"
    if not defined NODE_OK (
        echo [5/6] Instalando Node.js LTS con winget ^(requerido para el Dashboard Astro^)...
        winget install -e --id OpenJS.NodeJS.LTS --accept-package-agreements --accept-source-agreements
        if errorlevel 1 (
            echo [ERROR] No se pudo instalar Node.js automaticamente.
            echo Instalalo desde https://nodejs.org/ ^(version 22+^) y vuelve a ejecutar install.bat
            pause
            exit /b 1
        )
        set "PATH=%ProgramFiles%\nodejs;%LOCALAPPDATA%\Programs\nodejs;%PATH%"
        node -e "process.exit(parseInt(process.versions.node.split('.')[0],10)>=22?0:1)" >nul 2>&1 || (
            echo Node.js instalado. Cierra esta ventana y vuelve a ejecutar install.bat
            pause
            exit /b 0
        )
    ) else (
        echo [5/6] Node.js OK.
    )

    echo [6/6] Instalando y compilando Dashboard Astro ...
    pushd dashboard
    call npm install
    if errorlevel 1 ( popd & echo [ERROR] Fallo npm install en dashboard. & pause & exit /b 1 )
    call npm run build
    if errorlevel 1 ( popd & echo [ERROR] Fallo npm run build en dashboard. & pause & exit /b 1 )
    popd
)

echo.
"%VPY%" -c "import torch; print('Dispositivo:', 'GPU ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
echo.
echo ==========================================================
echo   Instalacion completa. Ejecuta  start.bat  para abrir todo.
echo ==========================================================
pause
