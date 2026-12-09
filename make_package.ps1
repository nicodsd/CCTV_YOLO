# Genera dist\CCTV_YOLO.zip listo para copiar a otra computadora (incluye CCTV_YOLO + Dashboard Astro).
# Uso:  powershell -ExecutionPolicy Bypass -File make_package.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$files = @(
    "app.py", "cctv_core.py", "cctv_multi_input.py", "requirements.txt",
    "install.bat", "start.bat", "start_lan.bat", "stop.bat", "LEEME.txt", "README.md"
)
if (Test-Path "yolo11n.pt") { $files += "yolo11n.pt" }   # evita descargarlo en la otra PC

$stage = Join-Path $env:TEMP "CCTV_YOLO_pkg\CCTV_YOLO"
if (Test-Path (Split-Path $stage)) { Remove-Item -Recurse -Force (Split-Path $stage) }
New-Item -ItemType Directory -Force $stage | Out-Null
foreach ($f in $files) {
    if (-not (Test-Path $f)) { throw "Falta el archivo: $f" }
    Copy-Item $f $stage
}

# Incluir Dashboard Astro (luciano-dashboard) sin node_modules/.git/dist/.astro/data
$dashSrc = Join-Path (Split-Path $PSScriptRoot -Parent) "luciano-dashboard"
if (Test-Path $dashSrc) {
    $dashDst = Join-Path $stage "dashboard"
    $exclude = @("node_modules", ".git", ".astro", "dist", "data")
    Get-ChildItem $dashSrc -Recurse -Force | Where-Object {
        $rel = $_.FullName.Substring($dashSrc.Length).TrimStart('\')
        $top = $rel.Split('\')[0]
        -not ($exclude -contains $top)
    } | ForEach-Object {
        $target = Join-Path $dashDst $_.FullName.Substring($dashSrc.Length).TrimStart('\')
        if ($_.PSIsContainer) {
            New-Item -ItemType Directory -Force $target | Out-Null
        } else {
            New-Item -ItemType Directory -Force (Split-Path $target) | Out-Null
            Copy-Item $_.FullName $target
        }
    }
}

New-Item -ItemType Directory -Force "dist" | Out-Null
$zip = Join-Path (Resolve-Path "dist") "CCTV_YOLO.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Compress-Archive -Path $stage -DestinationPath $zip
Remove-Item -Recurse -Force (Split-Path $stage)

$mb = [math]::Round((Get-Item $zip).Length / 1MB, 1)
Write-Host "Paquete creado: $zip ($mb MB)"
