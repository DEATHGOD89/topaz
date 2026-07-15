@echo off
REM install_models.bat - Download the Real-ESRGAN weights into .\models\.
REM
REM Usage:
REM   install_models.bat              REM download required + anime
REM   install_models.bat --gfpgan     REM also download GFPGAN
REM   install_models.bat --force      REM re-download even if present

setlocal EnableDelayedExpansion

set "SCRIPT_DIR=%~dp0"
set "MODELS_DIR=%SCRIPT_DIR%models"
if not exist "%MODELS_DIR%" mkdir "%MODELS_DIR%"

set "GENERAL_URL=https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
set "ANIME_URL=https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
set "GFPGAN_URL=https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth"

set "INCLUDE_GFPGAN=no"
set "FORCE=no"

for %%a in (%*) do (
    if /I "%%a"=="--gfpgan" set "INCLUDE_GFPGAN=yes"
    if /I "%%a"=="--force"  set "FORCE=yes"
    if /I "%%a"=="--help" (
        echo Usage: %~nx0 [--gfpgan] [--force]
        exit /b 0
    )
)

where curl >nul 2>nul
if %ERRORLEVEL%==0 (
    set "DOWNLOADER=curl"
) else (
    where powershell >nul 2>nul
    if %ERRORLEVEL%==0 (
        set "DOWNLOADER=powershell"
    ) else (
        echo ERROR: neither curl nor PowerShell is available.
        exit /b 1
    )
)

echo Using downloader: %DOWNLOADER%

call :download "%GENERAL_URL%" "%MODELS_DIR%\RealESRGAN_x4plus.pth"
if errorlevel 1 exit /b 1
call :download "%ANIME_URL%"   "%MODELS_DIR%\RealESRGAN_x4plus_anime_6B.pth"
if errorlevel 1 exit /b 1

if /I "%INCLUDE_GFPGAN%"=="yes" (
    call :download "%GFPGAN_URL%" "%MODELS_DIR%\GFPGANv1.4.pth"
    if errorlevel 1 exit /b 1
)

echo.
echo Models in %MODELS_DIR%:
dir /b "%MODELS_DIR%\*.pth" 2>nul
endlocal
exit /b 0

:download
set "URL=%~1"
set "DEST=%~2"

if exist "%DEST%" if /I not "%FORCE%"=="yes" (
    echo [skip] %DEST% already exists
    exit /b 0
)

echo [get ] %URL%
if /I "%DOWNLOADER%"=="curl" (
    curl -L --fail -o "%DEST%" "%URL%"
) else (
    powershell -NoProfile -Command "try { (New-Object System.Net.WebClient).DownloadFile('%URL%', '%DEST%') } catch { exit 1 }"
)

if errorlevel 1 (
    echo [fail] download failed for %DEST%
    exit /b 1
)
echo [done] %~nx2
exit /b 0