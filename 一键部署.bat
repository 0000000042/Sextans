@echo off
chcp 65001 >nul
title Sextans - one-click install
echo ==================================================
echo    Sextans  one-click install / update
echo    Source checkout: Python 3.12 x64. Offline suite: runtime included.
echo ==================================================
echo.
set "PS1=%~dp0deploy.ps1"
if exist "%PS1%" goto run
set "PS1=%TEMP%\Sextans_deploy.ps1"
if exist "%PS1%" del /q "%PS1%"
echo Downloading installer script...
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/0000000042/Sextans/releases/latest/download/deploy.ps1' -OutFile '%PS1%'"
if not exist "%PS1%" (
  echo.
  echo Download failed. Check your internet connection and run this file again.
  goto end
)
:run
powershell -NoProfile -ExecutionPolicy Bypass -File "%PS1%" %*
exit /b %errorlevel%
:end
echo.
pause
