@echo off
chcp 65001 >nul
title Sextans - one-click install
echo ==================================================
echo    Sextans  one-click install / update
echo    No Python, no admin rights needed. Just wait.
echo ==================================================
echo.
set "PS1=%~dp0deploy.ps1"
if not exist "%PS1%" set "PS1=%TEMP%\Sextans_deploy.ps1"
if not exist "%~dp0deploy.ps1" powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri 'https://raw.githubusercontent.com/0000000042/Sextans/main/deploy.ps1' -OutFile '%TEMP%\Sextans_deploy.ps1'"
powershell -NoProfile -ExecutionPolicy Bypass -File "%PS1%"
echo.
pause
