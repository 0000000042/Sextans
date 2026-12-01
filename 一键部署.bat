@echo off
chcp 65001 >nul
title Sextans - one-click install
rem Any failure pauses so the message stays readable; with arguments (scripted use) it does not.
echo ==================================================
echo    Sextans  one-click install / update
echo    Source checkout: Python 3.11-3.14 x64. Release: no Python needed.
echo ==================================================
echo.
set "PS1=%~dp0deploy.ps1"
if exist "%PS1%" goto run
set "PS1=%TEMP%\Sextans_deploy.ps1"
if exist "%PS1%" del /q "%PS1%"
echo Downloading installer script...
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/0000000042/Sextans/releases/latest/download/deploy.ps1' -OutFile '%PS1%'"
if exist "%PS1%" goto run
echo.
echo Download failed. Check your internet connection and run this file again.
set "RC=1"
goto fail
:run
powershell -NoProfile -ExecutionPolicy Bypass -File "%PS1%" %*
set "RC=%ERRORLEVEL%"
if "%RC%"=="0" exit /b 0
:fail
if "%~1"=="" pause
exit /b %RC%
