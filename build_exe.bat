@echo off
rem Build Sextans.exe with PyInstaller (Windows, Python 3.10+). Output: dist\Sextans\
cd /d "%~dp0"
python -m pip install -r requirements.txt pyinstaller || goto :err
python -m PyInstaller --noconfirm --windowed --name Sextans --icon src\icon.ico --paths src --add-data "src\thumbnail32.npz;." --exclude-module matplotlib --exclude-module scipy --exclude-module pandas src\main.py || goto :err
copy /y label_map.json dist\Sextans\ >nul
copy /y *.txt dist\Sextans\ >nul
echo Done: dist\Sextans\Sextans.exe
exit /b 0
:err
echo Build failed.
pause
exit /b 1
