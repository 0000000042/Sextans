@echo off
rem Build Sextans.exe with PyInstaller (Windows x64, Python 3.11-3.14). Output: dist\Sextans\
cd /d "%~dp0"
rem The CPU-only onnxruntime and onnxruntime-directml share one package folder: remove both, then install.
python -m pip uninstall -y onnxruntime onnxruntime-directml >nul 2>&1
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
