@echo off
echo ===================================================
echo  C-Sutra v11.0.0 Full-Power Windows EXE Builder
echo ===================================================
python -m pip install --upgrade pip pyinstaller
python -m pip install -e .
python -m pip install opencv-python
pyinstaller --noconfirm --onefile --name sutra --collect-all sutra --collect-all numpy --collect-all matplotlib --collect-all openpyxl --collect-all pypdf --collect-all bs4 --collect-all PIL sutra.py
echo.
if exist dist\sutra.exe (
    echo SUCCESS! Full-power binary ready: dist\sutra.exe
    dist\sutra.exe --version
) else (
    echo Build failed. Check errors above.
)
pause
