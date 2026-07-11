@echo off
rem Development launcher — requires conda env 'mar'
call conda activate mar 2>nul || (
    echo Please install dependencies: pip install -r requirements.txt
    pause
    exit /b 1
)
start "" pythonw.exe "%~dp0app_qfluent.py"
