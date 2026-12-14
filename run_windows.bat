@echo off
REM One-click setup + start for Windows. Requires Python 3.10, 3.11 or 3.12.
cd /d %~dp0
if not exist .venv (
    echo Creating virtual environment...
    py -3.11 -m venv .venv || py -3.10 -m venv .venv || py -3.12 -m venv .venv || python -m venv .venv
)
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt || goto :error
python app.py
goto :eof
:error
echo.
echo Installation failed - see README.md "Troubleshooting".
pause
