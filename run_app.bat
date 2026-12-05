@echo off
REM Double-click to install requirements and start the DSS app.
REM All setup output is saved to run_log.txt in this folder.
cd /d "%~dp0"
set LOG=run_log.txt
echo ===== %date% %time% ===== > %LOG%

set PY=
where py >nul 2>&1 && set PY=py
if not defined PY (
  where python >nul 2>&1 && set PY=python
)
if not defined PY (
  echo [ERROR] Python not found. Install Python 3.10+ from python.org and tick "Add python.exe to PATH". >> %LOG%
  type %LOG%
  pause
  exit /b 1
)

echo Using: %PY% >> %LOG%
where py >> %LOG% 2>&1
where python >> %LOG% 2>&1
%PY% --version >> %LOG% 2>&1

echo Installing requirements (this can take a few minutes)...
%PY% -m pip install --upgrade pip >> %LOG% 2>&1
%PY% -m pip install -r requirements.txt >> %LOG% 2>&1
if errorlevel 1 (
  echo [ERROR] pip install failed. >> %LOG%
  type %LOG%
  pause
  exit /b 1
)
%PY% -c "import pandas, sklearn, streamlit, altair; print('libs OK', streamlit.__version__)" >> %LOG% 2>&1
if errorlevel 1 (
  type %LOG%
  pause
  exit /b 1
)

echo Starting app at http://localhost:8501 ...
start "" /min cmd /c "timeout /t 8 >nul & start http://localhost:8501"
%PY% -m streamlit run app.py --server.headless true --browser.gatherUsageStats false 2>> %LOG%
type %LOG%
pause
