@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 py -3.12 -m venv .venv || goto failed
)
if not exist .venv\bankrisk-ready (
 .venv\Scripts\python.exe -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu || goto failed
 .venv\Scripts\python.exe -m pip install -r requirements.txt || goto failed
 echo ready > .venv\bankrisk-ready
)
if not exist run\config.json .venv\Scripts\python.exe train.py --out run || goto failed
if not exist run\capacity.csv .venv\Scripts\python.exe audit.py run || goto failed
.venv\Scripts\python.exe -m streamlit run dashboard.py --server.address 127.0.0.1 --browser.gatherUsageStats false
exit /b
:failed
echo Check your Python 3.12 installation, internet connection and pip output above.
pause
exit /b 1
