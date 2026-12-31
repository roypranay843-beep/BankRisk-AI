@echo off
setlocal
cd /d "%~dp0"
docker info >nul 2>&1
if errorlevel 1 (
 echo Start Docker Desktop in Linux container mode, then try again.
 pause
 exit /b 1
)
docker compose --profile training config --quiet || goto failed
docker compose build api || goto failed
docker compose run --rm --no-deps train python -c "from pathlib import Path; import sys; sys.exit(0 if Path('/app/state/run/config.json').is_file() else 1)"
if errorlevel 1 (
 docker compose run --rm --no-deps train || goto failed
)
docker compose up -d --no-build --wait --wait-timeout 150 api dashboard || goto failed
docker compose exec -T -e DASHBOARD_URL=http://dashboard:8501 api python smoke.py || goto failed
echo Dashboard at http://127.0.0.1:8501
echo API at http://127.0.0.1:8000/docs
echo Stop both with docker compose down from this folder.
start "" http://127.0.0.1:8501
pause
exit /b 0
:failed
echo Docker checks failed. Review the output above.
docker compose logs --tail 50 api dashboard
pause
exit /b 1
