@echo off
rem Starts the mock server for designing the page without the model (http://127.0.0.1:8765). Close this window to stop it.
cd /d "%~dp0"
where py >/dev/null 2>/dev/null && (py mock_server.py %*) || (python mock_server.py %*)
pause
