@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo GNet9 - Python .venv required. See README.md
    popd
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 main.py --menu
set "result=%errorlevel%"
popd
pause
exit /b %result%
