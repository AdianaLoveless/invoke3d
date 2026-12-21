@echo off
setlocal
title 3D Studio for Invoke - Local setup
set "studio_python=%~dp0..\..\.venv\Scripts\python.exe"
if not exist "%studio_python%" goto launcher
"%studio_python%" -I -B -X utf8 "%~dp0configure.py" --interactive
goto finish
:launcher
where py.exe >nul 2>&1
if errorlevel 1 goto missing
py.exe -3.12 -I -B -X utf8 "%~dp0configure.py" --interactive
goto finish
:missing
echo Use Python 3.12 to run configure.py --interactive. See docs\SETUP.md.
pause
exit /b 2
:finish
set "result=%ERRORLEVEL%"
pause
exit /b %result%
