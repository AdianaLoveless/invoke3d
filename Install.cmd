@echo off
setlocal EnableExtensions DisableDelayedExpansion
title 3D Studio for Invoke - Standalone setup
set "studio_setup=%~dp0installer\setup.py"
set "studio_mode="
if "%~1"=="" set "studio_mode=--interactive"
set "studio_python=%~dp0..\..\.venv\Scripts\python.exe"
if not exist "%studio_python%" goto launcher
"%studio_python%" -I -B -c "import sys,venv,ensurepip;sys.exit(sys.version_info[:2]!=(3,12) or sys.maxsize<=2**32)" >nul 2>&1
if errorlevel 1 goto launcher
"%studio_python%" -I -B -u -X utf8 "%studio_setup%" %studio_mode% %*
goto finish
:launcher
py.exe -3.12 -I -B -c "import venv,ensurepip" >nul 2>&1
if errorlevel 1 goto system
py.exe -3.12 -I -B -u -X utf8 "%studio_setup%" %studio_mode% %*
goto finish
:system
python.exe -I -B -c "import sys,venv,ensurepip;sys.exit(sys.version_info[:2]!=(3,12) or sys.maxsize<=2**32)" >nul 2>&1
if errorlevel 1 goto missing
python.exe -I -B -u -X utf8 "%studio_setup%" %studio_mode% %*
goto finish
:missing
echo Install Python 3.12 x64 from python.org with pip and the Python launcher.
echo Then run Install.cmd again. See docs\STANDALONE.md.
if defined studio_mode pause
exit /b 2
:finish
set "result=%ERRORLEVEL%"
if defined studio_mode pause
exit /b %result%
