@echo off
setlocal
rem Rebuild the Win64 CPU texture worker from a Visual Studio developer prompt
rem or from an ordinary cmd prompt if the MSVC C++ workload is installed.
if /i "%VSCMD_ARG_TGT_ARCH%"=="x64" goto :build
set "vswhere=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%vswhere%" goto :missing
for /f "usebackq delims=" %%i in (`"%vswhere%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "vs=%%i"
if not exist "%vs%\VC\Auxiliary\Build\vcvars64.bat" goto :missing
call "%vs%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
:build
pushd "%~dp0"
cl.exe /nologo /std:c++17 /O2 /EHsc /W4 /MT /LD /utf-8 /D_CRT_SECURE_NO_WARNINGS /Fo:"%TEMP%\Invoke3D_texture_native.obj" /Fe:"texture_native.dll" texture_native.cpp /link /IMPLIB:"%TEMP%\Invoke3D_texture_native.lib" /INCREMENTAL:NO /Brepro
set "build_status=%ERRORLEVEL%"
popd
exit /b %build_status%
:missing
echo Install the MSVC x64 C++ tools and Windows SDK before rebuilding texture_native.dll.
exit /b 2
