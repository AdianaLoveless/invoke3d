@echo off
setlocal
rem Rebuild the CPU simplifier from unmodified meshoptimizer v1.0 sources.
rem Pass a folder containing meshoptimizer.h and simplifier.cpp.
set "src=%~f1"
if "%~1"=="" set "src=%~dp0meshoptimizer"
if not exist "%src%\meshoptimizer.h" goto :missing
if not exist "%src%\simplifier.cpp" goto :missing
if /i "%VSCMD_ARG_TGT_ARCH%"=="x64" goto :build
set "vswhere=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%vswhere%" goto :missing
for /f "usebackq delims=" %%i in (`"%vswhere%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "vs=%%i"
if not exist "%vs%\VC\Auxiliary\Build\vcvars64.bat" goto :missing
call "%vs%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
:build
pushd "%~dp0"
cl.exe /nologo /std:c++17 /O2 /EHsc /W3 /MT /LD /DNDEBUG /Fo:"%TEMP%\Invoke3D_proxy.obj" /Fe:"proxy_meshopt.dll" "%src%\simplifier.cpp" /link /EXPORT:meshopt_simplifyWithAttributes /IMPLIB:"%TEMP%\Invoke3D_proxy.lib" /INCREMENTAL:NO /Brepro
set "build_status=%ERRORLEVEL%"
popd
exit /b %build_status%
:missing
echo Expected the MSVC x64 tools and proxy_build.cmd ^<source-dir^>.
echo Get src/meshoptimizer.h and src/simplifier.cpp from https://github.com/zeux/meshoptimizer/tree/v1.0
exit /b 2
