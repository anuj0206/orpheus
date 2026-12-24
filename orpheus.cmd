@echo off
setlocal
set "root=%~dp0"
if exist "%root%build\cu134\bin\x64\cudart64_13.dll" set "PATH=%root%build\cu134\bin\x64;%PATH%"
if not defined ORPHEUS_MODEL set "ORPHEUS_MODEL=%root%build\piano-int8.safetensors"
if not exist "%root%build\native\release\orpheus.exe" (
    echo Build the Release CLI first. See docs\development.md. 1>&2
    exit /b 1
)
"%root%build\native\release\orpheus.exe" %*
exit /b %errorlevel%
