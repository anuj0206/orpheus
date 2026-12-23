@echo off
call "%ProgramFiles(x86)%\Microsoft Visual Studio\18\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=x64 || exit /b 1
cd /d "%~dp0"
set "NAE=..\..\neural-audio-inference-engine"
cl /nologo /EHsc /std:c++20 /O2 /I"%NAE%\include" /I"%NAE%\build\_deps\json-src\include" inspect.cpp "%NAE%\src\core\weights.cpp" /Fe:inspect.exe || exit /b 1
inspect.exe ..\piano.safetensors

