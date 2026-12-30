@echo off
setlocal enabledelayedexpansion

echo Building Baymax Engine (clean-room C11) for Windows...

where gcc >nul 2>nul
if %ERRORLEVEL%==0 (
    echo [MinGW] Compiling baymax_engine.exe...
    gcc -std=c11 -O3 -march=native -fno-math-errno -fno-trapping-math -pthread -Wall -Wextra -Werror -Wno-unused-parameter baymax_engine.c -o baymax_engine.exe -lm -pthread -lws2_32
    if !ERRORLEVEL!==0 (
        echo Built baymax_engine.exe successfully.
        exit /b 0
    )
    exit /b !ERRORLEVEL!
)

where cl >nul 2>nul
if %ERRORLEVEL%==0 (
    echo [MSVC] Compiling baymax_engine.exe...
    cl /nologo /O2 /std:c11 /W3 baymax_engine.c /Fe:baymax_engine.exe /link ws2_32.lib
    exit /b !ERRORLEVEL!
)

echo Error: No C compiler found (install MinGW-w64 gcc or Visual Studio Build Tools cl.exe).
echo Optional NVIDIA CUDA build:
echo   nvcc -O3 -arch=native -DBXE_USE_CUDA -c bxe_cuda.cu -o bxe_cuda.o
exit /b 1
