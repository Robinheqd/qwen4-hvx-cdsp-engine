@echo off
setlocal enabledelayedexpansion

REM ===========================================================================
REM scripts\m2_pack.bat - Pack .q4bin weights & run Milestone 2 loader verify
REM Usage:
REM   scripts\m2_pack.bat                                      (synthetic test .q4bin)
REM   scripts\m2_pack.bat C:\path\to\Qwen4-35B-A3B [args]      (local HF safetensors dir)
REM   scripts\m2_pack.bat org/repo-id [--dry-run] [args]       (stream HF repo 1 shard at a time)
REM ===========================================================================

cd /d "%~dp0\.."

if "%ANDROID_NDK_HOME%"=="" set "ANDROID_NDK_HOME=%NDK_ROOT%"
if "%ANDROID_NDK_HOME%"=="" (
    echo [ERROR] ANDROID_NDK_HOME ^(or NDK_ROOT^) environment variable is not set.
    echo         Download Android NDK r27+ and set ANDROID_NDK_HOME to its root directory.
    exit /b 1
)
if "%HEXAGON_SDK_ROOT%"=="" (
    echo [ERROR] HEXAGON_SDK_ROOT environment variable is not set.
    echo         Install Qualcomm Hexagon SDK 6.x via Qualcomm Package Manager and set HEXAGON_SDK_ROOT.
    exit /b 1
)
set "NDK_CC=%ANDROID_NDK_HOME%\toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android35-clang.cmd"
set "QAIC=%HEXAGON_SDK_ROOT%\ipc\fastrpc\qaic\WinNT\qaic.exe"
if "%DEVICE_DIR%"=="" set "DEVICE_DIR=/data/local/tmp/qwen4_engine"

if not exist "build" mkdir "build"
if not exist "build\gen" mkdir "build\gen"

REM ---------------------------------------------------------------------------
REM Step 1: Pack weights into build\weights.q4bin (or dry-run HF inspection)
REM ---------------------------------------------------------------------------
if "%~1"=="" (
    echo [M2] [1/4] Generating synthetic 4-layer hybrid .q4bin...
    python tools\pack_weights.py --synthetic --out build\weights.q4bin
) else (
    set "ARG1=%~1"
    if not "!ARG1:/=!"=="!ARG1!" (
        if /I "%~2"=="--dry-run" (
            echo [M2] Dry-run inspection of HF repo "%~1"...
            python tools\pack_weights.py --dry-run-hf "%~1" %3 %4 %5
            exit /b !errorlevel!
        )
        echo [M2] [1/4] Streaming HF repo "%~1" shard-by-shard into build\weights.q4bin...
        python tools\pack_weights.py --stream-hf "%~1" --out build\weights.q4bin %2 %3 %4 %5
    ) else (
        echo [M2] [1/4] Packing local Hugging Face safetensors from "%~1"...
        python tools\pack_weights.py --input "%~1" --out build\weights.q4bin %2 %3 %4 %5
    )
)
if errorlevel 1 (
    echo [ERROR] pack_weights.py failed.
    exit /b 1
)

REM ---------------------------------------------------------------------------
REM Step 2: Ensure QAIC stub exists & build ARM64 host with host\model_loader.c
REM ---------------------------------------------------------------------------
if not exist "build\gen\qwen4_dsp_stub.c" (
    echo [M2] Generating FastRPC stub via qaic.exe...
    "%QAIC%" -mdll -o build\gen -I"%HEXAGON_SDK_ROOT%\incs" -I"%HEXAGON_SDK_ROOT%\incs\stddef" -Idsp dsp\qwen4_dsp.idl
    if errorlevel 1 exit /b 1
)

echo [M2] [2/4] Building Android ARM64 host (build\qwen4_host)...
set "HOST_CFLAGS=-std=c11 -O3 -march=armv8.2-a+dotprod+fp16 -fPIE -pie -Wall -Wextra -Wno-unused-parameter -D_GNU_SOURCE -D__LA_FLAG -Wl,-z,max-page-size=16384"
set "HOST_INCS=-Ibuild\gen -Ihost -isystem "%HEXAGON_SDK_ROOT%\incs" -isystem "%HEXAGON_SDK_ROOT%\incs\stddef""

call "%NDK_CC%" %HOST_CFLAGS% %HOST_INCS% ^
  host\main.c ^
  host\fastrpc_bridge.c ^
  host\model_loader.c ^
  host\forward.c ^
  host\tokenizer.c ^
  host\http_server.c ^
  build\gen\qwen4_dsp_stub.c ^
  -ldl -llog -lm ^
  -o build\qwen4_host
if errorlevel 1 (
    echo [ERROR] Failed to build build\qwen4_host
    exit /b 1
)

REM ---------------------------------------------------------------------------
REM Step 3: Push host binary and weights.q4bin to S25 Ultra
REM ---------------------------------------------------------------------------
echo [M2] [3/4] Pushing host binary and weights.q4bin to S25 Ultra...
adb get-state 1>nul 2>nul
if errorlevel 1 (
    echo [ERROR] No Android device detected over ADB.
    exit /b 1
)

adb shell "mkdir -p %DEVICE_DIR%"
if errorlevel 1 exit /b 1

adb push build\qwen4_host %DEVICE_DIR%/qwen4_host
if errorlevel 1 exit /b 1

adb push build\weights.q4bin %DEVICE_DIR%/weights.q4bin
if errorlevel 1 exit /b 1

adb shell "chmod 755 %DEVICE_DIR%/qwen4_host"
if errorlevel 1 exit /b 1

REM ---------------------------------------------------------------------------
REM Step 4: Execute on-device .q4bin loader & CRC32 / VmRSS verification
REM ---------------------------------------------------------------------------
echo [M2] [4/4] Running on-device .q4bin verification...
adb shell "cd %DEVICE_DIR% && export LD_LIBRARY_PATH=/vendor/lib64:/system/vendor/lib64:%DEVICE_DIR% && export DSP_LIBRARY_PATH='%DEVICE_DIR%;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp' && export ADSP_LIBRARY_PATH='%DEVICE_DIR%;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp' && ./qwen4_host --verify-model %DEVICE_DIR%/weights.q4bin --verify-crc"
if errorlevel 1 (
    echo [FAIL] Milestone 2 verification failed on device.
    exit /b 1
)

echo [PASS] Milestone 2 completed successfully!
exit /b 0
