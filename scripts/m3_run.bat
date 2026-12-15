@echo off
setlocal enabledelayedexpansion

REM ===========================================================================
REM scripts\m3_run.bat - Build, Deploy & Verify Milestone 3 on Galaxy S25 Ultra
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
if "%HEXAGON_TOOLS_ROOT%"=="" (
    for /d %%D in ("%HEXAGON_SDK_ROOT%\tools\HEXAGON_Tools\*") do set "HEXAGON_TOOLS_ROOT=%%D\Tools"
)
if not exist "%HEXAGON_TOOLS_ROOT%\bin\hexagon-clang.exe" (
    echo [ERROR] hexagon-clang.exe not found under HEXAGON_TOOLS_ROOT="%HEXAGON_TOOLS_ROOT%".
    exit /b 1
)
set "NDK_CC=%ANDROID_NDK_HOME%\toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android35-clang.cmd"
set "QAIC=%HEXAGON_SDK_ROOT%\ipc\fastrpc\qaic\WinNT\qaic.exe"
set "HEX_CC=%HEXAGON_TOOLS_ROOT%\bin\hexagon-clang.exe"

if "%DEVICE_DIR%"=="" set "DEVICE_DIR=/data/local/tmp/qwen4_engine"

if not exist "build" mkdir "build"
if not exist "build\gen" mkdir "build\gen"

REM ---------------------------------------------------------------------------
REM Step 1: Ensure synthetic .q4bin exists & export PyTorch FP16/deq reference
REM ---------------------------------------------------------------------------
if not exist "build\weights.q4bin" (
    echo [M3] [1/6] Generating synthetic .q4bin...
    python tools\pack_weights.py --synthetic --out build\weights.q4bin
    if errorlevel 1 exit /b 1
)

echo [M3] [1/6] Exporting PyTorch reference logits (build\ref_logits.bin)...
python tools\verify_logits.py --export-ref --q4bin build\weights.q4bin --out build\ref_logits.bin
if errorlevel 1 (
    echo [ERROR] verify_logits.py --export-ref failed.
    exit /b 1
)

REM ---------------------------------------------------------------------------
REM Step 2: Compile FastRPC IDL with QAIC
REM ---------------------------------------------------------------------------
echo [M3] [2/6] Generating FastRPC stub/skel via qaic.exe...
"%QAIC%" ^
  -mdll ^
  -o build\gen ^
  -I"%HEXAGON_SDK_ROOT%\incs" ^
  -I"%HEXAGON_SDK_ROOT%\incs\stddef" ^
  -Idsp ^
  dsp\qwen4_dsp.idl
if errorlevel 1 (
    echo [ERROR] qaic.exe failed.
    exit /b 1
)

REM ---------------------------------------------------------------------------
REM Step 3: Compile & Link Hexagon v79 cDSP Skeleton (build\libqwen4_dsp_skel.so)
REM ---------------------------------------------------------------------------
echo [M3] [3/6] Building Hexagon v79 HVX skel (build\libqwen4_dsp_skel.so)...

set "HEX_CFLAGS=-mv79 -mhvx -mhvx-length=128B -O3 -std=gnu11 -G0 -fPIC -Wall -Wextra -Wno-unused-parameter -fno-zero-initialized-in-bss -fdata-sections -ffunction-sections"
set "HEX_INCS=-Ibuild\gen -Idsp -isystem "%HEXAGON_SDK_ROOT%\incs" -isystem "%HEXAGON_SDK_ROOT%\incs\stddef" -isystem "%HEXAGON_SDK_ROOT%\ipc\fastrpc\incs" -isystem "%HEXAGON_SDK_ROOT%\rtos\qurt\computev79\include" -isystem "%HEXAGON_SDK_ROOT%\rtos\qurt\computev79\include\qurt" -isystem "%HEXAGON_SDK_ROOT%\rtos\qurt\computev79\include\posix""

"%HEX_CC%" %HEX_CFLAGS% %HEX_INCS% -c build\gen\qwen4_dsp_skel.c -o build\qwen4_dsp_skel.o
if errorlevel 1 exit /b 1

"%HEX_CC%" %HEX_CFLAGS% %HEX_INCS% -c dsp\qwen4_dsp_imp.c -o build\qwen4_dsp_imp.o
if errorlevel 1 exit /b 1

"%HEX_CC%" %HEX_CFLAGS% %HEX_INCS% -c dsp\hvx_gemv.c -o build\hvx_gemv.o
if errorlevel 1 exit /b 1

"%HEX_CC%" %HEX_CFLAGS% %HEX_INCS% -c dsp\hvx_deltanet.c -o build\hvx_deltanet.o
if errorlevel 1 exit /b 1

"%HEX_CC%" ^
  -mv79 -G0 -fPIC -shared ^
  -Wl,-Bsymbolic -Wl,--no-threads -Wl,--build-id ^
  -Wl,-soname,libqwen4_dsp_skel.so ^
  -Wl,--wrap=malloc -Wl,--wrap=calloc -Wl,--wrap=free -Wl,--wrap=realloc -Wl,--wrap=memalign ^
  -Wl,-L"%HEXAGON_TOOLS_ROOT%\target\hexagon\lib\v79\G0\pic" ^
  -Wl,-L"%HEXAGON_TOOLS_ROOT%\target\hexagon\lib" ^
  -Wl,--start-group build\qwen4_dsp_skel.o build\qwen4_dsp_imp.o build\hvx_gemv.o build\hvx_deltanet.o -Wl,--end-group ^
  -lc -lm ^
  -o build\libqwen4_dsp_skel.so
if errorlevel 1 (
    echo [ERROR] Failed to link build\libqwen4_dsp_skel.so
    exit /b 1
)

REM ---------------------------------------------------------------------------
REM Step 4: Compile & Link Android ARM64 Host Binary (build\qwen4_host)
REM ---------------------------------------------------------------------------
echo [M3] [4/6] Building Android ARM64 host (build\qwen4_host)...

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
REM Step 5: Deploy & Execute Forward Verification + 64-Token Benchmark on S25 Ultra
REM ---------------------------------------------------------------------------
echo [M3] [5/6] Pushing binaries and weights.q4bin to S25 Ultra...

adb get-state 1>nul 2>nul
if errorlevel 1 (
    echo [ERROR] No Android device detected over ADB.
    exit /b 1
)

adb shell "mkdir -p %DEVICE_DIR%"
if errorlevel 1 exit /b 1

adb push build\libqwen4_dsp_skel.so %DEVICE_DIR%/libqwen4_dsp_skel.so
if errorlevel 1 exit /b 1

adb push build\qwen4_host %DEVICE_DIR%/qwen4_host
if errorlevel 1 exit /b 1

adb push build\weights.q4bin %DEVICE_DIR%/weights.q4bin
if errorlevel 1 exit /b 1

adb shell "chmod 755 %DEVICE_DIR%/qwen4_host && chmod 644 %DEVICE_DIR%/libqwen4_dsp_skel.so"
if errorlevel 1 exit /b 1

echo [M3] Running on-device forward pass verification + 64-token decode benchmark...
adb shell "cd %DEVICE_DIR% && export LD_LIBRARY_PATH=/vendor/lib64:/system/vendor/lib64:%DEVICE_DIR% && export DSP_LIBRARY_PATH='%DEVICE_DIR%;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp' && export ADSP_LIBRARY_PATH='%DEVICE_DIR%;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp' && ./qwen4_host --model %DEVICE_DIR%/weights.q4bin --forward-verify --dump-logits %DEVICE_DIR%/dsp_logits.bin --bench-tokens 64"
if errorlevel 1 (
    echo [FAIL] On-device Milestone 3 forward pass failed.
    exit /b 1
)

REM ---------------------------------------------------------------------------
REM Step 6: Pull dsp_logits.bin & verify cosine similarity + Top-1 against PyTorch
REM ---------------------------------------------------------------------------
echo [M3] [6/6] Pulling dsp_logits.bin and verifying against PyTorch reference...
adb pull %DEVICE_DIR%/dsp_logits.bin build\dsp_logits.bin
if errorlevel 1 exit /b 1

python tools\verify_logits.py --compare build\ref_logits.bin build\dsp_logits.bin
if errorlevel 1 (
    echo [FAIL] Logit verification failed.
    exit /b 1
)

echo [PASS] Milestone 3 completed successfully!
exit /b 0
