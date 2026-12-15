@echo off
setlocal enabledelayedexpansion

REM ===========================================================================
REM scripts\m4_serve.bat - Build, deploy & run Milestone 4 OpenAI API server
REM Usage:
REM   scripts\m4_serve.bat          (interactive server on http://127.0.0.1:8080/v1)
REM   scripts\m4_serve.bat --test   (automated parser unit test + HTTP/SSE smoke test)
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
set "TEST_MODE=0"
if /I "%~1"=="--test" set "TEST_MODE=1"

if not exist "build" mkdir "build"
if not exist "build\gen" mkdir "build\gen"

REM ---------------------------------------------------------------------------
REM Step 1: Compile FastRPC IDL + Hexagon v79 cDSP Skeleton
REM ---------------------------------------------------------------------------
echo [M4] [1/4] Generating FastRPC stub/skel via qaic.exe...
"%QAIC%" ^
  -mdll ^
  -o build\gen ^
  -I"%HEXAGON_SDK_ROOT%\incs" ^
  -I"%HEXAGON_SDK_ROOT%\incs\stddef" ^
  -Idsp ^
  dsp\qwen4_dsp.idl
if errorlevel 1 exit /b 1

echo [M4] [2/4] Building Hexagon v79 HVX skel (build\libqwen4_dsp_skel.so)...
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
if errorlevel 1 exit /b 1

REM ---------------------------------------------------------------------------
REM Step 2: Build Android ARM64 Host Server (build\qwen4_host)
REM ---------------------------------------------------------------------------
echo [M4] [3/4] Building Android ARM64 host server (build\qwen4_host)...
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
if errorlevel 1 exit /b 1

REM ---------------------------------------------------------------------------
REM Step 3: Push Binaries (+ tokenizer.json if present) & Forward tcp:8080
REM ---------------------------------------------------------------------------
echo [M4] [4/4] Deploying to S25 Ultra and forwarding tcp:8080...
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

if exist "build\weights.q4bin" (
    adb shell "test -f %DEVICE_DIR%/weights.q4bin" 2>nul
    if errorlevel 1 (
        adb push build\weights.q4bin %DEVICE_DIR%/weights.q4bin
        if errorlevel 1 exit /b 1
    )
)

if exist "tokenizer.json" (
    adb push tokenizer.json %DEVICE_DIR%/tokenizer.json
)

adb shell "chmod 755 %DEVICE_DIR%/qwen4_host && chmod 644 %DEVICE_DIR%/libqwen4_dsp_skel.so"
if errorlevel 1 exit /b 1

adb forward tcp:8080 tcp:8080
if errorlevel 1 exit /b 1

if "%TEST_MODE%"=="0" (
    echo [M4] Starting Qwen4 OpenAI API server on http://127.0.0.1:8080/v1 - Press Ctrl+C to stop
    adb shell "cd %DEVICE_DIR% && export LD_LIBRARY_PATH=/vendor/lib64:/system/vendor/lib64:%DEVICE_DIR% && export DSP_LIBRARY_PATH='%DEVICE_DIR%;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp' && export ADSP_LIBRARY_PATH='%DEVICE_DIR%;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp' && ./qwen4_host --model %DEVICE_DIR%/weights.q4bin --serve --port 8080 --ctx 16384"
    exit /b %errorlevel%
)

REM ---------------------------------------------------------------------------
REM Automated Milestone 4 Test Mode (--test)
REM ---------------------------------------------------------------------------
echo [M4] Running split-tag stream parser unit test on S25 Ultra...
adb shell "cd %DEVICE_DIR% && ./qwen4_host --test-parser"
if errorlevel 1 (
    echo [FAIL] Split-tag stream parser unit test failed.
    exit /b 1
)

echo [M4] Launching background server on S25 Ultra for HTTP/SSE smoke test...
adb shell "killall -9 qwen4_host 2>/dev/null; sleep 1; rm -f %DEVICE_DIR%/server.log; true"
adb shell "nohup sh -c 'cd %DEVICE_DIR% && export LD_LIBRARY_PATH=/vendor/lib64:/system/vendor/lib64:%DEVICE_DIR% && export DSP_LIBRARY_PATH=%DEVICE_DIR%\;/vendor/dsp/cdsp\;/vendor/lib/rfsa/adsp && export ADSP_LIBRARY_PATH=%DEVICE_DIR%\;/vendor/dsp/cdsp\;/vendor/lib/rfsa/adsp && exec ./qwen4_host --model %DEVICE_DIR%/weights.q4bin --serve --port 8080 --ctx 16384' </dev/null >%DEVICE_DIR%/server.log 2>&1 &"

(
echo import json, sys, time, urllib.request
echo base = "http://127.0.0.1:8080"
echo ready = False
echo for _ in range^(40^):
echo     try:
echo         h = json.loads^(urllib.request.urlopen^(base + "/health", timeout=2^).read^(^).decode^(^)^)
echo         print^("[smoke] GET /health ->", json.dumps^(h^), flush=True^)
echo         assert h["status"] == "ok"
echo         ready = True
echo         break
echo     except Exception:
echo         time.sleep^(0.5^)
echo assert ready, "Server did not become ready"
echo m = json.loads^(urllib.request.urlopen^(base + "/v1/models", timeout=5^).read^(^).decode^(^)^)
echo print^("[smoke] GET /v1/models ->", json.dumps^(m^), flush=True^)
echo assert m["object"] == "list" and len^(m["data"]^) ^>= 1
echo payload1 = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hello NPU"}], "stream": False, "max_tokens": 12, "temperature": 0.0, "reasoning_effort": "low"}
echo req1 = urllib.request.Request^(base + "/v1/chat/completions", data=json.dumps^(payload1^).encode^(^), headers={"Content-Type": "application/json"}^)
echo res1 = json.loads^(urllib.request.urlopen^(req1, timeout=60^).read^(^).decode^(^)^)
echo print^("[smoke] POST /v1/chat/completions [non-stream] ->", json.dumps^(res1^), flush=True^)
echo assert res1["object"] == "chat.completion" and res1["usage"]["completion_tokens"] ^> 0
echo tools = [{"type": "function", "function": {"name": "read_file", "description": "Read file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
echo payload2 = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Inspect spec.md"}], "tools": tools, "stream": True, "max_tokens": 16, "temperature": 0.2, "reasoning_effort": "low"}
echo req2 = urllib.request.Request^(base + "/v1/chat/completions", data=json.dumps^(payload2^).encode^(^), headers={"Content-Type": "application/json"}^)
echo raw = urllib.request.urlopen^(req2, timeout=60^).read^(^).decode^(^)
echo lines = [ln for ln in raw.splitlines^(^) if ln.startswith^("data: "^)]
echo print^("[smoke] POST /v1/chat/completions [SSE + tools] ->", len^(lines^), "SSE events, last=" + lines[-1], flush=True^)
echo assert lines[-1] == "data: [DONE]" and len^(lines^) ^>= 3
echo first_ev = json.loads^(lines[0][6:]^)
echo assert first_ev["object"] == "chat.completion.chunk"
echo print^("[PASS] All HTTP/SSE & OpenAI schema checks passed!", flush=True^)
) > build\m4_smoke.py

python -u build\m4_smoke.py
set "PY_RC=%errorlevel%"

echo [M4] Device server log:
adb shell "cat %DEVICE_DIR%/server.log 2>/dev/null; killall qwen4_host 2>/dev/null; true"
if not "%PY_RC%"=="0" (
    echo [FAIL] Milestone 4 HTTP/SSE smoke test failed.
    exit /b 1
)

echo [PASS] Milestone 4 completed successfully!
exit /b 0
