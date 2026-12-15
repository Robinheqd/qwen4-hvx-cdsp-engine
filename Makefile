# Cross-platform GNU Makefile for qwen4-hvx-cdsp-engine
# Requires HEXAGON_SDK_ROOT and ANDROID_NDK_HOME environment variables.

HEXAGON_SDK_ROOT ?=
ANDROID_NDK_HOME ?=
DEVICE_DIR       ?= /data/local/tmp/qwen4_engine
BUILD_DIR        ?= build

ifeq ($(strip $(HEXAGON_SDK_ROOT)),)
$(error HEXAGON_SDK_ROOT is not set. Export HEXAGON_SDK_ROOT=/path/to/Hexagon_SDK)
endif

ifeq ($(strip $(ANDROID_NDK_HOME)),)
$(error ANDROID_NDK_HOME is not set. Export ANDROID_NDK_HOME=/path/to/android-ndk)
endif

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  HOST_OS_TAG := macos
  NDK_HOST    := darwin-x86_64
else
  HOST_OS_TAG := Linux
  NDK_HOST    := linux-x86_64
endif

QAIC           := $(HEXAGON_SDK_ROOT)/ipc/fastrpc/qaic/Ubuntu22/qaic
HEXAGON_TOOLS  ?= $(wildcard $(HEXAGON_SDK_ROOT)/tools/HEXAGON_Tools/*)
HEXAGON_CLANG  := $(lastword $(HEXAGON_TOOLS))/Tools/bin/hexagon-clang
NDK_CLANG      := $(ANDROID_NDK_HOME)/toolchains/llvm/prebuilt/$(NDK_HOST)/bin/aarch64-linux-android34-clang

DSP_INCS := \
  -I$(BUILD_DIR) \
  -Idsp \
  -I$(HEXAGON_SDK_ROOT)/incs \
  -I$(HEXAGON_SDK_ROOT)/incs/stddef \
  -I$(HEXAGON_SDK_ROOT)/ipc/fastrpc/rpcmem/inc \
  -I$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/include/qurt \
  -I$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/include/posix

DSP_CFLAGS := -mv79 -mhvx -mhvx-length=128B -O3 -fPIC -shared \
  -D__V_DYNAMIC__ -D_DEBUG=0 $(DSP_INCS)

HOST_INCS := \
  -I$(BUILD_DIR) \
  -Ihost \
  -I$(HEXAGON_SDK_ROOT)/incs \
  -I$(HEXAGON_SDK_ROOT)/incs/stddef \
  -I$(HEXAGON_SDK_ROOT)/ipc/fastrpc/rpcmem/inc

HOST_CFLAGS := -O3 -std=c11 -Wall -Wextra -pthread $(HOST_INCS)

# Locate libcdsprpc.so stub inside Hexagon SDK
CDSPRPC_LIB := $(firstword $(wildcard \
  $(HEXAGON_SDK_ROOT)/ipc/fastrpc/remote/ship/android_aarch64/libcdsprpc.so \
  $(HEXAGON_SDK_ROOT)/libs/common/remote/ship/android_aarch64/libcdsprpc.so))

DSP_SRCS := \
  dsp/qwen4_dsp_imp.c \
  dsp/hvx_gemv.c \
  dsp/hvx_deltanet.c \
  $(BUILD_DIR)/qwen4_dsp_skel.c

HOST_SRCS := \
  host/main.c \
  host/model_loader.c \
  host/fastrpc_bridge.c \
  host/forward.c \
  host/tokenizer.c \
  host/http_server.c \
  $(BUILD_DIR)/qwen4_dsp_stub.c

.PHONY: all idl dsp host push clean

all: idl dsp host

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

idl: $(BUILD_DIR)/qwen4_dsp.h

$(BUILD_DIR)/qwen4_dsp.h $(BUILD_DIR)/qwen4_dsp_skel.c $(BUILD_DIR)/qwen4_dsp_stub.c: dsp/qwen4_dsp.idl | $(BUILD_DIR)
	$(QAIC) -mdll -o $(BUILD_DIR) \
	  -I$(HEXAGON_SDK_ROOT)/incs \
	  -I$(HEXAGON_SDK_ROOT)/incs/stddef \
	  dsp/qwen4_dsp.idl

dsp: $(BUILD_DIR)/libqwen4_dsp_skel.so

$(BUILD_DIR)/libqwen4_dsp_skel.so: $(DSP_SRCS) $(BUILD_DIR)/qwen4_dsp.h
	$(HEXAGON_CLANG) $(DSP_CFLAGS) $(DSP_SRCS) -o $@

host: $(BUILD_DIR)/qwen4_host

$(BUILD_DIR)/qwen4_host: $(HOST_SRCS) $(BUILD_DIR)/qwen4_dsp.h
	$(NDK_CLANG) $(HOST_CFLAGS) $(HOST_SRCS) $(CDSPRPC_LIB) -lm -ldl -llog -o $@

push: all
	adb shell "mkdir -p $(DEVICE_DIR)"
	adb push $(BUILD_DIR)/qwen4_host $(DEVICE_DIR)/
	adb push $(BUILD_DIR)/libqwen4_dsp_skel.so $(DEVICE_DIR)/
	adb shell "chmod +x $(DEVICE_DIR)/qwen4_host"

clean:
	rm -rf $(BUILD_DIR)
