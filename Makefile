CC ?= cc
CFLAGS_COMMON = -O3 -std=c11 -Wall -Wextra -pthread -fno-math-errno
LDFLAGS = -lm -pthread

# Auto-detect Vivo T4x 5G / AArch64 vs x86_64 host
UNAME_M := $(shell uname -m)
ifeq ($(UNAME_M),aarch64)
  ARCH_FLAGS ?= -mcpu=cortex-a78 -march=armv8.2-a+dotprod+fp16
else
  ARCH_FLAGS ?= -march=native
endif

.PHONY: all t4x ndk clean test

all: t4x_qwen35 bench_t4x

t4x_qwen35: t4x_engine.c t4x_format.h t4x_kernels.h t4x_ufs.h t4x_tokenizer.h t4x_server.h t4x_web_ui.h
	$(CC) $(CFLAGS_COMMON) $(ARCH_FLAGS) t4x_engine.c $(LDFLAGS) -o $@

bench_t4x: bench_t4x.c
	$(CC) $(CFLAGS_COMMON) $(ARCH_FLAGS) bench_t4x.c $(LDFLAGS) -o $@

# Native Termux build specifically targeting Vivo T4x 5G (MediaTek Dimensity 7300)
t4x:
	clang $(CFLAGS_COMMON) -mcpu=cortex-a78 -march=armv8.2-a+dotprod+fp16 t4x_engine.c $(LDFLAGS) -o t4x_qwen35
	clang $(CFLAGS_COMMON) -mcpu=cortex-a78 -march=armv8.2-a+dotprod+fp16 bench_t4x.c $(LDFLAGS) -o bench_t4x

# Optional Android NDK cross-compile from PC (set NDK_BIN=/path/to/toolchains/llvm/prebuilt/linux-x86_64/bin)
ndk:
	$(NDK_BIN)/aarch64-linux-android31-clang $(CFLAGS_COMMON) -mcpu=cortex-a78 -march=armv8.2-a+dotprod+fp16 t4x_engine.c $(LDFLAGS) -o t4x_qwen35_arm64
	$(NDK_BIN)/aarch64-linux-android31-clang $(CFLAGS_COMMON) -mcpu=cortex-a78 -march=armv8.2-a+dotprod+fp16 bench_t4x.c $(LDFLAGS) -o bench_t4x_arm64

test: t4x_qwen35 bench_t4x
	./bench_t4x
	python3 convert_qwen35.py --verify-synthetic ./t4x_qwen35

clean:
	rm -f t4x_qwen35 bench_t4x t4x_qwen35_arm64 bench_t4x_arm64
