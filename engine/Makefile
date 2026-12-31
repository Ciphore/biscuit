# Project Biscuit — Custom Cortex-A53 NEON Inference Engine
# Zero external dependencies: pure C11 + POSIX sockets + ARMv8.0 NEON.

CC ?= cc
CROSS_CC ?= ../scratch/blood-probe/aarch64-unknown-linux-musl-clang
CROSS_SYSROOT ?= ../scratch/blood-probe/musl-sysroot
OBJDUMP ?= /opt/homebrew/opt/llvm/bin/llvm-objdump
STRIP ?= /opt/homebrew/opt/llvm/bin/llvm-strip

SRCS := src/bsct.c src/tokenizer.c src/kernels.c src/fsm.c src/model.c src/flash_index.c src/tools.c src/daemon.c
HEADERS := src/bsct.h src/tokenizer.h src/kernels.h src/fsm.h src/model.h src/flash_index.h src/tools.h src/daemon.h

NATIVE_CFLAGS := -O3 -std=c11 -Wall -Wextra -Werror -pthread -Isrc
NATIVE_LDFLAGS := -pthread -lm

AARCH64_CFLAGS := --target=aarch64-unknown-linux-musl --sysroot=$(CROSS_SYSROOT) \
	-O3 -flto -fno-math-errno -mcpu=cortex-a53 -march=armv8-a+crc+crypto -static \
	-std=c11 -Wall -Wextra -Werror -D_GNU_SOURCE -ffunction-sections -fdata-sections -Isrc
AARCH64_LDFLAGS := --target=aarch64-unknown-linux-musl --sysroot=$(CROSS_SYSROOT) \
	-flto -static -pthread -lm -Wl,--gc-sections

BUILD_DIR := build
NATIVE_BIN := $(BUILD_DIR)/biscuit-llm
TEST_BIN := $(BUILD_DIR)/test_engine
TOOLS_TEST_BIN := $(BUILD_DIR)/test_tools
TOOLS_RICH_TEST_BIN := $(BUILD_DIR)/test_tools_rich
ARM64_BIN := $(BUILD_DIR)/biscuit-llm-arm64

.PHONY: all native aarch64 check-isa test clean

all: native aarch64

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

native: $(NATIVE_BIN) $(TEST_BIN) $(TOOLS_TEST_BIN) $(TOOLS_RICH_TEST_BIN)

$(NATIVE_BIN): $(SRCS) src/main.c $(HEADERS) | $(BUILD_DIR)
	$(CC) $(NATIVE_CFLAGS) $(SRCS) src/main.c -o $@ $(NATIVE_LDFLAGS)

$(TEST_BIN): $(SRCS) tests/test_engine.c $(HEADERS) | $(BUILD_DIR)
	$(CC) $(NATIVE_CFLAGS) $(SRCS) tests/test_engine.c -o $@ $(NATIVE_LDFLAGS)

$(TOOLS_TEST_BIN): src/flash_index.c src/tools.c tests/test_tools.c src/flash_index.h src/tools.h | $(BUILD_DIR)
	$(CC) $(NATIVE_CFLAGS) src/flash_index.c src/tools.c tests/test_tools.c -o $@ $(NATIVE_LDFLAGS)

$(TOOLS_RICH_TEST_BIN): src/flash_index.c src/tools.c tests/test_tools_rich.c src/flash_index.h src/tools.h | $(BUILD_DIR)
	$(CC) $(NATIVE_CFLAGS) src/flash_index.c src/tools.c tests/test_tools_rich.c -o $@ $(NATIVE_LDFLAGS)

aarch64: $(ARM64_BIN) check-isa

$(ARM64_BIN): $(SRCS) src/main.c $(HEADERS) | $(BUILD_DIR)
	$(CROSS_CC) $(AARCH64_CFLAGS) $(SRCS) src/main.c -o $@ $(AARCH64_LDFLAGS)
	@if [ -x "$(STRIP)" ]; then "$(STRIP)" --strip-all $@; elif command -v llvm-strip >/dev/null 2>&1; then llvm-strip --strip-all $@; fi
	@ls -lh $@

check-isa: $(ARM64_BIN)
	@OBJD="$(OBJDUMP)"; \
	if [ ! -x "$$OBJD" ]; then OBJD="$$(command -v llvm-objdump || true)"; fi; \
	if [ -z "$$OBJD" ]; then echo "ERROR: llvm-objdump not found"; exit 1; fi; \
	echo "Checking $$OBJD disassembly of $(ARM64_BIN) for forbidden ARMv8.2 LSE / dotprod / i8mm / fphp..."; \
	LSE=$$("$$OBJD" -d $(ARM64_BIN) | grep -E '^[[:space:]]*[0-9a-f]+:[[:space:]]+[0-9a-f]+[[:space:]]+(ldadd|ldclr|ldeor|ldset|ldsmax|ldsmin|ldumax|ldumin|swp|cas|casp|stadd|stclr|steor|stset|stsmax|stsmin|stumax|stumin)(a|al|l|b|h|ab|ah|alb|alh|lb|lh)?([[:space:]]|$$)' | wc -l | tr -d ' '); \
	DOT=$$("$$OBJD" -d $(ARM64_BIN) | grep -E '^[[:space:]]*[0-9a-f]+:[[:space:]]+[0-9a-f]+[[:space:]]+(sdot|udot|usdot|sudot|smmla|ummla|usmmla)([[:space:]]|$$)' | wc -l | tr -d ' '); \
	FPHP=$$("$$OBJD" -d $(ARM64_BIN) | grep -E '^[[:space:]]*[0-9a-f]+:[[:space:]]+[0-9a-f]+[[:space:]]+(fadd|fsub|fmul|fmla|fmls|fmadd|fmsub)[[:space:]]+h[0-9]' | wc -l | tr -d ' '); \
	echo "  LSE instructions:  $$LSE"; \
	echo "  DOT/I8MM instrs:   $$DOT"; \
	echo "  FP16 ALU instrs:   $$FPHP"; \
	if [ "$$LSE" != "0" ] || [ "$$DOT" != "0" ] || [ "$$FPHP" != "0" ]; then \
		echo "FAIL: Forbidden instructions detected!"; \
		"$$OBJD" -d $(ARM64_BIN) | grep -E '^[[:space:]]*[0-9a-f]+:[[:space:]]+[0-9a-f]+[[:space:]]+(ldadd|ldclr|ldeor|ldset|ldsmax|ldsmin|ldumax|ldumin|swp|cas|casp|stadd|stclr|steor|stset|stsmax|stsmin|stumax|stumin|sdot|udot|usdot|sudot|smmla|ummla|usmmla)' | head -n 20; \
		exit 1; \
	fi; \
	echo "PASS: 0 LSE, 0 DOT/I8MM, 0 FP16 ALU instructions."

test: native
	./$(TEST_BIN)
	./$(TOOLS_TEST_BIN)
	./$(TOOLS_RICH_TEST_BIN)
	python3 tests/test_parity.py

clean:
	rm -rf $(BUILD_DIR)
