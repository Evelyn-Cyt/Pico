# firmware_demo/Makefile
#
# 用 arm-none-eabi-gcc 交叉编译最小固件 demo。
# CI（firmware-ci.yml）会安装 arm-gcc 工具链后调用 make。
# 本地无工具链时，pico 的 compile_firmware 工具会返回清晰降级提示。

CC      ?= arm-none-eabi-gcc
CFLAGS  ?= -mcpu=cortex-m4 -mthumb -O2 -Wall -Wextra -std=c11
TARGET  ?= debug
SRC      = main.c
BIN      = firmware.elf

.PHONY: all clean

all: $(BIN)

$(BIN): $(SRC)
	$(CC) $(CFLAGS) $< -o $@

clean:
	rm -f $(BIN)
