# Pico 固件构建容器
#
# 提供可复现的固件编译 + Agent 审查环境：
#   - Python 3.11 + pico（零运行时依赖）
#   - arm-none-eabi-gcc 交叉工具链
#   - make / git
#
# 用途：
#   1. 本地：docker run --rm -v "$PWD":/workspace pico-firmware make -C examples/firmware_demo
#   2. CI：作为 firmware-compile job 的容器环境
#   3. Agent 审查：docker run --rm -e DEEPSEEK_API_KEY=... pico-firmware pico --approval auto "Review main.c"
#
# 安全：API Key 通过运行时环境变量注入（-e），绝不写入镜像。
# 镜像本身无任何凭证，可安全推送至公开 registry。

FROM python:3.11-slim

# 工具链：arm-none-eabi-gcc + make + git
# 用 debian backports 的 gcc-arm-none-eabi，体积比完整 SDK 小很多
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc-arm-none-eabi \
        binutils-arm-none-eabi \
        make \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# 安装 pico（零运行时依赖，install 很快）
COPY . /workspace/pico-src
RUN pip install --no-cache-dir -e /workspace/pico-src

# 默认进入 pico 源码目录，便于直接跑 compile_firmware / one-shot 审查
WORKDIR /workspace/pico-src

# 镜像无凭证；运行时通过 -e 注入 API Key
# pico load_project_env() 会读取环境变量
ENTRYPOINT ["pico"]
CMD ["--help"]
