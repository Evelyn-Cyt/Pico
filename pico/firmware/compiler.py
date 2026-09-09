"""固件编译工具核心逻辑。

职责：
- 检测工具链可用性（arm-gcc / make / gcc），缺失时给出清晰降级提示。
- 执行编译命令，分别捕获 stdout / stderr。
- 从 stderr 中提纯 error: / warning: 关键行，避免几千行日志
  跑爆 Agent 的上下文预算（ContextManager 总预算 12000 字符）。

设计要点：
- 编译是只读外部命令（不改 workspace），所以 risky=False。
- 提纯逻辑用正则匹配，覆盖 GCC / Keil / IAR 三类常见错误格式。
- 工具链缺失不是异常，而是返回结构化提示，让 Agent 能自主决策
  （比如改用 run_shell 安装工具链，或告知用户）。
"""

import re
import shutil
import subprocess

# GCC / Clang: "file.c:10:5: error: ..."
# Keil: "file.c(10): error: ..."
# IAR: "file.c, line 10: Error: ..."
COMPILER_ERROR_PATTERNS = [
    re.compile(r"(?i)^.*?(error|warning)\s*:.*$", re.MULTILINE),
    re.compile(r"(?i)^.*?\(error\).*$", re.MULTILINE),
    re.compile(r"(?i)^.*?\(warning\).*$", re.MULTILINE),
]

# 提纯后最多保留的行数，防止极端情况下仍然过长。
MAX_EXTRACTED_LINES = 50


def extract_error_lines(stderr_text, max_lines=MAX_EXTRACTED_LINES):
    """从编译 stderr 中提取 error / warning 关键行。

    为什么要提纯：
    一次完整编译的 stderr 可能有几千行（含冗余的编译进度、
    库搜索路径等），如果原样塞进 Agent 上下文，会瞬间吃光
    ContextManager 的 12000 字符预算。这里只保留 Agent
    真正需要的报错和告警行。
    """
    if not stderr_text:
        return []
    matched_lines = set()
    for pattern in COMPILER_ERROR_PATTERNS:
        for match in pattern.finditer(stderr_text):
            line = match.group(0).strip()
            if line and line not in matched_lines:
                matched_lines.add(line)
    # 保持原始出现顺序
    ordered = []
    for line in stderr_text.splitlines():
        line = line.strip()
        if line in matched_lines and line not in ordered:
            ordered.append(line)
        if len(ordered) >= max_lines:
            break
    return ordered


def _detect_toolchain(toolchain):
    """检测工具链是否可用，返回 (available, command_base)。

    支持的 toolchain 值：
    - "arm-gcc" / "arm-none-eabi-gcc"：检查 arm-none-eabi-gcc 或 make
    - "gcc"：检查 gcc
    - "make"：检查 make（项目自带 Makefile 时最通用）
    """
    if toolchain in ("arm-gcc", "arm-none-eabi-gcc"):
        if shutil.which("arm-none-eabi-gcc"):
            return True, "arm-none-eabi-gcc"
        if shutil.which("make"):
            return True, "make"
        return False, toolchain
    if toolchain == "gcc":
        if shutil.which("gcc"):
            return True, "gcc"
        if shutil.which("cc"):
            return True, "cc"
        return False, toolchain
    if toolchain == "make":
        if shutil.which("make"):
            return True, "make"
        return False, toolchain
    # 未知 toolchain：直接检查命令本身是否存在
    if shutil.which(toolchain):
        return True, toolchain
    return False, toolchain


def compile_firmware(project_path, shell_env, target="debug", toolchain="arm-gcc", timeout=60):
    """执行固件编译，返回结构化结果字符串。

    参数：
    - project_path：Path，workspace 下的项目根目录。
    - shell_env：dict，过滤后的环境变量（来自 ToolContext.shell_env()）。
    - target：编译目标，如 "debug" / "release"。
    - toolchain：工具链名称，如 "arm-gcc" / "gcc" / "make"。
    - timeout：超时秒数。

    返回：
    结构化文本，包含 exit_code、stdout 摘要、提纯后的 errors 列表。
    无论成功还是失败都返回文本，让 Agent 下一轮能消费。
    """
    available, command_base = _detect_toolchain(toolchain)
    if not available:
        return (
            f"error: toolchain '{toolchain}' not found in PATH.\n"
            f"hint: install {toolchain} or use run_shell to install it.\n"
            f"alternatives: try toolchain='make' if a Makefile exists."
        )

    # 构建编译命令
    if command_base == "make":
        command = f"make TARGET={target}"
    elif command_base in ("gcc", "cc", "arm-none-eabi-gcc"):
        # 直接编译所有 .c 文件
        c_files = list(project_path.rglob("*.c"))
        if not c_files:
            return "error: no .c source files found in project."
        output = project_path / "firmware.elf"
        command = (
            f"{command_base} {' '.join(str(f) for f in c_files)} "
            f"-o {output}"
        )
    else:
        command = f"{command_base} {target}"

    try:
        result = subprocess.run(
            command,
            cwd=str(project_path),
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=shell_env,
        )
    except subprocess.TimeoutExpired:
        return f"error: compilation timed out after {timeout}s."
    except FileNotFoundError as exc:
        return f"error: toolchain invocation failed: {exc}"

    # 提纯 stderr
    error_lines = extract_error_lines(result.stderr)
    stdout_summary = result.stdout.strip()[:500] if result.stdout else ""

    # 构建结构化输出
    lines = [f"exit_code: {result.returncode}"]
    if stdout_summary:
        lines.append(f"stdout_summary: {stdout_summary}")
    if error_lines:
        lines.append(f"errors ({len(error_lines)} lines):")
        lines.extend(f"  {line}" for line in error_lines)
    elif result.returncode == 0:
        lines.append("status: compilation succeeded, no errors.")
    else:
        # 有 exit code 非零但没提取到 error 行，取 stderr 前 500 字符兜底
        stderr_tail = result.stderr.strip()[:500] if result.stderr else "(empty stderr)"
        lines.append(f"stderr_tail: {stderr_tail}")

    return "\n".join(lines)
