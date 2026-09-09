"""工具定义与执行辅助逻辑。

可以把这个文件看成 agent 的能力白名单：模型能申请哪些动作、这些动作
如何做参数校验，以及最终如何执行，都是在这里定义的。
"""

import shutil
import subprocess
import textwrap
from functools import partial

from .firmware import compile_firmware as _compile_firmware
from .firmware import build_review_prefix
from .firmware import format_rag_results
from .workspace import IGNORED_PATH_NAMES

BASE_TOOL_SPECS = {
    "list_files": {
        "schema": {"path": "str='.'"},
        "risky": False,
        "description": "List files in the workspace.",
    },
    "read_file": {
        "schema": {"path": "str", "start": "int=1", "end": "int=200"},
        "risky": False,
        "description": "Read a UTF-8 file by line range.",
    },
    "search": {
        "schema": {"pattern": "str", "path": "str='.'"},
        "risky": False,
        "description": "Search the workspace with rg or a simple fallback.",
    },
    "run_shell": {
        "schema": {"command": "str", "timeout": "int=20"},
        "risky": True,
        "description": "Run a shell command in the repo root.",
    },
    "write_file": {
        "schema": {"path": "str", "content": "str"},
        "risky": True,
        "description": "Write a text file.",
    },
    "patch_file": {
        "schema": {"path": "str", "old_text": "str", "new_text": "str"},
        "risky": True,
        "description": "Replace one exact text block in a file.",
    },
    # —— 固件专用工具 ——
    # compile_firmware 是只读外部命令（不改 workspace），所以 risky=False。
    "compile_firmware": {
        "schema": {"project_path": "str", "target": "str='debug'", "toolchain": "str='arm-gcc'", "timeout": "int=60"},
        "risky": False,
        "description": "Compile firmware project and return structured errors.",
    },
    # query_datasheet 检索芯片 Datasheet RAG 知识库，只读。
    "query_datasheet": {
        "schema": {"query": "str", "chip": "str=''", "top_k": "int=3"},
        "risky": False,
        "description": "Search firmware datasheet RAG for register/pin/peripheral info.",
    },
}

DELEGATE_TOOL_SPEC = {
    "schema": {"task": "str", "max_steps": "int=3", "prefix_override": "str=''"},
    "risky": False,
    "description": "Ask a bounded read-only child agent to investigate.",
}

# review_firmware_code 是 delegate 的固件特化版：
# 自动注入 MISRA-C 规则作为 prefix_override，让子 Agent 按规则审查代码。
# 与 delegate 一样，仅在 depth < max_depth 时注册。
REVIEW_FIRMWARE_TOOL_SPEC = {
    "schema": {"path": "str", "rules": "str='default'", "max_steps": "int=3"},
    "risky": False,
    "description": "Review firmware C code against MISRA-C rules via a read-only child agent.",
}


def legal_tool_names():
    return set(BASE_TOOL_SPECS) | {"delegate", "review_firmware_code"}

TOOL_EXAMPLES = {
    "list_files": '<tool>{"name":"list_files","args":{"path":"."}}</tool>',
    "read_file": '<tool>{"name":"read_file","args":{"path":"README.md","start":1,"end":80}}</tool>',
    "search": '<tool>{"name":"search","args":{"pattern":"binary_search","path":"."}}</tool>',
    "run_shell": '<tool>{"name":"run_shell","args":{"command":"uv run --with pytest python -m pytest -q","timeout":20}}</tool>',
    "write_file": '<tool name="write_file" path="binary_search.py"><content>def binary_search(nums, target):\n    return -1\n</content></tool>',
    "patch_file": '<tool name="patch_file" path="binary_search.py"><old_text>return -1</old_text><new_text>return mid</new_text></tool>',
    "delegate": '<tool>{"name":"delegate","args":{"task":"inspect README.md","max_steps":3}}</tool>',
    "compile_firmware": '<tool>{"name":"compile_firmware","args":{"project_path":".","target":"debug","toolchain":"arm-gcc"}}</tool>',
    "query_datasheet": '<tool>{"name":"query_datasheet","args":{"query":"GPIO base address","chip":"stm32","top_k":3}}</tool>',
    "review_firmware_code": '<tool>{"name":"review_firmware_code","args":{"path":"main.c","max_steps":3}}</tool>',
}


def build_tool_registry(context):
    # 工具不是动态发现的，而是显式注册的。
    # 这样模型看到的是一个有边界、可审计的动作集合。
    tools = {
        name: {**spec, "run": partial(_TOOL_RUNNERS[name], context)}
        for name, spec in BASE_TOOL_SPECS.items()
    }
    # 子 agent 是刻意做成受限能力的：一旦深度耗尽，
    # 就连 delegate 这个工具都不再暴露给模型。
    if context.depth < context.max_depth:
        tools["delegate"] = {**DELEGATE_TOOL_SPEC, "run": partial(tool_delegate, context)}
        # review_firmware_code 是 delegate 的固件特化版，同样受深度限制。
        tools["review_firmware_code"] = {**REVIEW_FIRMWARE_TOOL_SPEC, "run": partial(tool_review_firmware_code, context)}
    return tools


def tool_example(name):
    return TOOL_EXAMPLES.get(name, "")


def validate_tool(context, name, args):
    args = args or {}

    if name == "list_files":
        path = context.path(args.get("path", "."))
        if not path.is_dir():
            raise ValueError("path is not a directory")
        return

    if name == "read_file":
        path = context.path(args["path"])
        if not path.is_file():
            raise ValueError("path is not a file")
        start = int(args.get("start", 1))
        end = int(args.get("end", 200))
        if start < 1 or end < start:
            raise ValueError("invalid line range")
        return

    if name == "search":
        pattern = str(args.get("pattern", "")).strip()
        if not pattern:
            raise ValueError("pattern must not be empty")
        context.path(args.get("path", "."))
        return

    if name == "run_shell":
        command = str(args.get("command", "")).strip()
        if not command:
            raise ValueError("command must not be empty")
        timeout = int(args.get("timeout", 20))
        if timeout < 1 or timeout > 120:
            raise ValueError("timeout must be in [1, 120]")
        return

    if name == "write_file":
        path = context.path(args["path"])
        if path.exists() and path.is_dir():
            raise ValueError("path is a directory")
        if "content" not in args:
            raise ValueError("missing content")
        return

    if name == "patch_file":
        # patch_file 故意做得很严格：old_text 必须精确命中且只能出现一次，
        # 这样修改行为才是确定的，失败原因也更容易解释。
        path = context.path(args["path"])
        if not path.is_file():
            raise ValueError("path is not a file")
        old_text = str(args.get("old_text", ""))
        if not old_text:
            raise ValueError("old_text must not be empty")
        if "new_text" not in args:
            raise ValueError("missing new_text")
        text = path.read_text(encoding="utf-8")
        count = text.count(old_text)
        if count != 1:
            raise ValueError(f"old_text must occur exactly once, found {count}")
        return

    if name == "delegate":
        task = str(args.get("task", "")).strip()
        if not task:
            raise ValueError("task must not be empty")
        if context.depth >= context.max_depth:
            raise ValueError("delegate depth exceeded")
        return

    if name == "compile_firmware":
        project_path = context.path(args.get("project_path", "."))
        if not project_path.is_dir():
            raise ValueError("project_path is not a directory")
        timeout = int(args.get("timeout", 60))
        if timeout < 1 or timeout > 120:
            raise ValueError("timeout must be in [1, 120]")
        return

    if name == "query_datasheet":
        query = str(args.get("query", "")).strip()
        if not query:
            raise ValueError("query must not be empty")
        top_k = int(args.get("top_k", 3))
        if top_k < 1 or top_k > 10:
            raise ValueError("top_k must be in [1, 10]")
        return

    if name == "review_firmware_code":
        path = context.path(args.get("path", ""))
        if not path.is_file():
            raise ValueError("path is not a file")
        if context.depth >= context.max_depth:
            raise ValueError("review depth exceeded")
        return


def tool_list_files(context, args):
    path = context.path(args.get("path", "."))
    if not path.is_dir():
        raise ValueError("path is not a directory")
    entries = [
        item for item in sorted(path.iterdir(), key=lambda item: (item.is_file(), item.name.lower()))
        if item.name not in IGNORED_PATH_NAMES
    ]
    lines = []
    for entry in entries[:200]:
        kind = "[D]" if entry.is_dir() else "[F]"
        lines.append(f"{kind} {entry.relative_to(context.root)}")
    return "\n".join(lines) or "(empty)"


def tool_read_file(context, args):
    path = context.path(args["path"])
    if not path.is_file():
        raise ValueError("path is not a file")
    start = int(args.get("start", 1))
    end = int(args.get("end", 200))
    if start < 1 or end < start:
        raise ValueError("invalid line range")
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    body = "\n".join(f"{number:>4}: {line}" for number, line in enumerate(lines[start - 1:end], start=start))
    return f"# {path.relative_to(context.root)}\n{body}"


def tool_search(context, args):
    pattern = str(args.get("pattern", "")).strip()
    if not pattern:
        raise ValueError("pattern must not be empty")
    path = context.path(args.get("path", "."))

    if shutil.which("rg"):
        # 优先用 rg，因为搜索会非常频繁，搜索延迟会直接影响 agent 控制循环。
        result = subprocess.run(
            ["rg", "-n", "--smart-case", "--max-count", "200", pattern, str(path)],
            cwd=context.root,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip() or result.stderr.strip() or "(no matches)"

    matches = []
    files = [path] if path.is_file() else [
        item for item in path.rglob("*")
        if item.is_file() and not any(part in IGNORED_PATH_NAMES for part in item.relative_to(context.root).parts)
    ]
    for file_path in files:
        for number, line in enumerate(file_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            if pattern.lower() in line.lower():
                matches.append(f"{file_path.relative_to(context.root)}:{number}:{line}")
                if len(matches) >= 200:
                    return "\n".join(matches)
    return "\n".join(matches) or "(no matches)"


def tool_run_shell(context, args):
    command = str(args.get("command", "")).strip()
    if not command:
        raise ValueError("command must not be empty")
    timeout = int(args.get("timeout", 20))
    if timeout < 1 or timeout > 120:
        raise ValueError("timeout must be in [1, 120]")
    result = subprocess.run(
        command,
        cwd=context.root,
        shell=True,
        capture_output=True,
        text=True,
        timeout=timeout,
        # 这里传入的是过滤后的环境变量，而不是直接继承整个父 shell 环境，
        # 目的是减少敏感信息被意外带进命令执行环境的风险。
        env=context.shell_env(),
    )
    return textwrap.dedent(
        f"""\
        exit_code: {result.returncode}
        stdout:
        {result.stdout.strip() or "(empty)"}
        stderr:
        {result.stderr.strip() or "(empty)"}
        """
    ).strip()


def tool_write_file(context, args):
    path = context.path(args["path"])
    content = str(args["content"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"wrote {path.relative_to(context.root)} ({len(content)} chars)"


def tool_patch_file(context, args):
    path = context.path(args["path"])
    if not path.is_file():
        raise ValueError("path is not a file")
    old_text = str(args.get("old_text", ""))
    if not old_text:
        raise ValueError("old_text must not be empty")
    if "new_text" not in args:
        raise ValueError("missing new_text")
    text = path.read_text(encoding="utf-8")
    count = text.count(old_text)
    if count != 1:
        raise ValueError(f"old_text must occur exactly once, found {count}")
    path.write_text(text.replace(old_text, str(args["new_text"]), 1), encoding="utf-8")
    return f"patched {path.relative_to(context.root)}"


def tool_delegate(context, args):
    if context.depth >= context.max_depth:
        raise ValueError("delegate depth exceeded")
    task = str(args.get("task", "")).strip()
    if not task:
        raise ValueError("task must not be empty")
    return context.spawn_delegate(args)


def tool_compile_firmware(context, args):
    """编译固件项目并返回结构化错误日志。

    委托给 firmware.compiler.compile_firmware，这里只负责从
    ToolContext 拿到路径和环境，做参数适配。
    """
    project_path = context.path(args.get("project_path", "."))
    target = str(args.get("target", "debug"))
    toolchain = str(args.get("toolchain", "arm-gcc"))
    timeout = int(args.get("timeout", 60))
    return _compile_firmware(
        project_path=project_path,
        shell_env=context.shell_env(),
        target=target,
        toolchain=toolchain,
        timeout=timeout,
    )


def tool_query_datasheet(context, args):
    """检索固件 Datasheet RAG 知识库。

    从 ToolContext 拿到 firmware_rag_provider（可选），
    如果未提供则返回降级提示。结果经 format_rag_results 精炼后返回。
    """
    query = str(args.get("query", "")).strip()
    chip = str(args.get("chip", "")).strip()
    top_k = int(args.get("top_k", 3))
    rag_provider = getattr(context, "firmware_rag_provider", None)
    if rag_provider is None:
        return (
            "error: firmware RAG knowledge base not configured.\n"
            "hint: initialize FirmwareRAG and pass it via ToolContext.firmware_rag_provider."
        )
    rag = rag_provider()
    if rag is None:
        return "error: firmware RAG backend unavailable."
    results = rag.search(query, top_k=top_k)
    # 指定 chip 时按元数据过滤，避免跨芯片寄存器信息混淆
    if chip:
        results = [r for r in results if str(r.get("metadata", {}).get("chip", "")).lower() == chip.lower()] or results
    return format_rag_results(results)


def tool_review_firmware_code(context, args):
    """用 MISRA-C 规则审查固件代码（通过只读子 Agent）。

    这是 delegate 的固件特化版：自动构建 review prefix_override，
    让子 Agent 以"固件审查员"身份审查指定文件。
    """
    if context.depth >= context.max_depth:
        raise ValueError("review depth exceeded")
    path = context.path(args.get("path", ""))
    if not path.is_file():
        raise ValueError("path is not a file")
    max_steps = int(args.get("max_steps", 3))
    rules = str(args.get("rules", "default"))
    # 构建 MISRA-C 审查 prefix_override
    extra = ""
    if rules != "default":
        extra = f"Additional review focus: {rules}"
    prefix_override = build_review_prefix(extra_instructions=extra)
    task = (
        f"Review the firmware code in {path} against the MISRA-C and "
        f"firmware security rules above. Read the file first, then report "
        f"all violations found."
    )
    return context.spawn_delegate({
        "task": task,
        "max_steps": max_steps,
        "prefix_override": prefix_override,
    })


_TOOL_RUNNERS = {
    "list_files": tool_list_files,
    "read_file": tool_read_file,
    "search": tool_search,
    "run_shell": tool_run_shell,
    "write_file": tool_write_file,
    "patch_file": tool_patch_file,
    "compile_firmware": tool_compile_firmware,
    "query_datasheet": tool_query_datasheet,
}
