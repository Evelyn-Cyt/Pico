"""固件 Code Review 规则与子 Agent prefix 构建。

职责：
- 定义 MISRA-C 安全子集规则（固件场景最常用的几条）。
- 定义固件安全检查项（栈溢出、硬编码密钥、中断安全、临界区保护）。
- 构建 Code Review 子 Agent 的 prefix_override 文本，让 delegate
  出去的只读子 Agent 能按这些规则审查代码。

设计要点：
- prefix_override 是一段完整的系统提示词，替换子 Agent 的标准 prefix。
  这样 MISRA-C 规则不需要拼进 task 文本（避免 task 臃肿），而是
  作为子 Agent 的"身份"注入，规则与任务解耦。
- 规则用结构化 dict 表示，便于扩展和测试。
"""

# MISRA-C 2012 安全子集（固件场景最常用）
MISRA_C_RULES = [
    {
        "id": "MISRA-C-2012-R9.1",
        "rule": "变量必须在使用前初始化。",
        "rationale": "未初始化变量在嵌入式系统可能导致不确定行为。",
    },
    {
        "id": "MISRA-C-2012-R17.7",
        "rule": "函数返回值必须被检查。",
        "rationale": "忽略返回值可能遗漏错误处理，导致资源泄露或状态异常。",
    },
    {
        "id": "MISRA-C-2012-R18.4",
        "rule": "禁止使用动态内存分配（malloc/free）。",
        "rationale": "堆碎片化和不确定性延迟在固件场景不可接受。",
    },
    {
        "id": "MISRA-C-2012-R21.3",
        "rule": "禁止使用 stdlib.h 中的内存管理函数。",
        "rationale": "同 R18.4，固件应使用静态分配或内存池。",
    },
]

# 固件安全检查项
FIRMWARE_SECURITY_CHECKS = [
    {
        "id": "FW-SEC-001",
        "check": "栈溢出风险检测",
        "description": "检测大局部数组（>256B），建议改为 static 或全局。",
    },
    {
        "id": "FW-SEC-002",
        "check": "硬编码密钥/凭证检测",
        "description": "检测源码中的 api_key/secret/password 硬编码。",
    },
    {
        "id": "FW-SEC-003",
        "check": "中断优先级反转风险",
        "description": "检测高优先级中断中等待低优先级资源的情况。",
    },
    {
        "id": "FW-SEC-004",
        "check": "临界区保护缺失检测",
        "description": "检测共享变量访问是否在关中断/互斥锁保护下。",
    },
]

# prefix_override 模板
_REVIEW_PREFIX_TEMPLATE = """\
You are a firmware code reviewer agent. Your job is to review C firmware code \
against the following rules and report violations.

MISRA-C Rules (check every violation):
{misra_rules}

Firmware Security Checks:
{security_checks}

Instructions:
- Read the target file(s) using read_file tool.
- Check each rule one by one.
- Report findings in this format:
  [RULE-ID] file:line - description
- If no violations found, report: "No violations found."
- Return your findings as a <final> answer.
- Do not modify any files; you are read-only.

Valid response examples:
<tool>{{"name":"read_file","args":{{"path":"main.c","start":1,"end":200}}}}</tool>
<final>[MISRA-C-2012-R9.1] main.c:15 - variable 'flag' used before initialization</final>
"""


def _format_rules(rules):
    """把规则列表格式化为 prefix 中使用的文本行。"""
    lines = []
    for rule in rules:
        rule_id = rule.get("id", "")
        rule_text = rule.get("rule", rule.get("check", ""))
        rationale = rule.get("rationale", rule.get("description", ""))
        lines.append(f"- {rule_id}: {rule_text} ({rationale})")
    return "\n".join(lines)


def build_review_prefix(
    misra_rules=None,
    security_checks=None,
    extra_instructions="",
):
    """构建 Code Review 子 Agent 的 prefix_override 文本。

    参数：
    - misra_rules：MISRA-C 规则列表，默认使用 MISRA_C_RULES。
    - security_checks：安全检查项列表，默认使用 FIRMWARE_SECURITY_CHECKS。
    - extra_instructions：额外指令文本，追加到模板末尾。

    返回：
    一段完整的系统提示词，用于替换子 Agent 的标准 prefix。
    """
    misra = misra_rules if misra_rules is not None else MISRA_C_RULES
    security = security_checks if security_checks is not None else FIRMWARE_SECURITY_CHECKS

    prefix = _REVIEW_PREFIX_TEMPLATE.format(
        misra_rules=_format_rules(misra),
        security_checks=_format_rules(security),
    )
    if extra_instructions.strip():
        prefix += "\n" + extra_instructions.strip() + "\n"
    return prefix
