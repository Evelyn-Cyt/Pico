"""固件开发专用模块。

这个包把固件场景的三个核心能力收拢在一起：
- compiler：调用编译器并提纯错误日志
- review：MISRA-C 规则与 Code Review 子 Agent 的 prefix 构建
- rag：芯片 Datasheet 的语义检索（向量后端 + 关键词降级）

设计原则：
- 高内聚：所有固件领域逻辑集中在此包，tools.py 只做注册和委托。
- 低耦合：firmware 包不依赖 runtime/tools 的内部实现，仅通过
  ToolContext 拿到 root、path_resolver、shell_env。
- 零依赖：chromadb 等重依赖采用 try-import 可选降级，不破坏 Pico
  的零运行时依赖特性。
"""

from .compiler import compile_firmware, extract_error_lines, COMPILER_ERROR_PATTERNS
from .rag import FirmwareRAG, RAGBackend, KeywordRAGBackend, format_rag_results
from .review import MISRA_C_RULES, FIRMWARE_SECURITY_CHECKS, build_review_prefix

__all__ = [
    "compile_firmware",
    "extract_error_lines",
    "COMPILER_ERROR_PATTERNS",
    "FirmwareRAG",
    "RAGBackend",
    "KeywordRAGBackend",
    "format_rag_results",
    "MISRA_C_RULES",
    "FIRMWARE_SECURITY_CHECKS",
    "build_review_prefix",
]
