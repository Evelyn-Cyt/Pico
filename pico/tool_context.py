"""Narrow context passed from runtime into tool functions."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional


@dataclass
class ToolContext:
    root: Path
    path_resolver: Callable[[str], Path]
    shell_env_provider: Callable[[], dict]
    depth: int
    max_depth: int
    spawn_delegate: Callable[[dict], str]
    # firmware_rag_provider 是可选的 RAG 知识库工厂函数。
    # 返回 FirmwareRAG 实例或 None。默认 None（工具会返回降级提示）。
    firmware_rag_provider: Optional[Callable[[], object]] = None

    def path(self, raw_path):
        return self.path_resolver(str(raw_path))

    def shell_env(self):
        return self.shell_env_provider()
