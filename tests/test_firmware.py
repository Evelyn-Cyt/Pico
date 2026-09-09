"""固件改造模块的单元测试。

覆盖三个核心模块：
- firmware.compiler：编译错误提纯、工具链检测、编译流程。
- firmware.review：MISRA-C 规则、审查 prefix 构建。
- firmware.rag：关键词后端、结果精炼、RAG 封装。
以及 tools.py 中固件工具适配层（tool_compile_firmware /
tool_query_datasheet / tool_review_firmware_code）。

设计原则：不依赖真实工具链（arm-gcc/make）或 chromadb，
全部用纯函数或注入 fake 进行测试，保证在零依赖环境下可运行。
"""

from pathlib import Path
from unittest.mock import patch

from pico.firmware import (
    FIRMWARE_SECURITY_CHECKS,
    MISRA_C_RULES,
    FirmwareRAG,
    KeywordRAGBackend,
    RAGBackend,
    build_review_prefix,
    compile_firmware,
    extract_error_lines,
    format_rag_results,
)
from pico.firmware.rag import (
    MAX_CHUNK_CHARS,
    MAX_RAG_RESULT_CHARS,
    VectorRAGBackend,
    _refine_results,
    _split_text,
    _tokenize,
)
from pico.firmware.compiler import _detect_toolchain, MAX_EXTRACTED_LINES
from pico.tool_context import ToolContext
from pico.tools import (
    build_tool_registry,
    tool_compile_firmware,
    tool_query_datasheet,
    tool_review_firmware_code,
)


# ---------------------------------------------------------------------------
# compiler.py
# ---------------------------------------------------------------------------

class TestExtractErrorLines:
    def test_gcc_error_and_warning(self):
        stderr = (
            "In file included from main.c:5:\n"
            "main.c:10:5: error: use of undeclared identifier 'foo'\n"
            "main.c:12:3: warning: unused variable 'bar' [-Wunused-variable]\n"
            "Linking firmware.elf\n"
        )
        lines = extract_error_lines(stderr)
        assert any("error:" in line and "foo" in line for line in lines)
        assert any("warning:" in line and "bar" in line for line in lines)
        # 非错误行（Linking）不应出现
        assert not any("Linking" in line for line in lines)

    def test_keil_paren_format(self):
        stderr = "main.c(15): error: #20: identifier undefined\n"
        lines = extract_error_lines(stderr)
        assert any("main.c(15)" in line and "error" in line.lower() for line in lines)

    def test_iar_format(self):
        stderr = "main.c, line 22: Error: undefined symbol\n"
        lines = extract_error_lines(stderr)
        assert any("line 22" in line and "Error" in line for line in lines)

    def test_dedup_keeps_order(self):
        # 三行完全相同的文本，去重后应只保留一条并保持出现顺序
        stderr = "main.c:1: error: duplicate issue\nmain.c:1: error: duplicate issue\nmain.c:1: error: duplicate issue\n"
        lines = extract_error_lines(stderr)
        assert len(lines) == 1
        assert "duplicate issue" in lines[0]

    def test_empty_stderr(self):
        assert extract_error_lines("") == []
        assert extract_error_lines(None) == []

    def test_max_lines_cap(self):
        # 生成超过上限的 error 行
        stderr = "\n".join(f"file.c:{i}: error: num{i}" for i in range(MAX_EXTRACTED_LINES + 10))
        lines = extract_error_lines(stderr)
        assert len(lines) <= MAX_EXTRACTED_LINES


class TestDetectToolchain:
    def test_unknown_toolchain_returns_unavailable(self):
        available, base = _detect_toolchain("definitely-not-a-real-toolchain-xyz")
        assert available is False
        assert base == "definitely-not-a-real-toolchain-xyz"

    def test_arm_gcc_falls_back_to_make_when_arm_absent(self):
        # arm-none-eabi-gcc 通常不在 PATH，但 make 可能存在或不存在
        with patch("pico.firmware.compiler.shutil.which", side_effect=lambda name: None):
            available, base = _detect_toolchain("arm-gcc")
            assert available is False
            assert base == "arm-gcc"

    def test_make_toolchain_when_make_absent(self):
        with patch("pico.firmware.compiler.shutil.which", side_effect=lambda name: None):
            available, base = _detect_toolchain("make")
            assert available is False
            assert base == "make"

    def test_arm_gcc_available_when_make_present(self):
        def fake_which(name):
            return "/usr/bin/make" if name == "make" else None

        with patch("pico.firmware.compiler.shutil.which", side_effect=fake_which):
            available, base = _detect_toolchain("arm-gcc")
            assert available is True
            assert base == "make"


class TestCompileFirmware:
    def test_missing_toolchain_returns_structured_error(self, tmp_path):
        with patch("pico.firmware.compiler.shutil.which", side_effect=lambda name: None):
            result = compile_firmware(tmp_path, shell_env={}, toolchain="arm-gcc")
        assert "error" in result
        assert "not found in PATH" in result
        assert "hint" in result

    def test_no_c_files_when_toolchain_present(self, tmp_path):
        # 项目目录为空（无 .c 文件），工具链存在 -> 返回 no source files
        def fake_which(name):
            return "/usr/bin/gcc" if name in ("gcc", "cc") else None

        with patch("pico.firmware.compiler.shutil.which", side_effect=fake_which):
            result = compile_firmware(tmp_path, shell_env={}, toolchain="gcc")
        assert "no .c source files" in result

    def test_successful_compile_extracts_no_errors(self, tmp_path):
        # 准备一个 .c 文件，用 fake subprocess 模拟成功编译
        (tmp_path / "main.c").write_text("int main(void){return 0;}\n", encoding="utf-8")

        class FakeCompleted:
            returncode = 0
            stdout = "Compiling main.c\nLinking firmware.elf\n"
            stderr = ""

        with patch("pico.firmware.compiler.shutil.which", side_effect=lambda n: "/usr/bin/gcc" if n in ("gcc", "cc") else None):
            with patch("pico.firmware.compiler.subprocess.run", return_value=FakeCompleted()):
                result = compile_firmware(tmp_path, shell_env={}, toolchain="gcc")
        assert "exit_code: 0" in result
        assert "succeeded" in result

    def test_failed_compile_extracts_error_lines(self, tmp_path):
        (tmp_path / "main.c").write_text("int main(void){return foo;}\n", encoding="utf-8")

        class FakeCompleted:
            returncode = 1
            stdout = ""
            stderr = "main.c:1:12: error: use of undeclared identifier 'foo'\n"

        with patch("pico.firmware.compiler.shutil.which", side_effect=lambda n: "/usr/bin/gcc" if n in ("gcc", "cc") else None):
            with patch("pico.firmware.compiler.subprocess.run", return_value=FakeCompleted()):
                result = compile_firmware(tmp_path, shell_env={}, toolchain="gcc")
        assert "exit_code: 1" in result
        assert "foo" in result
        assert "error" in result

    def test_timeout_returns_timeout_error(self, tmp_path):
        (tmp_path / "main.c").write_text("int main(void){return 0;}\n", encoding="utf-8")
        import subprocess as sp

        with patch("pico.firmware.compiler.shutil.which", side_effect=lambda n: "/usr/bin/gcc" if n in ("gcc", "cc") else None):
            with patch("pico.firmware.compiler.subprocess.run", side_effect=sp.TimeoutExpired(cmd="gcc", timeout=5)):
                result = compile_firmware(tmp_path, shell_env={}, toolchain="gcc", timeout=5)
        assert "timed out" in result


# ---------------------------------------------------------------------------
# review.py
# ---------------------------------------------------------------------------

class TestReviewRules:
    def test_misra_rules_have_required_fields(self):
        for rule in MISRA_C_RULES:
            assert "id" in rule and rule["id"].startswith("MISRA-C-2012-")
            assert "rule" in rule
            assert "rationale" in rule

    def test_security_checks_have_required_fields(self):
        for check in FIRMWARE_SECURITY_CHECKS:
            assert check["id"].startswith("FW-SEC-")
            assert "check" in check
            assert "description" in check


class TestBuildReviewPrefix:
    def test_default_prefix_contains_misra_and_security(self):
        prefix = build_review_prefix()
        assert "MISRA-C Rules" in prefix
        assert "Firmware Security Checks" in prefix
        # 每条 MISRA 规则 ID 都应出现
        for rule in MISRA_C_RULES:
            assert rule["id"] in prefix
        for check in FIRMWARE_SECURITY_CHECKS:
            assert check["id"] in prefix
        # 审查员身份与只读约束
        assert "firmware code reviewer" in prefix.lower()
        assert "read-only" in prefix.lower() or "do not modify" in prefix.lower()

    def test_extra_instructions_appended(self):
        extra = "Focus on interrupt safety in handlers.c"
        prefix = build_review_prefix(extra_instructions=extra)
        assert extra in prefix

    def test_custom_rules_override_defaults(self):
        custom = [{"id": "CUSTOM-1", "rule": "no goto", "rationale": "clarity"}]
        prefix = build_review_prefix(misra_rules=custom, security_checks=[])
        assert "CUSTOM-1" in prefix
        assert "no goto" in prefix
        # 规则列表区段（- CUSTOM-1:）应只含自定义规则，不含默认规则正文
        rules_section = prefix.split("MISRA-C Rules")[1].split("Firmware Security Checks")[0]
        for rule in MISRA_C_RULES:
            # 规则正文（rule 字段）不应出现在规则区段；ID 仅可能出现在示例中
            assert rule["rule"] not in rules_section

    def test_empty_extra_instructions_not_appended(self):
        default_prefix = build_review_prefix()
        prefix = build_review_prefix(extra_instructions="   ")
        # 空 extra 不应追加任何内容，结果与默认 prefix 一致
        assert prefix == default_prefix
        assert prefix.rstrip().endswith("</final>")


# ---------------------------------------------------------------------------
# rag.py
# ---------------------------------------------------------------------------

class TestTokenize:
    def test_lowercase_token_set(self):
        tokens = _tokenize("GPIO Base Address GPIO")
        assert "gpio" in tokens
        assert "base" in tokens
        assert "address" in tokens
        # set 去重
        assert sum(1 for t in tokens if t == "gpio") == 1

    def test_non_alnum_split(self):
        tokens = _tokenize("reg-0x4000, pin.5")
        assert "reg" in tokens
        assert "0x4000" in tokens
        assert "pin" in tokens
        assert "5" in tokens


class TestKeywordRAGBackend:
    def test_ingest_and_search_overlap(self):
        backend = KeywordRAGBackend()
        backend.ingest("GPIOA base address is 0x48000000", metadata={"chip": "stm32"})
        backend.ingest("USART2 baud rate configuration", metadata={"chip": "stm32"})
        results = backend.search("GPIO base address")
        assert len(results) >= 1
        text, meta = results[0]
        assert "0x48000000" in text
        assert meta["chip"] == "stm32"

    def test_search_no_overlap_returns_empty(self):
        backend = KeywordRAGBackend()
        backend.ingest("completely unrelated content here")
        assert backend.search("GPIO pin") == []

    def test_search_empty_backend(self):
        assert KeywordRAGBackend().search("anything") == []

    def test_search_empty_query(self):
        backend = KeywordRAGBackend()
        backend.ingest("some datasheet text")
        assert backend.search("") == []

    def test_ingest_empty_text_ignored(self):
        backend = KeywordRAGBackend()
        backend.ingest("   ")
        assert backend._chunks == []

    def test_top_k_limits_results(self):
        backend = KeywordRAGBackend()
        for i in range(5):
            backend.ingest(f"GPIO pin {i} configuration register")
        results = backend.search("GPIO pin", top_k=2)
        assert len(results) == 2

    def test_ranks_by_overlap(self):
        backend = KeywordRAGBackend()
        backend.ingest("low overlap content")
        backend.ingest("GPIO GPIO GPIO high overlap register")
        results = backend.search("GPIO register")
        assert "high overlap" in results[0][0]


class TestVectorBackendAvailability:
    def test_is_available_returns_bool(self):
        # 不强依赖 chromadb 是否安装，只验证返回布尔
        backend = VectorRAGBackend()
        assert isinstance(backend.is_available(), bool)

    def test_name_is_vector(self):
        assert VectorRAGBackend().name == "vector"


class TestRAGBackendBase:
    def test_base_methods_raise_not_implemented(self):
        base = RAGBackend()
        try:
            base.ingest("x")
            assert False, "should raise"
        except NotImplementedError:
            pass
        try:
            base.search("x")
            assert False, "should raise"
        except NotImplementedError:
            pass
        assert base.is_available() is True


class TestFirmwareRAG:
    def test_auto_select_keyword_backend_when_vector_unavailable(self):
        with patch.object(VectorRAGBackend, "is_available", return_value=False):
            rag = FirmwareRAG()
        assert rag.backend_name == "keyword"

    def test_ingest_datasheet_and_search(self):
        with patch.object(VectorRAGBackend, "is_available", return_value=False):
            rag = FirmwareRAG()
        rag.ingest_datasheet("GPIOA base: 0x48000000", chip="stm32")
        rag.ingest_datasheet("USART2 base: 0x44004400", chip="stm32")
        results = rag.search("GPIO base", top_k=2)
        # 两个 chunk 都含 "base" token 会都匹配；GPIO chunk 因额外匹配 GPIO 排第一
        assert len(results) >= 1
        assert "0x48000000" in results[0]["text"]
        assert results[0]["metadata"]["chip"] == "stm32"

    def test_search_refines_total_chars(self):
        with patch.object(VectorRAGBackend, "is_available", return_value=False):
            rag = FirmwareRAG()
        # 录入多个长片段
        long_chunk = "GPIO register description " + ("x" * MAX_CHUNK_CHARS * 2)
        for _ in range(5):
            rag.ingest_datasheet(long_chunk, chip="stm32")
        results = rag.search("GPIO register", top_k=5)
        total = sum(len(item["text"]) for item in results)
        assert total <= MAX_RAG_RESULT_CHARS

    def test_ingest_file_counts_chunks(self, tmp_path):
        with patch.object(VectorRAGBackend, "is_available", return_value=False):
            rag = FirmwareRAG()
        path = tmp_path / "datasheet.txt"
        path.write_text("GPIO base address.\nUSART config.\nTimer setup.\n", encoding="utf-8")
        count = rag.ingest_file(path, chunk_size=20)
        assert count >= 1
        results = rag.search("GPIO base", top_k=3)
        assert any("GPIO" in r["text"] for r in results)

    def test_ingest_file_missing_returns_zero(self, tmp_path):
        with patch.object(VectorRAGBackend, "is_available", return_value=False):
            rag = FirmwareRAG()
        assert rag.ingest_file(tmp_path / "nonexistent.txt") == 0

    def test_explicit_backend_injection(self):
        backend = KeywordRAGBackend()
        rag = FirmwareRAG(backend=backend)
        assert rag.backend_name == "keyword"
        assert rag.backend is backend


class TestSplitText:
    def test_short_text_single_chunk(self):
        assert _split_text("short text", 500) == ["short text"]

    def test_empty_text(self):
        assert _split_text("", 100) == []
        assert _split_text("   ", 100) == []

    def test_long_text_chunked(self):
        text = "word " * 50  # ~250 chars
        chunks = _split_text(text, 60)
        assert len(chunks) >= 2
        # 拼接后内容应覆盖原文核心
        joined = "".join(chunks)
        assert "word" in joined

    def test_splits_on_separator_when_possible(self):
        text = "first sentence. second sentence. third sentence."
        chunks = _split_text(text, 25)
        # 至少分两块，且每块非空
        assert len(chunks) >= 2
        assert all(c.strip() for c in chunks)


class TestRefineResults:
    def test_empty_results(self):
        assert _refine_results([]) == []

    def test_truncates_long_chunk(self):
        long_text = "x" * (MAX_CHUNK_CHARS * 2)
        results = _refine_results([(long_text, {})])
        assert len(results[0]["text"]) <= MAX_CHUNK_CHARS
        assert results[0]["text"].endswith("...")

    def test_total_chars_capped(self):
        items = [("GPIO " + "y" * 400, {"chip": "a"}) for _ in range(5)]
        results = _refine_results(items, max_chars=MAX_RAG_RESULT_CHARS)
        total = sum(len(r["text"]) for r in results)
        assert total <= MAX_RAG_RESULT_CHARS

    def test_skips_empty_text(self):
        results = _refine_results([("", {}), ("valid text", {"chip": "x"})])
        assert len(results) == 1
        assert results[0]["text"] == "valid text"


class TestFormatRagResults:
    def test_empty(self):
        assert format_rag_results([]) == "(no datasheet results)"

    def test_with_chip_metadata(self):
        results = [{"text": "GPIOA base 0x48000000", "metadata": {"chip": "stm32"}}]
        out = format_rag_results(results)
        assert "[stm32]" in out
        assert "0x48000000" in out

    def test_with_source_metadata_when_no_chip(self):
        results = [{"text": "pin info", "metadata": {"source": "datasheet.txt"}}]
        out = format_rag_results(results)
        assert "[datasheet.txt]" in out

    def test_no_metadata_prefix_omitted(self):
        results = [{"text": "plain text", "metadata": {}}]
        out = format_rag_results(results)
        assert "plain text" in out
        assert "[" not in out.split("plain text")[0]


# ---------------------------------------------------------------------------
# tools.py 固件工具适配层
# ---------------------------------------------------------------------------

def _make_context(tmp_path, *, depth=0, max_depth=1, rag_provider=None, spawn=None):
    return ToolContext(
        root=tmp_path,
        path_resolver=lambda raw_path: Path(tmp_path / raw_path).resolve(),
        shell_env_provider=lambda: {"PWD": str(tmp_path)},
        depth=depth,
        max_depth=max_depth,
        spawn_delegate=spawn or (lambda args: "delegate_result:\nnoop"),
        firmware_rag_provider=rag_provider,
    )


class TestToolCompileFirmware:
    def test_missing_toolchain_returns_structured_error(self, tmp_path):
        context = _make_context(tmp_path)
        with patch("pico.firmware.compiler.shutil.which", side_effect=lambda n: None):
            result = tool_compile_firmware(context, {"project_path": ".", "toolchain": "arm-gcc"})
        assert "not found in PATH" in result

    def test_passes_target_and_toolchain(self, tmp_path):
        # 用 make 工具链：命令格式为 "make TARGET=<target>"，可验证 target 透传
        context = _make_context(tmp_path)
        captured = {}

        class FakeCompleted:
            returncode = 0
            stdout = ""
            stderr = ""

        def fake_run(command, **kwargs):
            captured["command"] = command
            captured["cwd"] = kwargs.get("cwd")
            return FakeCompleted()

        (tmp_path / "main.c").write_text("int main(void){return 0;}", encoding="utf-8")
        with patch("pico.firmware.compiler.shutil.which", side_effect=lambda n: "/usr/bin/make" if n == "make" else None):
            with patch("pico.firmware.compiler.subprocess.run", side_effect=fake_run):
                result = tool_compile_firmware(
                    context,
                    {"project_path": ".", "target": "release", "toolchain": "make"},
                )
        assert "exit_code: 0" in result
        assert "make" in captured["command"]
        assert "release" in captured["command"]
        assert captured["cwd"] == str(tmp_path)


class TestToolQueryDatasheet:
    def test_no_rag_provider_returns_degraded_hint(self, tmp_path):
        context = _make_context(tmp_path, rag_provider=None)
        result = tool_query_datasheet(context, {"query": "GPIO base"})
        assert "not configured" in result
        assert "hint" in result

    def test_rag_provider_returns_none_returns_unavailable(self, tmp_path):
        context = _make_context(tmp_path, rag_provider=lambda: None)
        result = tool_query_datasheet(context, {"query": "GPIO base"})
        assert "unavailable" in result

    def test_returns_formatted_results(self, tmp_path):
        rag = FirmwareRAG(backend=KeywordRAGBackend())
        rag.ingest_datasheet("GPIOA base: 0x48000000", chip="stm32")
        context = _make_context(tmp_path, rag_provider=lambda: rag)
        result = tool_query_datasheet(context, {"query": "GPIO base", "chip": "stm32", "top_k": 3})
        assert "0x48000000" in result
        assert "[stm32]" in result

    def test_empty_query_returns_no_results(self, tmp_path):
        rag = FirmwareRAG(backend=KeywordRAGBackend())
        rag.ingest_datasheet("GPIOA base: 0x48000000", chip="stm32")
        context = _make_context(tmp_path, rag_provider=lambda: rag)
        result = tool_query_datasheet(context, {"query": ""})
        assert "no datasheet results" in result


class TestToolReviewFirmwareCode:
    def test_depth_exceeded_raises(self, tmp_path):
        context = _make_context(tmp_path, depth=1, max_depth=1)
        (tmp_path / "main.c").write_text("int main(void){return 0;}", encoding="utf-8")
        try:
            tool_review_firmware_code(context, {"path": "main.c"})
            assert False, "should raise"
        except ValueError as exc:
            assert "depth" in str(exc).lower()

    def test_missing_file_raises(self, tmp_path):
        context = _make_context(tmp_path)
        try:
            tool_review_firmware_code(context, {"path": "nope.c"})
            assert False, "should raise"
        except ValueError as exc:
            assert "file" in str(exc).lower()

    def test_injects_misra_prefix_override(self, tmp_path):
        captured = {}

        def fake_spawn(args):
            captured["args"] = args
            return "delegate_result:\nNo violations found."

        (tmp_path / "main.c").write_text("int main(void){return 0;}", encoding="utf-8")
        context = _make_context(tmp_path, spawn=fake_spawn)
        result = tool_review_firmware_code(context, {"path": "main.c", "max_steps": 2})
        assert "delegate_result" in result
        # prefix_override 应包含 MISRA-C 规则
        assert "MISRA-C" in captured["args"]["prefix_override"]
        assert "main.c" in captured["args"]["task"]
        assert captured["args"]["max_steps"] == 2

    def test_custom_rules_append_extra_instructions(self, tmp_path):
        captured = {}

        def fake_spawn(args):
            captured["args"] = args
            return "delegate_result:\nnoop"

        (tmp_path / "main.c").write_text("int main(void){return 0;}", encoding="utf-8")
        context = _make_context(tmp_path, spawn=fake_spawn)
        tool_review_firmware_code(context, {"path": "main.c", "rules": "interrupt safety"})
        assert "interrupt safety" in captured["args"]["prefix_override"]


class TestBuildToolRegistryFirmware:
    def test_firmware_tools_registered_at_depth_zero(self, tmp_path):
        context = _make_context(tmp_path, depth=0, max_depth=1)
        tools = build_tool_registry(context)
        assert "compile_firmware" in tools
        assert "query_datasheet" in tools
        assert "review_firmware_code" in tools

    def test_review_tool_hidden_when_depth_exhausted(self, tmp_path):
        context = _make_context(tmp_path, depth=1, max_depth=1)
        tools = build_tool_registry(context)
        # compile/query 仍可用
        assert "compile_firmware" in tools
        assert "query_datasheet" in tools
        # delegate 与 review 都受深度限制
        assert "delegate" not in tools
        assert "review_firmware_code" not in tools
