"""固件改造的端到端集成测试。

验证固件工具（compile_firmware / query_datasheet / review_firmware_code）
通过完整 Agent 控制循环的集成：ToolContext 装配、工具注册、prompt 前缀、
delegate prefix_override 注入、RAG 知识库检索全链路。

与 test_firmware.py（单元测试，纯函数/注入 fake）的区别：
这里驱动真实的 Pico.ask() 循环 + FakeModelClient，验证各模块协同工作。
不依赖真实工具链或 chromadb，全部用 mock/keyword 后端保证确定性。
"""

from unittest.mock import patch

from pico import Pico, SessionStore, WorkspaceContext
from pico.firmware import FirmwareRAG, KeywordRAGBackend, build_review_prefix
from pico.providers.clients import FakeModelClient
from pico.tools import build_tool_registry, legal_tool_names


def _workspace(tmp_path):
    (tmp_path / "README.md").write_text("demo\n", encoding="utf-8")
    return WorkspaceContext.build(tmp_path)


def _agent(tmp_path, outputs, *, firmware_rag=None, allowed_tools=None, max_steps=4):
    workspace = _workspace(tmp_path)
    store = SessionStore(tmp_path / ".pico" / "sessions")
    return Pico(
        model_client=FakeModelClient(outputs),
        workspace=workspace,
        session_store=store,
        approval_policy="auto",
        max_steps=max_steps,
        allowed_tools=allowed_tools,
        firmware_rag=firmware_rag,
    )


# ---------------------------------------------------------------------------
# 工具注册与前缀装配
# ---------------------------------------------------------------------------

class TestFirmwareToolRegistration:
    def test_legal_tool_names_include_firmware_tools(self):
        names = legal_tool_names()
        assert "compile_firmware" in names
        assert "query_datasheet" in names
        assert "review_firmware_code" in names

    def test_tool_context_wires_firmware_rag_provider(self, tmp_path):
        rag = FirmwareRAG(backend=KeywordRAGBackend())
        agent = _agent(tmp_path, ["<final>x</final>"], firmware_rag=rag)
        ctx = agent.tool_context()
        assert ctx.firmware_rag_provider is not None
        # provider 返回的应是同一个 rag 实例
        assert ctx.firmware_rag_provider() is rag

    def test_tool_context_provider_none_when_no_rag(self, tmp_path):
        agent = _agent(tmp_path, ["<final>x</final>"])
        ctx = agent.tool_context()
        assert ctx.firmware_rag_provider is None

    def test_build_tool_registry_includes_firmware_runners(self, tmp_path):
        agent = _agent(tmp_path, ["<final>x</final>"])
        ctx = agent.tool_context()
        tools = build_tool_registry(ctx)
        for name in ("compile_firmware", "query_datasheet"):
            assert name in tools
            assert "run" in tools[name]
        # review_firmware_code 受深度限制，depth=0 时应注册
        assert "review_firmware_code" in tools


# ---------------------------------------------------------------------------
# compile_firmware 端到端
# ---------------------------------------------------------------------------

class TestCompileFirmwareEndToEnd:
    def test_agent_invokes_compile_firmware_and_records_history(self, tmp_path):
        # 准备一个 .c 项目
        (tmp_path / "main.c").write_text("int main(void){return 0;}\n", encoding="utf-8")

        class FakeCompleted:
            returncode = 0
            stdout = "Linking firmware.elf\n"
            stderr = ""

        agent = _agent(
            tmp_path,
            [
                '<tool>{"name":"compile_firmware","args":{"project_path":".","target":"debug","toolchain":"gcc"}}</tool>',
                "<final>Compilation succeeded.</final>",
            ],
            allowed_tools=["compile_firmware", "read_file"],
        )

        # 注意：patch subprocess.run 会影响共享的 subprocess 模块，
        # 也会拦截 refresh_prefix() 里 WorkspaceContext.build 的 git 调用。
        # 因此用 dispatching side_effect：只对编译命令返回 fake，git 调用放行。
        import subprocess as _sp
        _real_run = _sp.run

        def _dispatching_run(command, *args, **kwargs):
            cmd_str = command if isinstance(command, str) else " ".join(str(c) for c in command)
            if "git" in cmd_str or "rev-parse" in cmd_str or "status" in cmd_str or "log" in cmd_str:
                return _real_run(command, *args, **kwargs)
            return FakeCompleted()

        with patch("pico.firmware.compiler.shutil.which", side_effect=lambda n: "/usr/bin/gcc" if n in ("gcc", "cc") else None):
            with patch("pico.firmware.compiler.subprocess.run", side_effect=_dispatching_run):
                answer = agent.ask("Compile the firmware project.")

        assert answer == "Compilation succeeded."
        tool_events = [item for item in agent.session["history"] if item["role"] == "tool" and item["name"] == "compile_firmware"]
        assert tool_events
        assert "exit_code: 0" in tool_events[0]["content"]

    def test_compile_returns_toolchain_missing_gracefully(self, tmp_path):
        agent = _agent(
            tmp_path,
            [
                '<tool>{"name":"compile_firmware","args":{"project_path":".","toolchain":"arm-gcc"}}</tool>',
                "<final>Toolchain not available.</final>",
            ],
            allowed_tools=["compile_firmware"],
        )
        with patch("pico.firmware.compiler.shutil.which", side_effect=lambda n: None):
            answer = agent.ask("Compile the firmware.")
        assert answer == "Toolchain not available."
        tool_events = [item for item in agent.session["history"] if item.get("name") == "compile_firmware"]
        assert "not found in PATH" in tool_events[0]["content"]


# ---------------------------------------------------------------------------
# query_datasheet 端到端
# ---------------------------------------------------------------------------

class TestQueryDatasheetEndToEnd:
    def test_agent_queries_datasheet_and_returns_register_info(self, tmp_path):
        rag = FirmwareRAG(backend=KeywordRAGBackend())
        rag.ingest_datasheet("GPIOA base address: 0x48000000", chip="stm32")
        rag.ingest_datasheet("USART2 base address: 0x44004400", chip="stm32")

        agent = _agent(
            tmp_path,
            [
                '<tool>{"name":"query_datasheet","args":{"query":"GPIO base address","chip":"stm32","top_k":3}}</tool>',
                "<final>GPIOA base is 0x48000000.</final>",
            ],
            firmware_rag=rag,
            allowed_tools=["query_datasheet"],
        )
        answer = agent.ask("What is the GPIO base address?")
        assert answer == "GPIOA base is 0x48000000."
        tool_events = [item for item in agent.session["history"] if item.get("name") == "query_datasheet"]
        assert tool_events
        assert "0x48000000" in tool_events[0]["content"]
        assert "[stm32]" in tool_events[0]["content"]

    def test_query_datasheet_without_rag_returns_degraded_hint(self, tmp_path):
        agent = _agent(
            tmp_path,
            [
                '<tool>{"name":"query_datasheet","args":{"query":"GPIO base","top_k":3}}</tool>',
                "<final>RAG not configured.</final>",
            ],
            allowed_tools=["query_datasheet"],
        )
        answer = agent.ask("Look up GPIO base.")
        assert answer == "RAG not configured."
        tool_events = [item for item in agent.session["history"] if item.get("name") == "query_datasheet"]
        assert "not configured" in tool_events[0]["content"]


# ---------------------------------------------------------------------------
# review_firmware_code / delegate prefix_override 端到端
# ---------------------------------------------------------------------------

class TestReviewFirmwareDelegateEndToEnd:
    def test_review_injects_misra_prefix_into_child_prompt(self, tmp_path):
        # 子 Agent 会读取的固件源码
        (tmp_path / "main.c").write_text(
            "int main(void){\n  int flag;\n  return flag;\n}\n",
            encoding="utf-8",
        )
        # FakeModelClient 共享：父 Agent 第一轮调用 review_firmware_code，
        # 子 Agent（delegate）第一轮直接给出审查结论，父 Agent 第二轮收尾。
        model_client = FakeModelClient(
            [
                '<tool>{"name":"review_firmware_code","args":{"path":"main.c","max_steps":2}}</tool>',
                "<final>[MISRA-C-2012-R9.1] main.c:2 - variable 'flag' used before initialization</final>",
                "<final>Review complete: 1 violation found.</final>",
            ]
        )
        workspace = _workspace(tmp_path)
        store = SessionStore(tmp_path / ".pico" / "sessions")
        agent = Pico(
            model_client=model_client,
            workspace=workspace,
            session_store=store,
            approval_policy="auto",
            max_steps=4,
        )

        answer = agent.ask("Review main.c for MISRA-C violations.")

        assert answer == "Review complete: 1 violation found."
        # 子 Agent 的 prompt（第二次 model 调用）应包含 MISRA-C 规则
        assert len(model_client.prompts) >= 2
        child_prompt = model_client.prompts[1]
        assert "MISRA-C" in child_prompt
        assert "MISRA-C-2012-R9.1" in child_prompt
        assert "firmware code reviewer" in child_prompt.lower()

    def test_review_child_is_read_only_and_bounded(self, tmp_path):
        (tmp_path / "main.c").write_text("int main(void){return 0;}\n", encoding="utf-8")
        model_client = FakeModelClient(
            [
                '<tool>{"name":"review_firmware_code","args":{"path":"main.c","max_steps":1}}</tool>',
                "<final>No violations found.</final>",
                "<final>Done.</final>",
            ]
        )
        workspace = _workspace(tmp_path)
        store = SessionStore(tmp_path / ".pico" / "sessions")
        agent = Pico(
            model_client=model_client,
            workspace=workspace,
            session_store=store,
            approval_policy="auto",
            max_steps=4,
        )
        agent.ask("Review main.c.")
        # 子 Agent 只允许 1 步，应只调用一次模型
        # 父 Agent 调用 2 次（tool + final），子 Agent 调用 1 次 = 共 3 次
        assert len(model_client.prompts) == 3

    def test_review_missing_file_raises_tool_error(self, tmp_path):
        agent = _agent(
            tmp_path,
            [
                '<tool>{"name":"review_firmware_code","args":{"path":"nope.c","max_steps":2}}</tool>',
                "<final>Done.</final>",
            ],
            max_steps=4,
        )
        # 工具抛 ValueError 会被 tool_executor 捕获为工具错误，Agent 继续到 final
        answer = agent.ask("Review nope.c.")
        assert answer == "Done."
        tool_events = [item for item in agent.session["history"] if item.get("name") == "review_firmware_code"]
        # 工具执行失败，结果应包含错误信息
        assert tool_events
        assert "file" in tool_events[0]["content"].lower() or "error" in tool_events[0]["content"].lower()


class TestDelegatePrefixOverride:
    def test_delegate_accepts_prefix_override_directly(self, tmp_path):
        # 直接用 delegate 工具传 prefix_override，验证子 Agent prompt 被替换
        custom_prefix = "You are a custom reviewer. Check for buffer overflows only."
        model_client = FakeModelClient(
            [
                f'<tool>{{"name":"delegate","args":{{"task":"Inspect main.c for buffer overflows.","max_steps":1,"prefix_override":"{custom_prefix}"}}}}</tool>',
                "<final>No buffer overflows found.</final>",
                "<final>Delegation complete.</final>",
            ]
        )
        workspace = _workspace(tmp_path)
        store = SessionStore(tmp_path / ".pico" / "sessions")
        agent = Pico(
            model_client=model_client,
            workspace=workspace,
            session_store=store,
            approval_policy="auto",
            max_steps=4,
        )
        answer = agent.ask("Delegate buffer overflow check.")
        assert answer == "Delegation complete."
        # 子 Agent prompt 应以自定义 prefix 开头（替换标准 prefix）
        child_prompt = model_client.prompts[1]
        assert "buffer overflows" in child_prompt
        assert "custom reviewer" in child_prompt


# ---------------------------------------------------------------------------
# RAG + 前缀装配协同
# ---------------------------------------------------------------------------

class TestRagPrefixIntegration:
    def test_firmware_rag_keyword_backend_used_when_vector_unavailable(self, tmp_path):
        with patch("pico.firmware.rag.VectorRAGBackend.is_available", return_value=False):
            rag = FirmwareRAG()
        agent = _agent(tmp_path, ["<final>x</final>"], firmware_rag=rag)
        assert rag.backend_name == "keyword"
        ctx = agent.tool_context()
        assert ctx.firmware_rag_provider() is rag

    def test_build_review_prefix_independent_of_rag(self):
        # review prefix 与 RAG 解耦：即使 RAG 不可用，审查规则仍可构建
        prefix = build_review_prefix()
        assert "MISRA-C" in prefix
        assert "Firmware Security Checks" in prefix
