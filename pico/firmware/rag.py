"""固件 RAG 知识库模块。

职责：
- 整合芯片 Datasheet、参考设计、历史代码库等固件文档。
- 提供语义检索能力（向量后端 + 关键词降级）。
- 对检索结果做精炼，适配 ContextManager 的 1200 字符 relevant_memory 预算。

设计模式：
- 策略模式：RAGBackend 抽象基类，定义 search/ingest 接口；
  VectorRAGBackend（chromadb）和 KeywordRAGBackend 是两个策略实现。
- 工厂方法：FirmwareRAG.select_backend() 根据依赖可用性自动选择后端。
- 零依赖：chromadb 采用 try-import，缺失时自动降级到关键词检索。

关键约束：
- relevant_memory 预算仅 1200 字符且优先被裁剪（见 context_manager.py），
  所以 search() 返回的结果必须精炼，不能塞完整文档段落。
"""

import re
from pathlib import Path

# 检索结果精炼后的最大字符数，适配 ContextManager relevant_memory 预算。
MAX_RAG_RESULT_CHARS = 1000
# 每条检索结果的最大字符数。
MAX_CHUNK_CHARS = 300
# 默认返回的 Top-K 结果数。
DEFAULT_TOP_K = 3


class RAGBackend:
    """RAG 后端策略基类（策略模式）。

    子类必须实现 ingest 和 search 方法。
    """

    name = "base"

    def ingest(self, text, metadata=None):
        """将文档片段入库。"""
        raise NotImplementedError

    def search(self, query, top_k=DEFAULT_TOP_K):
        """检索 query，返回 [(text, metadata)] 列表。"""
        raise NotImplementedError

    def is_available(self):
        """后端是否可用（依赖是否安装）。"""
        return True


class KeywordRAGBackend(RAGBackend):
    """基于关键词匹配的 RAG 后端（零依赖降级方案）。

    当 chromadb 不可用时使用。检索逻辑与 memory.py 的
    retrieval_candidates 一致：token 重叠排序。
    """

    name = "keyword"

    def __init__(self):
        self._chunks = []

    def ingest(self, text, metadata=None):
        text = str(text).strip()
        if not text:
            return
        self._chunks.append({
            "text": text,
            "metadata": metadata or {},
            "tokens": _tokenize(text),
        })

    def search(self, query, top_k=DEFAULT_TOP_K):
        query_tokens = _tokenize(query)
        if not query_tokens or not self._chunks:
            return []
        scored = []
        for chunk in self._chunks:
            overlap = len(query_tokens & chunk["tokens"])
            if overlap == 0:
                continue
            scored.append((overlap, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [(chunk["text"], chunk["metadata"]) for _, chunk in scored[:top_k]]

    def is_available(self):
        return True


class VectorRAGBackend(RAGBackend):
    """基于向量数据库的 RAG 后端（需要 chromadb）。

    chromadb 是可选依赖，通过 try-import 加载。
    如果不可用，is_available() 返回 False，FirmwareRAG
    会自动降级到 KeywordRAGBackend。
    """

    name = "vector"

    def __init__(self, persist_path=None):
        self._persist_path = str(persist_path) if persist_path else None
        self._collection = None

    def is_available(self):
        try:
            import chromadb  # noqa: F401
            return True
        except ImportError:
            return False
        except Exception:
            # chromadb 可能因依赖冲突（如 numpy 2.0 移除了 np.float_）
            # 抛 AttributeError 而非 ImportError。只要加载失败就降级，
            # 保证 RAG 在零依赖或依赖损坏环境下仍可用。
            return False

    def _ensure_collection(self):
        if self._collection is not None:
            return
        import chromadb
        client = chromadb.PersistentClient(path=self._persist_path) if self._persist_path else chromadb.Client()
        self._collection = client.get_or_create_collection("firmware_rag")

    def ingest(self, text, metadata=None):
        text = str(text).strip()
        if not text:
            return
        self._ensure_collection()
        import hashlib
        doc_id = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        self._collection.upsert(
            ids=[doc_id],
            documents=[text],
            metadatas=[metadata or {}],
        )

    def search(self, query, top_k=DEFAULT_TOP_K):
        self._ensure_collection()
        results = self._collection.query(
            query_texts=[query],
            n_results=top_k,
        )
        documents = results.get("documents", [[]])
        metadatas = results.get("metadatas", [[]])
        if not documents or not documents[0]:
            return []
        return list(zip(documents[0], metadatas[0] if metadatas and metadatas[0] else [{}] * len(documents[0])))


def _tokenize(text):
    """与 memory.py 保持一致的分词逻辑。"""
    return {token.lower() for token in re.findall(r"[A-Za-z0-9_]+", str(text))}


class FirmwareRAG:
    """固件 RAG 知识库，封装后端选择与结果精炼。

    工厂方法 select_backend() 在初始化时自动选择可用后端：
    1. 优先使用 VectorRAGBackend（如果 chromadb 可用）。
    2. 降级到 KeywordRAGBackend（零依赖）。

    使用示例：
        rag = FirmwareRAG(persist_path=".pico/firmware_rag")
        rag.ingest_datasheet("STM32 GPIOA base: 0x48000000", metadata={"chip": "stm32"})
        results = rag.search("GPIO base address", top_k=3)
    """

    def __init__(self, persist_path=None, backend=None):
        """初始化 RAG 知识库。

        参数：
        - persist_path：向量数据库持久化路径（仅 VectorRAGBackend 使用）。
        - backend：手动指定后端实例（用于测试注入），默认自动选择。
        """
        if backend is not None:
            self.backend = backend
        else:
            self.backend = self._select_backend(persist_path)
        self._persist_path = persist_path

    @staticmethod
    def _select_backend(persist_path):
        """工厂方法：根据依赖可用性选择 RAG 后端。"""
        vector_backend = VectorRAGBackend(persist_path=persist_path)
        if vector_backend.is_available():
            return vector_backend
        return KeywordRAGBackend()

    @property
    def backend_name(self):
        return self.backend.name

    def ingest_datasheet(self, text, chip=None, doc_type="datasheet"):
        """录入芯片 Datasheet 片段。"""
        metadata = {"chip": chip or "unknown", "type": doc_type}
        self.backend.ingest(text, metadata=metadata)

    def ingest_document(self, text, metadata=None):
        """录入通用文档片段。"""
        self.backend.ingest(text, metadata=metadata or {})

    def ingest_file(self, file_path, chunk_size=500):
        """录入文本文件，按 chunk_size 分块。"""
        path = Path(file_path)
        if not path.is_file():
            return 0
        content = path.read_text(encoding="utf-8", errors="replace")
        chunks = _split_text(content, chunk_size)
        for index, chunk in enumerate(chunks):
            self.backend.ingest(
                chunk,
                metadata={"source": str(path.name), "chunk_index": index},
            )
        return len(chunks)

    def search(self, query, top_k=DEFAULT_TOP_K, max_chars=MAX_RAG_RESULT_CHARS):
        """检索并精炼结果，确保总字符数不超过 max_chars。

        为什么要精炼：
        ContextManager 的 relevant_memory 预算仅 1200 字符，且是
        第一个被裁剪的 section。如果 RAG 返回的寄存器信息过长，
        会在预算超限时被优先裁掉。这里在返回前就做精炼。
        """
        raw_results = self.backend.search(query, top_k=top_k)
        if not raw_results:
            return []
        return _refine_results(raw_results, max_chars=max_chars)


def _split_text(text, chunk_size):
    """按 chunk_size 分块，尽量在句号/换行处切分。"""
    text = str(text).strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # 尝试在句号或换行处切分
            for sep in ("\n\n", "\n", "。", ". ", " "):
                cut = text.rfind(sep, start, end)
                if cut > start:
                    end = cut + len(sep)
                    break
        chunks.append(text[start:end].strip())
        start = end
    return [chunk for chunk in chunks if chunk]


def _refine_results(raw_results, max_chars=MAX_RAG_RESULT_CHARS):
    """精炼检索结果：截断每条 chunk 并控制总字符数。"""
    refined = []
    total = 0
    for text, metadata in raw_results:
        chunk_text = str(text).strip()
        if not chunk_text:
            continue
        remaining = max_chars - total
        if remaining <= 0:
            break
        if len(chunk_text) > MAX_CHUNK_CHARS:
            chunk_text = chunk_text[:MAX_CHUNK_CHARS - 3] + "..."
        if len(chunk_text) > remaining:
            chunk_text = chunk_text[:remaining - 3] + "..."
        refined.append({"text": chunk_text, "metadata": metadata or {}})
        total += len(chunk_text)
    return refined


def format_rag_results(results):
    """将检索结果格式化为 Agent 可消费的文本。"""
    if not results:
        return "(no datasheet results)"
    lines = []
    for item in results:
        meta = item.get("metadata", {})
        chip = meta.get("chip", "")
        source = meta.get("source", "")
        prefix = f"[{chip}]" if chip else f"[{source}]" if source else ""
        lines.append(f"{prefix} {item['text']}")
    return "\n".join(lines)
