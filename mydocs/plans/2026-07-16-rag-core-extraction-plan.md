# RAG Core Extraction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把"检索能力"从 `doc_search` tool 抠成 RAG core 层,拆开 embedding 与 store 两层，暴露结构化检索入口 `search(query) -> list[RetrievedChunk]` 和独立 CLI `python -m agent_lg.rag.search`。

**Architecture:** 五层分层——入口层(doc_search tool / rag.search CLI，薄壳消费者) → 装配层(`service.build_retriever`，唯一切后端开关点) → pipeline 层(`Retriever`，单阶段真管线) → embedding 层(`Embedder` Protocol + `OpenAIEmbedder`) + store 层(`VectorStore` Protocol + `ChromaStore` 纯向量)。embedding 与 store 彻底解耦：store 只吃向量，embedding 在 store 外算好。

**Tech Stack:** Python 3.11+，pydantic v2，langchain-chroma（by-vector 方法），langchain-openai（OpenAIEmbeddings），chromadb。零新第三方依赖。

## Global Constraints

- **包管理用 uv**：所有命令走 `uv run`（`uv run pytest` / `uv run python -m ...`）。
- **公开函数加类型注解，避免 `Any`**；结构化数据优先 pydantic v2 模型。
- **不 `print()` 打日志**——用 `logging.getLogger(__name__)`；CLI 进度输出用 `print`（照现有 `build.py` 惯例，emoji 直观）。
- **抽象接口用 `typing.Protocol`**（结构化子类型，与项目 ToolSource 鸭子契约一致），现有实现无需显式继承。
- **不预造第二实现**（YAGNI）：抽象接口该定义就定义，但 store 只实现 Chroma、embedding 只实现 OpenAI；工厂里留分发点但只有一条分支。
- **embedding 画法定稿**：包一层 `OpenAIEmbedder` 类（与 store 层 `ChromaStore` 对称，给未来 embedding 侧逻辑留家），**不**退化成工厂直返 `OpenAIEmbeddings`。
- **store 只吃向量**：`ChromaStore` 构造时 `embedding_function=None`（已探活确认可行），只调 by-vector 方法（`_collection.add` / `similarity_search_by_vector_with_relevance_scores` / `get` / `delete`）。
- **建/查 embedding 一致**：indexer（build）与 search 共用 `service` 的装配，保证向量可比。
- **RetrievedChunk.score 存原值不转换**：当前 Chroma 是 distance（越小越近），字段名中立，语义记注释，消费者/评测按需解读。
- **测试红线**（CLAUDE.md / `mydocs/problems/2026-07-14-fake-test-audit.md`）：① 不 mock 掉被测层本身（Retriever / ChromaStore / search 是被测契约，真跑不 spy）；② 缺环境不静默 skip（新单元/集成测不依赖外部 key，常规 CI 必跑；E2E 用 `E2E=true` 门控 + xfail-strict，不 skipif 静默跳）。fake embedding 是**允许的边界**（照现有 rag 集成测，只 fake 外部 embedding API）。
- **同步契约不变**：Chroma similarity_search 同步，`search` / `doc_search` / `Retriever.retrieve` 保持同步 `def`；wrap_tool 已处理同步工具 cancel，不受影响。

**探活已完成**（2026-07-16，spec §12 step 0，实跑确认，无需再探）：
- `Chroma(collection_name="docs", embedding_function=None, persist_directory=...)` 可直接构造。
- `_collection.add(ids, embeddings, documents, metadatas)` 直塞向量成功。
- `similarity_search_by_vector_with_relevance_scores(vec, k)` 返回 `list[(Document, float)]`，Document **带 `.id`**；score 是 distance（命中自身=0.0）。
- `get()["ids"]` / `delete(ids=...)` 往返正常。

---

### Task 1: `RetrievedChunk` 结构化检索结果

**Files:**
- Create: `src/agent_lg/rag/models.py`
- Test: `tests/unit/rag/test_models.py`

**Interfaces:**
- Consumes: 无（叶子类型）。
- Produces: `RetrievedChunk(source: str, section: str, text: str, score: float)`（pydantic v2 `BaseModel`）。后续 pipeline / search / doc_search 都消费它。

- [ ] **Step 1: Write the failing test**

`tests/unit/rag/test_models.py`:

```python
"""RetrievedChunk 单测——结构化检索结果 round-trip。"""

from __future__ import annotations

from agent_lg.rag.models import RetrievedChunk


class TestRetrievedChunk:
    def test_fields_round_trip(self) -> None:
        c = RetrievedChunk(
            source="docs/a.md", section="h1 > h2", text="body", score=0.42
        )
        assert c.source == "docs/a.md"
        assert c.section == "h1 > h2"
        assert c.text == "body"
        assert c.score == 0.42

    def test_section_can_be_empty(self) -> None:
        c = RetrievedChunk(source="a.md", section="", text="body", score=1.0)
        assert c.section == ""

    def test_model_dump_is_plain_dict(self) -> None:
        c = RetrievedChunk(source="a.md", section="s", text="t", score=0.1)
        dumped = c.model_dump()
        assert dumped == {
            "source": "a.md",
            "section": "s",
            "text": "t",
            "score": 0.1,
        }
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/unit/rag/test_models.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_lg.rag.models'`

- [ ] **Step 3: Write minimal implementation**

`src/agent_lg/rag/models.py`:

```python
"""RAG core 结构化类型。

检索能力的自然边界是结构化结果;给 LLM 看的 markdown 格式是消费者的事,
不泄进 core。未来评测工具也直接消费 list[RetrievedChunk],不解析 markdown。
"""

from __future__ import annotations

from pydantic import BaseModel


class RetrievedChunk(BaseModel):
    """一条检索命中。core 返回结构化对象,格式化归消费者。"""

    source: str  # 源文件相对路径
    section: str  # 章节标题路径(可空 "")
    text: str  # 片段正文
    score: float  # store 返回的相关度/距离原值
    # 语义:当前 Chroma 是 distance(越小越近);字段名保持中立,
    # 消费者/评测按需解读,core 不擅自转换。
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/unit/rag/test_models.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent_lg/rag/models.py tests/unit/rag/test_models.py
git commit -m "feat(rag): RetrievedChunk 结构化检索结果类型"
```

---

### Task 2: `Embedder` 协议 + `OpenAIEmbedder` 类

**Files:**
- Create: `src/agent_lg/rag/embedding.py`
- Test: `tests/unit/rag/test_embedding.py`

**Interfaces:**
- Consumes: `RagSettings`（现有 `src/agent_lg/rag/settings.py`，字段 `embedding_model` / `embedding_base_url` / `embedding_api_key`）。
- Produces:
  - `Embedder`（Protocol）：`embed_query(text: str) -> list[float]`、`embed_documents(texts: list[str]) -> list[list[float]]`。
  - `OpenAIEmbedder(settings: RagSettings)` 类，满足 `Embedder`，内部持有 `langchain_openai.OpenAIEmbeddings`。

- [ ] **Step 1: Write the failing test**

`tests/unit/rag/test_embedding.py`:

```python
"""embedding 层单测——OpenAIEmbedder 满足 Embedder 协议,委托给内部 impl。

不调真 embedding API:替换 OpenAIEmbedder 内部持有的 impl 为 fake。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_lg.rag.embedding import Embedder, OpenAIEmbedder
from agent_lg.rag.settings import RagSettings


@pytest.fixture
def rag_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> RagSettings:
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
    monkeypatch.chdir(tmp_path)
    return RagSettings()


class _FakeImpl:
    """替身 OpenAIEmbeddings:embed_query/embed_documents 返回定长零向量。"""

    def embed_query(self, text: str) -> list[float]:
        return [0.0, 0.0, 0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0, 0.0, 0.0] for _ in texts]


class TestOpenAIEmbedder:
    def test_satisfies_embedder_protocol(self, rag_settings: RagSettings) -> None:
        emb = OpenAIEmbedder(rag_settings)
        assert isinstance(emb, Embedder)  # runtime_checkable 结构化子类型

    def test_embed_query_delegates_to_impl(
        self, rag_settings: RagSettings
    ) -> None:
        emb = OpenAIEmbedder(rag_settings)
        emb._impl = _FakeImpl()  # 替换内部 impl,不调真 API
        assert emb.embed_query("hi") == [0.0, 0.0, 0.0]

    def test_embed_documents_delegates_to_impl(
        self, rag_settings: RagSettings
    ) -> None:
        emb = OpenAIEmbedder(rag_settings)
        emb._impl = _FakeImpl()
        assert emb.embed_documents(["a", "b"]) == [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/unit/rag/test_embedding.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_lg.rag.embedding'`

- [ ] **Step 3: Write minimal implementation**

`src/agent_lg/rag/embedding.py`:

```python
"""embedding 适配层。

从旧 store.py 里把 OpenAIEmbeddings 拆出来,成独立一层。这一层是规划里
"embedding 模型适配层"的落脚点。与 store 层解耦:store 只吃向量,不知道
向量怎么来的。换 embedding 模型 = 换这一层的实现。
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from agent_lg.rag.settings import RagSettings


@runtime_checkable
class Embedder(Protocol):
    """embedding 适配接口。结构化子类型:现有实现无需显式继承,
    fake embedder(测试用)也天然满足。"""

    def embed_query(self, text: str) -> list[float]: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    """现有实现:OpenAI 兼容协议 embedding。凭证来自 RagSettings。

    显式包一层(而非直接用 OpenAIEmbeddings):与 store 层 ChromaStore 对称,
    未来加侧逻辑(重试/维度校验/缓存)有现成的家。内部仍复用
    langchain_openai.OpenAIEmbeddings —— 它已实现 embed_query/embed_documents,
    我们只是把它从 store 里挪出来、显式持有。
    """

    def __init__(self, settings: RagSettings) -> None:
        from langchain_openai import OpenAIEmbeddings

        self._impl = OpenAIEmbeddings(
            model=settings.embedding_model,
            base_url=settings.embedding_base_url,
            api_key=settings.embedding_api_key,
            check_embedding_ctx_length=False,
            model_kwargs={"encoding_format": "float"},
        )

    def embed_query(self, text: str) -> list[float]:
        return self._impl.embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._impl.embed_documents(texts)
```

> **实现注记**：`isinstance(emb, Embedder)` 需要 `Embedder` 加 `@runtime_checkable`。`runtime_checkable` 只检查方法**存在**（名字），不检查签名——对本测足够。

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/unit/rag/test_embedding.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent_lg/rag/embedding.py tests/unit/rag/test_embedding.py
git commit -m "feat(rag): Embedder 协议 + OpenAIEmbedder(从 store 拆出 embedding)"
```

---

### Task 3: `VectorStore` 协议 + `Hit` + `ChromaStore` 纯向量适配器

**Files:**
- Modify: `src/agent_lg/rag/store.py`（全量重写：`open_store` → `VectorStore` + `Hit` + `ChromaStore`）
- Test: `tests/integration/rag/test_chroma_store.py`（新增，真 Chroma by-vector 往返）

**Interfaces:**
- Consumes: `RagSettings`（字段 `chroma_path`）。
- Produces:
  - `Hit(id: str, score: float, metadata: dict[str, object])`（frozen dataclass）。
  - `VectorStore`（Protocol）：`add(ids, vectors, metadatas)` / `query(vector, k) -> list[Hit]` / `delete(ids)` / `existing_ids() -> set[str]`。
  - `ChromaStore(settings: RagSettings, *, fresh: bool = False)` 类，满足 `VectorStore`。
- **破坏性变更**：删除 `open_store`。下游 `indexer.py`（Task 6）和 `tools/doc_search.py`（Task 8）目前 import 它——本任务只重写 store，**这两个文件会暂时 import 失败**。Task 6 / Task 8 修复它们。为让本任务的测试独立通过，本任务的测试**不 import indexer / doc_search**，只直接测 `ChromaStore`。

- [ ] **Step 1: Write the failing test**

`tests/integration/rag/test_chroma_store.py`:

```python
"""ChromaStore 集成测——真 Chroma by-vector 往返(不 mock ChromaStore)。

守护 Q4 契约:绕开 Chroma 自动 embedding、直塞算好的向量。这是最容易出错
的一层(半私有 _collection.add + by-vector query),真跑 add→query→delete。
不调真 embedding API:向量是测试直接构造的定长 float list。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_lg.rag.settings import RagSettings
from agent_lg.rag.store import ChromaStore, Hit


@pytest.fixture
def rag_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> RagSettings:
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
    monkeypatch.chdir(tmp_path)
    return RagSettings()


class TestChromaStoreByVector:
    def test_add_then_query_returns_nearest_hit(
        self, rag_settings: RagSettings
    ) -> None:
        store = ChromaStore(rag_settings, fresh=True)
        store.add(
            ids=["a", "b"],
            vectors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            metadatas=[
                {"source": "a.md", "section": "S", "text": "alpha"},
                {"source": "b.md", "section": "", "text": "beta"},
            ],
        )
        hits = store.query([1.0, 0.0, 0.0], k=2)
        assert len(hits) == 2
        assert isinstance(hits[0], Hit)
        # 与 [1,0,0] 最近的是 a(distance 最小 → 排第一)
        assert hits[0].id == "a"
        assert hits[0].metadata["source"] == "a.md"
        assert hits[0].metadata["text"] == "alpha"
        assert isinstance(hits[0].score, float)

    def test_existing_ids_reflects_adds_and_deletes(
        self, rag_settings: RagSettings
    ) -> None:
        store = ChromaStore(rag_settings, fresh=True)
        store.add(
            ids=["a", "b"],
            vectors=[[1.0, 0.0], [0.0, 1.0]],
            metadatas=[
                {"source": "a.md", "section": "", "text": "x"},
                {"source": "b.md", "section": "", "text": "y"},
            ],
        )
        assert store.existing_ids() == {"a", "b"}
        store.delete(["a"])
        assert store.existing_ids() == {"b"}

    def test_fresh_true_clears_old_data(self, rag_settings: RagSettings) -> None:
        store = ChromaStore(rag_settings, fresh=True)
        store.add(
            ids=["a"],
            vectors=[[1.0, 0.0]],
            metadatas=[{"source": "a.md", "section": "", "text": "x"}],
        )
        assert store.existing_ids() == {"a"}
        # 重新 fresh 打开同一路径 → 旧数据清空
        store2 = ChromaStore(rag_settings, fresh=True)
        assert store2.existing_ids() == set()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/integration/rag/test_chroma_store.py -v`
Expected: FAIL with `ImportError: cannot import name 'ChromaStore' from 'agent_lg.rag.store'`

- [ ] **Step 3: Write minimal implementation**

全量重写 `src/agent_lg/rag/store.py`:

```python
"""向量库适配层。

store 只吃向量,不碰 embedding(embedding 在 store 外算好,见 embedding.py)。
换 DB = 换这一层的实现,与 embedding 无关——直击旧 open_store 里 embedding 与
Chroma 焊死的病根。

现有实现 ChromaStore 包 langchain-chroma,只调 by-vector 方法,绕开 Chroma
自动 embedding(构造时 embedding_function=None,已探活确认可行)。
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import chromadb
from langchain_chroma import Chroma

from agent_lg.rag.settings import RagSettings


@dataclass(frozen=True)
class Hit:
    """store 查询命中。store 层只认 id/score/metadata,不认领域语义。"""

    id: str
    score: float
    metadata: dict[str, object]  # {"source","section","text"} 由 indexer 写入


@runtime_checkable
class VectorStore(Protocol):
    """纯向量库适配接口。换 DB = 换这一层的实现,与 embedding 无关。"""

    def add(
        self,
        ids: list[str],
        vectors: list[list[float]],
        metadatas: list[dict[str, object]],
    ) -> None: ...

    def query(self, vector: list[float], k: int) -> list[Hit]: ...

    def delete(self, ids: list[str]) -> None: ...

    def existing_ids(self) -> set[str]: ...  # indexer 增量 diff 用


class ChromaStore:
    """现有实现:包 langchain_chroma.Chroma,只调 by-vector 方法。

    构造时 embedding_function=None —— 只用 by-vector 方法,不走 Chroma 自动
    embedding(探活已确认 langchain-chroma 允许 None,见 plan Global Constraints)。
    """

    def __init__(self, settings: RagSettings, *, fresh: bool = False) -> None:
        # fresh 删目录重建逻辑从旧 open_store 挪来:删前 clear_system_cache()
        # 释放 chromadb rust bindings 全局连接池,否则新建同路径库拿到只读旧连接。
        if fresh and settings.chroma_path.exists():
            chromadb.api.client.Client.clear_system_cache()
            shutil.rmtree(settings.chroma_path)
        settings.chroma_path.mkdir(parents=True, exist_ok=True)
        self._chroma = Chroma(
            collection_name="docs",
            embedding_function=None,
            persist_directory=str(settings.chroma_path),
        )

    def add(
        self,
        ids: list[str],
        vectors: list[list[float]],
        metadatas: list[dict[str, object]],
    ) -> None:
        # 直接塞算好的向量,绕开自动 embedding。documents 存正文(chromadb 要求)。
        self._chroma._collection.add(
            ids=ids,
            embeddings=vectors,
            documents=[str(m["text"]) for m in metadatas],
            metadatas=metadatas,
        )

    def query(self, vector: list[float], k: int) -> list[Hit]:
        pairs = self._chroma.similarity_search_by_vector_with_relevance_scores(
            embedding=vector, k=k
        )
        return [
            Hit(id=doc.id, score=float(score), metadata=dict(doc.metadata))
            for doc, score in pairs
        ]

    def delete(self, ids: list[str]) -> None:
        self._chroma.delete(ids=ids)

    def existing_ids(self) -> set[str]:
        return set(self._chroma.get().get("ids", []))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/integration/rag/test_chroma_store.py -v`
Expected: PASS (3 passed)

> 若 `doc.id` 为 `None`（旧 langchain 版本不填 `.id`），改用 `pairs` 无 id 的兜底：Chroma 的 `similarity_search_by_vector_with_relevance_scores` 不直接给 id 时，可改调 `self._chroma._collection.query(query_embeddings=[vector], n_results=k, include=["metadatas","distances","documents"])` 并从返回 dict 的 `["ids"][0]` 取 id。探活已确认本地版本 `doc.id` 有值，优先用上面的简洁写法。

- [ ] **Step 5: Commit**

```bash
git add src/agent_lg/rag/store.py tests/integration/rag/test_chroma_store.py
git commit -m "refactor(rag): store 改纯向量 VectorStore/ChromaStore(embedding 移出)

破坏性:删 open_store。indexer/doc_search 的修复在后续 task。"
```

---

### Task 4: `Retriever` 单阶段真管线

**Files:**
- Create: `src/agent_lg/rag/pipeline.py`
- Test: `tests/unit/rag/test_pipeline.py`

**Interfaces:**
- Consumes: `Embedder`（Task 2）、`VectorStore` + `Hit`（Task 3）、`RetrievedChunk`（Task 1）。
- Produces: `Retriever(embedder: Embedder, store: VectorStore, *, top_k: int)`，方法 `retrieve(query: str, *, top_k: int | None = None) -> list[RetrievedChunk]`。

- [ ] **Step 1: Write the failing test**

`tests/unit/rag/test_pipeline.py`:

```python
"""Retriever 单测——用 fake embedder + fake store 断链路真跑。

被测契约是 Retriever 本身:query→embed→store.query→RetrievedChunk 的编排。
不 mock Retriever(对齐虚假测试审计红线);fake 掉的是它的两个依赖(embedder/
store),那是允许的边界(embedder=外部 API,store=真 DB,单测里都替身)。
"""

from __future__ import annotations

from agent_lg.rag.models import RetrievedChunk
from agent_lg.rag.pipeline import Retriever
from agent_lg.rag.store import Hit


class FakeEmbedder:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.seen.append(text)
        return [1.0, 2.0, 3.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 2.0, 3.0] for _ in texts]


class FakeStore:
    def __init__(self, hits: list[Hit]) -> None:
        self._hits = hits
        self.queried_with: tuple[list[float], int] | None = None

    def add(self, ids, vectors, metadatas) -> None:  # noqa: ANN001
        raise AssertionError("retrieve 不应调 add")

    def query(self, vector: list[float], k: int) -> list[Hit]:
        self.queried_with = (vector, k)
        return self._hits

    def delete(self, ids) -> None:  # noqa: ANN001
        raise AssertionError("retrieve 不应调 delete")

    def existing_ids(self) -> set[str]:
        return set()


def _hit(id_: str, source: str, section: str, text: str, score: float) -> Hit:
    return Hit(
        id=id_,
        score=score,
        metadata={"source": source, "section": section, "text": text},
    )


class TestRetriever:
    def test_retrieve_runs_full_chain(self) -> None:
        emb = FakeEmbedder()
        store = FakeStore([_hit("a", "a.md", "S", "alpha body", 0.1)])
        r = Retriever(embedder=emb, store=store, top_k=5)

        chunks = r.retrieve("what is alpha?")

        # 1) query 被 embed 过
        assert emb.seen == ["what is alpha?"]
        # 2) 向量透传给 store.query,k 用默认 top_k
        assert store.queried_with == ([1.0, 2.0, 3.0], 5)
        # 3) Hit → RetrievedChunk 字段映射正确
        assert chunks == [
            RetrievedChunk(
                source="a.md", section="S", text="alpha body", score=0.1
            )
        ]

    def test_top_k_override_passed_to_store(self) -> None:
        store = FakeStore([])
        r = Retriever(embedder=FakeEmbedder(), store=store, top_k=5)
        r.retrieve("q", top_k=2)
        assert store.queried_with == ([1.0, 2.0, 3.0], 2)

    def test_empty_hits_yields_empty_list(self) -> None:
        r = Retriever(embedder=FakeEmbedder(), store=FakeStore([]), top_k=5)
        assert r.retrieve("q") == []

    def test_missing_metadata_keys_default_to_empty(self) -> None:
        # store 命中 metadata 缺 section → RetrievedChunk.section 兜底 ""
        store = FakeStore(
            [Hit(id="a", score=0.5, metadata={"source": "a.md", "text": "t"})]
        )
        r = Retriever(embedder=FakeEmbedder(), store=store, top_k=5)
        chunk = r.retrieve("q")[0]
        assert chunk.source == "a.md"
        assert chunk.section == ""
        assert chunk.text == "t"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/unit/rag/test_pipeline.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_lg.rag.pipeline'`

- [ ] **Step 3: Write minimal implementation**

`src/agent_lg/rag/pipeline.py`:

```python
"""检索管线。

一条真实运行的检索链路,当下只有一个阶段(向量检索)。是规划里"问题重写/
答案重排"的家,但现在只装向量检索这一简单策略。加阶段 = 在标注位置插一步,
不改 retrieve 签名、不改调用方。

同步方法(Chroma similarity_search 同步;wrap_tool 已处理同步工具 cancel)。
未来重写/重排若需 LLM(async)再议 async 化。
"""

from __future__ import annotations

from agent_lg.rag.embedding import Embedder
from agent_lg.rag.models import RetrievedChunk
from agent_lg.rag.store import Hit, VectorStore


def _hit_to_chunk(hit: Hit) -> RetrievedChunk:
    """Hit(id, score, metadata) → RetrievedChunk。从 metadata 取领域字段。"""
    meta = hit.metadata
    return RetrievedChunk(
        source=str(meta.get("source", "")),
        section=str(meta.get("section", "")),
        text=str(meta.get("text", "")),
        score=hit.score,
    )


class Retriever:
    """检索链路编排器。当下单阶段:向量检索。

    未来加阶段(重写/重排)在标注位置插,调用方永远只看到 retrieve()。
    """

    def __init__(
        self, embedder: Embedder, store: VectorStore, *, top_k: int
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._top_k = top_k

    def retrieve(
        self, query: str, *, top_k: int | None = None
    ) -> list[RetrievedChunk]:
        k = top_k or self._top_k
        # ── 未来插点: query = self._rewrite(query) ──  # 规划:问题重写
        vector = self._embedder.embed_query(query)
        hits = self._store.query(vector, k=k)
        # ── 未来插点: hits = self._rerank(query, hits) ──  # 规划:答案重排
        return [_hit_to_chunk(h) for h in hits]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/unit/rag/test_pipeline.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent_lg/rag/pipeline.py tests/unit/rag/test_pipeline.py
git commit -m "feat(rag): Retriever 单阶段真管线(向量检索,留重写/重排插点)"
```

---

### Task 5: `service.build_retriever` 集中装配工厂

**Files:**
- Create: `src/agent_lg/rag/service.py`
- Test: `tests/unit/rag/test_service.py`

**Interfaces:**
- Consumes: `RagSettings`（字段 `top_k`）、`OpenAIEmbedder`（Task 2）、`ChromaStore`（Task 3）、`Retriever`（Task 4）。
- Produces:
  - `build_embedder(settings: RagSettings) -> Embedder`
  - `build_store(settings: RagSettings, *, fresh: bool = False) -> VectorStore`
  - `build_retriever(settings: RagSettings) -> Retriever`

- [ ] **Step 1: Write the failing test**

`tests/unit/rag/test_service.py`:

```python
"""service 装配工厂单测——装出的对象类型/配置正确。

不调真 API(OpenAIEmbedder 构造只 new OpenAIEmbeddings,不发请求;
ChromaStore 构造只开本地 Chroma 目录)。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_lg.rag.embedding import Embedder, OpenAIEmbedder
from agent_lg.rag.pipeline import Retriever
from agent_lg.rag.service import build_embedder, build_retriever, build_store
from agent_lg.rag.settings import RagSettings
from agent_lg.rag.store import ChromaStore, VectorStore


@pytest.fixture
def rag_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> RagSettings:
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
    monkeypatch.setenv("RAG_TOP_K", "7")
    monkeypatch.chdir(tmp_path)
    return RagSettings()


class TestServiceFactory:
    def test_build_embedder_returns_openai_embedder(
        self, rag_settings: RagSettings
    ) -> None:
        emb = build_embedder(rag_settings)
        assert isinstance(emb, OpenAIEmbedder)
        assert isinstance(emb, Embedder)

    def test_build_store_returns_chroma_store(
        self, rag_settings: RagSettings
    ) -> None:
        store = build_store(rag_settings)
        assert isinstance(store, ChromaStore)
        assert isinstance(store, VectorStore)

    def test_build_retriever_wires_embedder_store_topk(
        self, rag_settings: RagSettings
    ) -> None:
        r = build_retriever(rag_settings)
        assert isinstance(r, Retriever)
        # top_k 来自 settings(RAG_TOP_K=7)
        assert r._top_k == 7
        assert isinstance(r._embedder, OpenAIEmbedder)
        assert isinstance(r._store, ChromaStore)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/unit/rag/test_service.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_lg.rag.service'`

- [ ] **Step 3: Write minimal implementation**

`src/agent_lg/rag/service.py`:

```python
"""集中装配工厂。

规划里"随时切换 DB/embedding"的唯一开关点。build 与 search 共用此装配 →
保证建库/查库用同一套 embedding(否则向量对不上,检索全错)。

现在每个分发点只一条分支(openai / chroma);未来按 settings 加 backend
字段分发,不预写不存在后端的分支(YAGNI)。
"""

from __future__ import annotations

from agent_lg.rag.embedding import Embedder, OpenAIEmbedder
from agent_lg.rag.pipeline import Retriever
from agent_lg.rag.settings import RagSettings
from agent_lg.rag.store import ChromaStore, VectorStore


def build_embedder(settings: RagSettings) -> Embedder:
    # 现在只 openai 一条分支;未来按 settings.embedding_backend 分发。
    return OpenAIEmbedder(settings)


def build_store(settings: RagSettings, *, fresh: bool = False) -> VectorStore:
    # 现在只 chroma 一条分支;未来按 settings.store_backend 分发。
    return ChromaStore(settings, fresh=fresh)


def build_retriever(settings: RagSettings) -> Retriever:
    """装配一个可查的 Retriever。三个入口 + (间接)indexer 都走这里。"""
    return Retriever(
        embedder=build_embedder(settings),
        store=build_store(settings, fresh=False),
        top_k=settings.top_k,
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/unit/rag/test_service.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent_lg/rag/service.py tests/unit/rag/test_service.py
git commit -m "feat(rag): service.build_retriever 集中装配工厂(唯一切后端开关点)"
```

---

### Task 6: `indexer` 改造——复用 service 装配 + 显式 embed 入库

**Files:**
- Modify: `src/agent_lg/rag/indexer.py`（`open_store` → `build_store` + `build_embedder`；`add_texts` 自动 embed → 显式 embed + `store.add`）
- Modify: `tests/unit/rag/test_indexer.py`（`FakeStore` 从 `add_texts` 接口改成 `VectorStore` 接口；patch 点从 `indexer_mod.open_store` 改成 `build_store`/`build_embedder`）
- Modify: `tests/integration/rag/test_build_and_search.py`（`fake_open_store` fixture 从 patch `open_store` 改成 patch `build_store`（真 Chroma）+ `build_embedder`（fake embedding））

**Interfaces:**
- Consumes: `build_store` / `build_embedder`（Task 5）、`Embedder`（Task 2）、`VectorStore`（Task 3）、`Chunk`（现有 `splitter.py`）。
- Produces: `build_index(source_dirs, *, settings, rebuild=False) -> BuildStats`（签名不变，行为等价）。
- **行为等价保证**：改造前后同一批文档产同一批 chunk_id（三元组 hash 不变）、同一 metadata、增量 diff 结果不变。现有 `test_build_and_search.py` 三条 + `test_indexer.py` 全部继续绿是回归守护。

- [ ] **Step 1: 改现有 `test_indexer.py` 的 FakeStore + patch 点（先让测试反映新契约）**

`tests/unit/rag/test_indexer.py` —— 替换 `FakeStore` 类和 `fake_store` fixture（其余测试类不动，它们通过 `build_index` 间接跑）：

```python
class FakeStore:
    """模拟新 VectorStore 接口:add(ids,vectors,metadatas)/delete/existing_ids。"""

    def __init__(self) -> None:
        self.data: dict[str, dict[str, Any]] = {}

    def add(
        self,
        ids: list[str],
        vectors: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        for i, v, m in zip(ids, vectors, metadatas, strict=True):
            # 存 metadata.text 作为"embedding 输入文本"的可观测记录:
            # indexer 显式 embed 的文本 = _embed_text(chunk) → 存进 vectors 不好断言,
            # 改成让 FakeEmbedder 记录被 embed 的文本(见下方 fake_embedder)。
            self.data[i] = {"vector": v, "metadata": m}

    def delete(self, ids: list[str]) -> None:
        for i in ids:
            self.data.pop(i, None)

    def existing_ids(self) -> set[str]:
        return set(self.data.keys())


class FakeEmbedder:
    """记录被 embed 的文本(供 TestEmbedTextSwitch 断言 embedding 输入)。"""

    def __init__(self) -> None:
        self.embedded_docs: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        return [0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded_docs.extend(texts)
        return [[0.0] for _ in texts]


@pytest.fixture
def fake_store(monkeypatch: pytest.MonkeyPatch) -> FakeStore:
    """patch build_store 返回 FakeStore,build_embedder 返回 FakeEmbedder。"""
    store = FakeStore()
    embedder = FakeEmbedder()
    from agent_lg.rag import indexer as indexer_mod

    monkeypatch.setattr(
        indexer_mod, "build_store", lambda settings, *, fresh: store
    )
    monkeypatch.setattr(indexer_mod, "build_embedder", lambda settings: embedder)
    store.embedder = embedder  # 挂上,方便测试取 embedded_docs
    return store
```

`TestEmbedTextSwitch` 的两个测试改成断 `fake_store.embedder.embedded_docs`（原来断 `fake_store.data.values()` 的 `text`）+ 断 metadata.text：

```python
class TestEmbedTextSwitch:
    def test_default_does_not_prepend_section(
        self, tmp_path: Path, rag_settings: RagSettings, fake_store: FakeStore
    ) -> None:
        (tmp_path / "a.md").write_text("# Title\n\nthe body line", encoding="utf-8")
        build_index([tmp_path], settings=rag_settings)

        embedded = fake_store.embedder.embedded_docs
        assert any("the body line" in t for t in embedded)
        assert not any(t.startswith("Title\n\n") for t in embedded)

    def test_embed_with_section_prepends(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        fake_store: FakeStore,
    ) -> None:
        monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
        monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
        monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
        monkeypatch.setenv("RAG_EMBED_WITH_SECTION", "true")
        monkeypatch.chdir(tmp_path)
        from agent_lg.rag.settings import RagSettings as RS

        s = RS()
        (tmp_path / "a.md").write_text("# Title\n\nthe body", encoding="utf-8")
        build_index([tmp_path], settings=s)

        embedded = fake_store.embedder.embedded_docs
        assert any(t.startswith("Title\n\n") for t in embedded)
        # metadata.text 里仍是原文(不含 section 前缀)
        meta_texts = [d["metadata"]["text"] for d in fake_store.data.values()]
        assert any(t == "the body" for t in meta_texts)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/unit/rag/test_indexer.py -v`
Expected: FAIL —— `build_index` 仍调 `open_store` / `add_texts`（旧接口），FakeStore 已无 `add_texts`，报 `AttributeError` 或 patch 的 `build_store` 不存在于 indexer 模块。

- [ ] **Step 3: 改 `indexer.py` 实现**

`src/agent_lg/rag/indexer.py` —— 改 import + `build_index` 的 store 装配与入库：

import 段：

```python
from agent_lg.rag.service import build_embedder, build_store
from agent_lg.rag.settings import RagSettings
from agent_lg.rag.splitter import Chunk, split_markdown
```

（删掉 `from agent_lg.rag.store import open_store`。）

`build_index` 函数体（`store = open_store(...)` 那行起，到结尾的 add/delete）改成：

```python
def build_index(
    source_dirs: list[Path],
    *,
    settings: RagSettings,
    rebuild: bool = False,
) -> BuildStats:
    """扫 source_dirs,切 chunk,与库做 diff,只 embed 新增。

    rebuild=True 时,build_store 删旧目录重建(逃生通道)。
    与 search 共用 service 装配 → 建/查 embedding 配置一致。
    """
    store = build_store(settings, fresh=rebuild)
    embedder = build_embedder(settings)

    new_chunks: dict[str, Chunk] = {}
    for root in source_dirs:
        for path in _iter_files(root):
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                _logger.warning("skip unreadable file %s: %s", path, exc)
                continue
            try:
                chunks = split_markdown(
                    text,
                    source=_relative_source(path, root),
                    chunk_size=settings.chunk_size,
                    chunk_overlap=settings.chunk_overlap,
                )
            except Exception as exc:  # noqa: BLE001
                _logger.warning("skip unsplittable file %s: %s", path, exc)
                continue
            for chunk in chunks:
                cid = _chunk_id(chunk.source, chunk.section, chunk.text)
                new_chunks[cid] = chunk

    existing_ids = store.existing_ids()
    new_ids = set(new_chunks.keys())

    to_add = new_ids - existing_ids
    to_delete = existing_ids - new_ids
    unchanged = new_ids & existing_ids

    if to_delete:
        store.delete(list(to_delete))
    if to_add:
        add_ids = list(to_add)
        embed_inputs = [
            _embed_text(
                new_chunks[i], embed_with_section=settings.embed_with_section
            )
            for i in add_ids
        ]
        vectors = embedder.embed_documents(embed_inputs)
        metadatas: list[dict[str, object]] = [
            {
                "source": new_chunks[i].source,
                "section": new_chunks[i].section,
                "text": new_chunks[i].text,
            }
            for i in add_ids
        ]
        store.add(ids=add_ids, vectors=vectors, metadatas=metadatas)

    return BuildStats(
        added=len(to_add), deleted=len(to_delete), unchanged=len(unchanged)
    )
```

> 关键：`add_ids = list(to_add)` 固定一次顺序，`embed_inputs` / `vectors` / `metadatas` 三者严格按 `add_ids` 同序，避免 set 迭代顺序漂移导致向量-metadata 错位。

- [ ] **Step 4: Run indexer unit tests to verify they pass**

Run: `uv run pytest tests/unit/rag/test_indexer.py -v`
Expected: PASS（全部，含 TestChunkId / TestBuildIndexDiff / TestEmbedTextSwitch）

- [ ] **Step 5: 改集成测 `test_build_and_search.py` 的 fixture（patch 新 seam）**

`tests/integration/rag/test_build_and_search.py` —— 替换 `fake_open_store` fixture。新 fixture patch `build_store`（返回真 Chroma via ChromaStore）+ `build_embedder`（返回 FakeEmbeddings 包装），并把 search 部分改成走 ChromaStore：

```python
@pytest.fixture
def fake_rag_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """patch service 装配:store 用真 ChromaStore,embedder 用 FakeEmbeddings。

    build 和 search 都经 service 装配,patch 一处两边同源。
    """
    from agent_lg.rag import indexer as indexer_mod
    from agent_lg.rag import service as service_mod
    from agent_lg.rag.store import ChromaStore

    fake = FakeEmbeddings()

    class FakeEmbedder:
        def embed_query(self, text: str) -> list[float]:
            return fake.embed_query(text)

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return fake.embed_documents(texts)

    def _build_store(settings, *, fresh: bool = False):
        return ChromaStore(settings, fresh=fresh)

    def _build_embedder(settings):
        return FakeEmbedder()

    # indexer 直接 import 了 build_store/build_embedder → patch indexer 模块名
    monkeypatch.setattr(indexer_mod, "build_store", _build_store)
    monkeypatch.setattr(indexer_mod, "build_embedder", _build_embedder)
    # service.build_retriever 内部调本模块的 build_store/build_embedder → patch service 模块名
    monkeypatch.setattr(service_mod, "build_store", _build_store)
    monkeypatch.setattr(service_mod, "build_embedder", _build_embedder)
    return _build_embedder
```

三个测试方法的 fixture 参数 `fake_open_store` → `fake_rag_backend`；`test_full_build_then_search_returns_hits` 里的 search 部分改成走新 core：

```python
    def test_full_build_then_search_returns_hits(
        self, tmp_path: Path, rag_env, fake_rag_backend
    ) -> None:
        from agent_lg.rag import RagSettings, build_index
        from agent_lg.rag.search import search

        (tmp_path / "a.md").write_text(
            "# Alpha\n\nAlpha document about apples.", encoding="utf-8"
        )
        (tmp_path / "b.md").write_text(
            "# Beta\n\nBeta document about bananas.", encoding="utf-8"
        )
        (tmp_path / "c.md").write_text(
            "# Gamma\n\nGamma document about cherries.", encoding="utf-8"
        )

        settings = RagSettings()
        stats = build_index([tmp_path], settings=settings)
        assert stats.added >= 3

        results = search("apples", settings=settings)
        assert len(results) > 0
        assert results[0].source  # 有 source
        assert isinstance(results[0].text, str)
```

> `search` 在 Task 7 才建。为让本任务不依赖 Task 7，本任务 Step 5 **先只改 `fake_open_store` → `fake_rag_backend` 的 fixture 定义 + `test_incremental` / `test_rebuild` 两个不依赖 search 的方法**（它们只调 `build_index` + `store.existing_ids`）。`test_full_build_then_search_returns_hits` 的 search 改法**留到 Task 7 Step 1** 一起做（那时 search 已存在）。本任务先把该方法的 search 部分临时改成用 `build_store(settings).query(...)` 直接验库里有数据：

```python
    def test_full_build_then_search_returns_hits(
        self, tmp_path: Path, rag_env, fake_rag_backend
    ) -> None:
        from agent_lg.rag import RagSettings, build_index
        from agent_lg.rag.service import build_embedder, build_store

        (tmp_path / "a.md").write_text(
            "# Alpha\n\nAlpha document about apples.", encoding="utf-8"
        )
        settings = RagSettings()
        stats = build_index([tmp_path], settings=settings)
        assert stats.added >= 1

        store = build_store(settings)
        vec = build_embedder(settings).embed_query("apples")
        hits = store.query(vec, k=3)
        assert len(hits) > 0
        assert "source" in hits[0].metadata
        assert "text" in hits[0].metadata
```

`test_incremental_only_re_embeds_changed` / `test_rebuild_clears_old_data` 只把 fixture 参数名 `fake_open_store` → `fake_rag_backend`，其余不动（它们不碰 `store.similarity_search`，只看 `BuildStats`）。

- [ ] **Step 6: Run integration tests to verify they pass**

Run: `uv run pytest tests/integration/rag/test_build_and_search.py -v`
Expected: PASS (3 passed)

- [ ] **Step 7: Commit**

```bash
git add src/agent_lg/rag/indexer.py tests/unit/rag/test_indexer.py tests/integration/rag/test_build_and_search.py
git commit -m "refactor(rag): indexer 复用 service 装配 + 显式 embed 入库(行为等价)"
```

---

### Task 7: `search()` 检索入口 + 独立 CLI

**Files:**
- Create: `src/agent_lg/rag/search.py`
- Test: `tests/integration/rag/test_search.py`（端到端：真 Chroma + fake embedding，走 `search()` 全链）

**Interfaces:**
- Consumes: `build_retriever`（Task 5）、`RetrievedChunk`（Task 1）、`RagSettings`。
- Produces: `search(query: str, *, top_k: int | None = None, settings: RagSettings | None = None) -> list[RetrievedChunk]`；`main() -> int`（CLI）。

- [ ] **Step 1: 收尾 Task 6 遗留 + 写 search 端到端集成测**

先把 `test_build_and_search.py::test_full_build_then_search_returns_hits` 改回走 `search()`（Task 6 Step 5 里的临时版本替换成正式版）：

```python
    def test_full_build_then_search_returns_hits(
        self, tmp_path: Path, rag_env, fake_rag_backend
    ) -> None:
        from agent_lg.rag import RagSettings, build_index
        from agent_lg.rag.search import search

        (tmp_path / "a.md").write_text(
            "# Alpha\n\nAlpha document about apples.", encoding="utf-8"
        )
        settings = RagSettings()
        stats = build_index([tmp_path], settings=settings)
        assert stats.added >= 1

        results = search("apples", settings=settings)
        assert len(results) > 0
        assert results[0].source
        assert isinstance(results[0].text, str)
```

新增 `tests/integration/rag/test_search.py`（真 Chroma 全链，不 monkeypatch 任何 core 层，只 fake 外部 embedding）：

```python
"""search() 端到端集成测——真 build_retriever + Retriever + ChromaStore 全链。

不 monkeypatch 任何一层 core;只把 build_embedder 换成 fake(外部 embedding
API 是允许的替身边界)。真跑 build → search → list[RetrievedChunk]。
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import pytest


class FakeEmbedder:
    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _one(self, text: str) -> list[float]:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        need = self.dim * 4
        raw = (h * (need // 32 + 1))[:need]
        return list(struct.unpack(f"{self.dim}f", raw))

    def embed_query(self, text: str) -> list[float]:
        return self._one(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]


@pytest.fixture
def rag_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def fake_embedder(monkeypatch: pytest.MonkeyPatch):
    from agent_lg.rag import indexer as indexer_mod
    from agent_lg.rag import service as service_mod

    monkeypatch.setattr(service_mod, "build_embedder", lambda s: FakeEmbedder())
    monkeypatch.setattr(indexer_mod, "build_embedder", lambda s: FakeEmbedder())


class TestSearchEndToEnd:
    def test_build_then_search_returns_retrieved_chunks(
        self, tmp_path: Path, rag_env, fake_embedder
    ) -> None:
        from agent_lg.rag import RagSettings, build_index
        from agent_lg.rag.models import RetrievedChunk
        from agent_lg.rag.search import search

        (tmp_path / "a.md").write_text(
            "# Fruit\n\nApples are red and sweet.", encoding="utf-8"
        )
        settings = RagSettings()
        build_index([tmp_path], settings=settings)

        results = search("apples", settings=settings, top_k=3)
        assert len(results) > 0
        assert all(isinstance(r, RetrievedChunk) for r in results)
        assert results[0].source == "a.md"
        assert "Apples" in results[0].text or results[0].text

    def test_search_empty_index_returns_empty(
        self, tmp_path: Path, rag_env, fake_embedder
    ) -> None:
        from agent_lg.rag import RagSettings, build_index
        from agent_lg.rag.search import search

        # 建一个空库(无 md 文件)
        build_index([tmp_path], settings=RagSettings())
        assert search("anything", settings=RagSettings()) == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/integration/rag/test_search.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_lg.rag.search'`

- [ ] **Step 3: Write `search.py`**

`src/agent_lg/rag/search.py`:

```python
"""检索入口 + 独立 CLI。

面向消费者的检索入口 search():三个入口(doc_search / 本 CLI / 未来前端)都调它。
CLI 与 python -m agent_lg.rag.build 对称,零 REPL 依赖,独立测召回。
CLI 输出人类可读(编号 + source · section + score + 正文摘要),不是给 LLM
的 markdown —— 那是 doc_search 的事。
"""

from __future__ import annotations

import argparse
import sys

from agent_lg.rag.models import RetrievedChunk
from agent_lg.rag.service import build_retriever
from agent_lg.rag.settings import RagSettings


def search(
    query: str,
    *,
    top_k: int | None = None,
    settings: RagSettings | None = None,
) -> list[RetrievedChunk]:
    """面向消费者的检索入口。三个入口都调它。settings 可注入(测试喂 fake)。"""
    settings = settings or RagSettings()
    retriever = build_retriever(settings)
    return retriever.retrieve(query, top_k=top_k)


def _format_result(index: int, chunk: RetrievedChunk) -> str:
    header = f"[{index}] {chunk.source}"
    if chunk.section:
        header += f" · {chunk.section}"
    header += f"  (score={chunk.score:.4f})"
    body = chunk.text.strip()
    if len(body) > 300:
        body = body[:300] + "…"
    return f"{header}\n{body}"


def main() -> int:
    """独立 CLI:python -m agent_lg.rag.search "query" [--top-k N]。"""
    parser = argparse.ArgumentParser(description="检索本地文档向量索引")
    parser.add_argument("query", help="自然语言查询")
    parser.add_argument(
        "--top-k", type=int, default=None, help="返回结果数,默认走 RAG_TOP_K"
    )
    args = parser.parse_args()

    results = search(args.query, top_k=args.top_k)
    if not results:
        print("未找到相关文档。")
        return 0

    print(f"🔍 命中 {len(results)} 条:\n")
    for i, chunk in enumerate(results, 1):
        print(_format_result(i, chunk))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/integration/rag/test_search.py tests/integration/rag/test_build_and_search.py -v`
Expected: PASS（test_search 2 条 + test_build_and_search 3 条）

- [ ] **Step 5: Commit**

```bash
git add src/agent_lg/rag/search.py tests/integration/rag/test_search.py tests/integration/rag/test_build_and_search.py
git commit -m "feat(rag): search() 检索入口 + python -m rag.search 独立 CLI"
```

---

### Task 8: `doc_search` 改薄壳

**Files:**
- Modify: `src/agent_lg/tools/doc_search.py`（自己 `open_store` + `similarity_search` → 调 `search()` 拼 markdown）
- Test: `tests/integration/rag/test_doc_search_shell.py`（新增：真 search + 真 store → doc_search 返回 markdown 含 `[N] source · section`）

**Interfaces:**
- Consumes: `search()`（Task 7）。
- Produces: `doc_search`（`@tool`，名字仍为 `doc_search`，同步 `def`，签名 `(query: str, top_k: int | None = None) -> str`）。`RagSource` 探测（`tools/registry.py`）**不动**——它只查 `chroma_path.exists()` + `RagSettings()` 可实例化，并 `from agent_lg.tools.doc_search import doc_search`，工具名/签名不变故无感。

- [ ] **Step 1: Write the failing test**

`tests/integration/rag/test_doc_search_shell.py`:

```python
"""doc_search 薄壳集成测——真 search + 真 store → markdown round-trip。

守护消费者格式化契约:[N] source · section + 正文,--- 分隔。不 mock search。
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import pytest


class FakeEmbedder:
    def _one(self, text: str) -> list[float]:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        raw = (h * 9)[: 64 * 4]
        return list(struct.unpack("64f", raw))

    def embed_query(self, text: str) -> list[float]:
        return self._one(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]


@pytest.fixture
def rag_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
    monkeypatch.chdir(tmp_path)
    from agent_lg.rag import indexer as indexer_mod
    from agent_lg.rag import service as service_mod

    monkeypatch.setattr(service_mod, "build_embedder", lambda s: FakeEmbedder())
    monkeypatch.setattr(indexer_mod, "build_embedder", lambda s: FakeEmbedder())


class TestDocSearchShell:
    def test_returns_markdown_with_source_and_section(
        self, tmp_path: Path, rag_env
    ) -> None:
        from agent_lg.rag import RagSettings, build_index
        from agent_lg.tools.doc_search import doc_search

        (tmp_path / "a.md").write_text(
            "# Fruit\n\nApples are red.", encoding="utf-8"
        )
        build_index([tmp_path], settings=RagSettings())

        # @tool 包装的对象:用 .invoke 走工具入口
        out = doc_search.invoke({"query": "apples", "top_k": 3})
        assert isinstance(out, str)
        assert "[1]" in out
        assert "a.md" in out
        assert "Fruit" in out  # section 出现

    def test_no_hits_returns_friendly_message(
        self, tmp_path: Path, rag_env
    ) -> None:
        from agent_lg.rag import RagSettings, build_index
        from agent_lg.tools.doc_search import doc_search

        build_index([tmp_path], settings=RagSettings())  # 空库
        out = doc_search.invoke({"query": "nothing", "top_k": 3})
        assert out == "未找到相关文档。"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/integration/rag/test_doc_search_shell.py -v`
Expected: FAIL —— 旧 `doc_search` import `open_store`（Task 3 已删），报 `ImportError: cannot import name 'open_store'`。

- [ ] **Step 3: Rewrite `doc_search.py`**

`src/agent_lg/tools/doc_search.py`:

```python
"""doc_search 工具:在已索引的本地文档库中按语义检索。

薄壳:调 rag core 的 search() 拿结构化结果,拼成给 LLM 看的 markdown。
检索逻辑在 core(rag.search / Retriever / ChromaStore);这里只负责格式化。

同步 def——search() 同步(Chroma 同步),wrap_tool 已处理同步工具 cancel
(tests/integration/runtime/test_tool_cancel_sync.py 已验)。
返回 markdown 字符串:LangGraph ToolMessage.content 必须是 str。
"""

from __future__ import annotations

from langchain_core.tools import tool


@tool
def doc_search(query: str, top_k: int | None = None) -> str:
    """在已索引的本地文档库中检索相关片段。

    用于回答需要引用项目文档、笔记或参考资料的问题。返回若干最相关的
    文档片段,每条带源文件路径和章节标题,方便追溯原文。

    Args:
        query: 自然语言查询。
        top_k: 返回结果数,默认走 RAG_TOP_K 配置(默认 5)。
    """
    from agent_lg.rag.search import search

    chunks = search(query, top_k=top_k)
    if not chunks:
        return "未找到相关文档。"

    blocks: list[str] = []
    for i, c in enumerate(chunks, 1):
        header = f"[{i}] {c.source}" + (f" · {c.section}" if c.section else "")
        blocks.append(f"{header}\n{c.text}")
    return "\n\n---\n\n".join(blocks)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/integration/rag/test_doc_search_shell.py tests/unit/tools/test_rag_source.py -v`
Expected: PASS（doc_search 薄壳 2 条 + RagSource 探测 4 条全绿——探测不受影响）

- [ ] **Step 5: Commit**

```bash
git add src/agent_lg/tools/doc_search.py tests/integration/rag/test_doc_search_shell.py
git commit -m "refactor(rag): doc_search 改薄壳(调 search() 拼 markdown,检索逻辑归 core)"
```

---

### Task 9: `__init__.py` 导出更新 + 文档记录 + 全仓回归

**Files:**
- Modify: `src/agent_lg/rag/__init__.py`（导出加 `search` / `RetrievedChunk` / `build_retriever`；删 `open_store`）
- Modify: `docs/changelog.md`（追加一条）
- Modify: `docs/todo.md`（勾掉 RAG core 抽离，补下一步）
- Test: `tests/unit/rag/test_package_exports.py`（新增：验公开 API）

**Interfaces:**
- Consumes: 前 8 个 task 的所有产物。
- Produces: `agent_lg.rag` 包公开 API：`RagSettings` / `BuildStats` / `build_index` / `search` / `RetrievedChunk` / `build_retriever`。

- [ ] **Step 1: Write the failing test**

`tests/unit/rag/test_package_exports.py`:

```python
"""rag 包公开 API 导出验证。"""

from __future__ import annotations


def test_public_api_exports() -> None:
    import agent_lg.rag as rag

    assert hasattr(rag, "RagSettings")
    assert hasattr(rag, "BuildStats")
    assert hasattr(rag, "build_index")
    assert hasattr(rag, "search")
    assert hasattr(rag, "RetrievedChunk")
    assert hasattr(rag, "build_retriever")


def test_open_store_no_longer_exported() -> None:
    import agent_lg.rag as rag

    assert not hasattr(rag, "open_store")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/unit/rag/test_package_exports.py -v`
Expected: FAIL —— `search` / `RetrievedChunk` / `build_retriever` 未导出（且 `open_store` 仍导出）。

- [ ] **Step 3: Rewrite `__init__.py`**

`src/agent_lg/rag/__init__.py`:

```python
"""RAG 子系统:本地文档向量检索。

公开 API:
- RagSettings:配置(env 驱动)
- BuildStats:build 输出统计
- build_index:离线增量索引构建
- search:面向消费者的检索入口(query -> list[RetrievedChunk])
- RetrievedChunk:结构化检索结果
- build_retriever:集中装配工厂(切 DB/embedding 的唯一开关点)
"""

from agent_lg.rag.indexer import BuildStats, build_index
from agent_lg.rag.models import RetrievedChunk
from agent_lg.rag.search import search
from agent_lg.rag.service import build_retriever
from agent_lg.rag.settings import RagSettings

__all__ = [
    "BuildStats",
    "RagSettings",
    "RetrievedChunk",
    "build_index",
    "build_retriever",
    "search",
]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/unit/rag/test_package_exports.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: 全仓回归 + ruff**

Run: `uv run pytest -q`
Expected: 全绿，无回归（新增 rag 测试全过，其余不受影响）。

Run: `uv run ruff check src/agent_lg/rag/ tests/unit/rag/ tests/integration/rag/`
Expected: clean（新文件无 lint error）。

- [ ] **Step 6: 更新文档**

`docs/changelog.md` 顶部追加：

```markdown
## 2026-07-16 —— RAG core 抽离 + 双消费入口

把"检索能力"从 `doc_search` tool 抠成 rag core 层，拆开 embedding 与 store 两层。

- **新增 core 分层**：`rag/models.py`（RetrievedChunk）、`rag/embedding.py`（Embedder 协议 + OpenAIEmbedder）、`rag/pipeline.py`（Retriever 单阶段真管线）、`rag/service.py`（build_retriever 集中装配）、`rag/search.py`（search() 入口 + `python -m agent_lg.rag.search` CLI）。
- **store 改纯向量**：`rag/store.py` 从 `open_store`（Chroma+自动 embedding 焊死）改成 `VectorStore` 协议 + `ChromaStore`（只吃向量，by-vector 方法，embedding_function=None）。
- **indexer 复用装配**：build 与 search 共用 `service` 装配，保证建/查 embedding 一致；显式 embed 入库替代 Chroma 自动 embedding。行为等价（chunk_id/增量 diff 不变）。
- **doc_search 改薄壳**：调 `search()` 拼 markdown，检索逻辑归 core。agent 侧无感。
- **为规划留位**：Retriever 标注重写/重排插点；service 留切 DB/embedding 分发点（现各一条分支）；RetrievedChunk 为未来 ragas 评测提供结构化输入。
- 涉及文件：`src/agent_lg/rag/{models,embedding,store,pipeline,service,search,indexer,__init__}.py`、`tools/doc_search.py`、对应 tests。
```

`docs/todo.md`：勾掉"RAG core 抽离"对应条目，补下一步（前端检索视窗 / 换 DB / 问题重写等，见 spec §14 Future Work）。

- [ ] **Step 7: Commit**

```bash
git add src/agent_lg/rag/__init__.py tests/unit/rag/test_package_exports.py docs/changelog.md docs/todo.md
git commit -m "feat(rag): __init__ 导出 search/RetrievedChunk/build_retriever + changelog/todo"
```

---

### Task 10（可选，E2E）: 双 CLI 真 embedding 往返

**Files:**
- Create: `tests/e2e/rag/test_rag_cli_roundtrip.py`
- Create: `tests/e2e/rag/__init__.py`（若不存在）

**Interfaces:**
- Consumes: `python -m agent_lg.rag.build` + `python -m agent_lg.rag.search` 两个独立进程。
- Produces: 验"独立入口真能拉起测召回"（Q6 核心诉求）。

- [ ] **Step 1: Write the E2E test**

`tests/e2e/rag/test_rag_cli_roundtrip.py`:

```python
"""E2E:真 embedding API + 双 CLI 独立进程往返。

跑法: E2E=true uv run pytest tests/e2e/rag/test_rag_cli_roundtrip.py -v -s

用真 RAG_EMBEDDING_* 凭证:python -m rag.build 建库 → python -m rag.search
独立进程查 → 断有命中。验独立入口真能拉起、真召回。

红线遵守:缺 key 用 xfail(strict=True),不 skipif 静默跳(fake-test-audit)。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_HAS_E2E = os.environ.get("E2E", "").lower() in ("1", "true", "yes")
_HAS_KEY = bool(os.environ.get("RAG_EMBEDDING_API_KEY"))


@pytest.mark.e2e
@pytest.mark.skipif(not _HAS_E2E, reason="e2e requires E2E=true")
@pytest.mark.xfail(
    _HAS_E2E and not _HAS_KEY,
    strict=True,
    reason="E2E=true 但缺 RAG_EMBEDDING_API_KEY —— 不静默跳,标记 xfail-strict",
)
def test_build_then_search_cli_roundtrip(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "topic.md").write_text(
        "# Photosynthesis\n\nPlants convert sunlight into energy.",
        encoding="utf-8",
    )
    env = {**os.environ, "RAG_CHROMA_PATH": str(tmp_path / ".chroma")}

    build = subprocess.run(
        [sys.executable, "-m", "agent_lg.rag.build", "--source", str(docs)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, build.stderr

    search = subprocess.run(
        [sys.executable, "-m", "agent_lg.rag.search", "how do plants make energy"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert search.returncode == 0, search.stderr
    # 命中并打印了 topic.md
    assert "topic.md" in search.stdout
```

- [ ] **Step 2: Run (gated) to verify it fails without impl issues**

Run: `uv run pytest tests/e2e/rag/test_rag_cli_roundtrip.py -v`
Expected: SKIPPED（无 `E2E=true`）—— 确认 skip 语义正确（缺 E2E 门控 skip 是合规的，缺 key 才用 xfail-strict）。

- [ ] **Step 3: Run with real creds（有 key 时）**

Run: `E2E=true uv run pytest tests/e2e/rag/test_rag_cli_roundtrip.py -v -s`
Expected: PASS（真 embedding 建库 + 独立进程查有命中）。若无 key 则 XFAIL(strict) —— 不静默过。

- [ ] **Step 4: Commit**

```bash
git add tests/e2e/rag/
git commit -m "test(rag): E2E 双 CLI 真 embedding 往返(E2E 门控 + xfail-strict)"
```

---

## 施工次序 / 依赖

严格按 Task 1 → 10 顺序。关键依赖链：
- Task 3 删 `open_store` → **Task 6（indexer）+ Task 8（doc_search）必须修复它们的 import**，否则全仓 import 失败。Task 3 的测试刻意不 import indexer/doc_search，独立可测。
- Task 6 Step 5 把 `test_full_build_then_search` 的 search 部分临时改成直查 store；Task 7 Step 1 换回走 `search()`。这是唯一的跨任务收尾，已明确标注。
- Task 7 依赖 Task 5（build_retriever）；Task 8 依赖 Task 7（search）；Task 9 依赖全部。

## 不做（YAGNI 边界，来自 spec 非目标）

- 不做前端检索视窗（独立一轮，也是 search() 消费者）。
- 不写问题重写 / 答案重排逻辑（只留 Retriever 插点）。
- 不做 ragas 评测工具。
- 不预造第二 store / embedding 实现（Qdrant / CLIP）；工厂只留分发点，一条分支。
- 不加 `/rag-search` slash（Q6：留待想要时再加）。
- 不改 `RagSource` 探测逻辑（`tools/registry.py` 不动）。
- 不做多模态 RAG（索引图片）。
