"""RAG 核心：结构化切分、本地向量化、混合检索（向量+BM25）、重排序、多知识库。

混合模式设计：
- 向量化在本地完成（bge-small-zh-v1.5，CPU 可跑），文档不出机器；
- 检索两路融合：向量语义检索 + BM25 关键词检索（RRF 融合），
  再用 CrossEncoder 重排模型精排，低相关片段按阈值过滤防幻觉；
- 生成走 OpenAI 兼容 API（云端模型或本地 Ollama 均可），见 app/llm.py。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
INDEX_FILE = DATA_DIR / "index.json"
VECTORS_FILE = DATA_DIR / "vectors.npy"

EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"
DEFAULT_KB = "default"


# ---------------------------------------------------------------- 切分
@dataclass
class Chunk:
    doc_id: str
    doc_name: str
    index: int          # 在文档内的切片序号
    heading: str        # 所属章节标题（结构化切分保留）
    text: str
    kb_id: str = DEFAULT_KB

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id, "doc_name": self.doc_name,
            "index": self.index, "heading": self.heading,
            "text": self.text, "kb_id": self.kb_id,
        }


_HEADING_RE = re.compile(r"^(#{1,4}\s+.+|第[一二三四五六七八九十百\d]+[章节条]\s*.{0,40})$")


def split_document(doc_id: str, doc_name: str, text: str,
                   max_chars: int = 600, overlap: int = 80,
                   kb_id: str = DEFAULT_KB) -> list[Chunk]:
    """结构化切分：先按标题分节，节内按段落聚合，超长段落再滑窗切。

    思路参考 RAGFlow 的版面结构切分：标题不与正文分离，
    每个切片携带所属章节，引用溯源时能定位到「哪份文档、哪一节」。
    表格行（Markdown 管道行）不拆散，整表尽量落在同一切片。
    """
    sections: list[tuple[str, list[str]]] = []
    heading, paras = "", []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _HEADING_RE.match(line) and len(line) < 80:
            if paras:
                sections.append((heading, paras))
            heading, paras = line.lstrip("#").strip(), []
        else:
            paras.append(line)
    if paras:
        sections.append((heading, paras))
    if not sections:
        sections = [("", [text.strip()])] if text.strip() else []

    chunks: list[Chunk] = []
    for heading, paras in sections:
        buf = ""
        for para in paras:
            if len(buf) + len(para) + 1 <= max_chars:
                buf = f"{buf}\n{para}" if buf else para
                continue
            if buf:
                chunks.append(Chunk(doc_id, doc_name, len(chunks), heading, buf, kb_id))
            while len(para) > max_chars:
                chunks.append(Chunk(doc_id, doc_name, len(chunks), heading,
                                    para[:max_chars], kb_id))
                para = para[max_chars - overlap:]
            buf = para
        if buf:
            chunks.append(Chunk(doc_id, doc_name, len(chunks), heading, buf, kb_id))
    return chunks


# ---------------------------------------------------------------- 分词/BM25
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+|[一-鿿]")


def tokenize(text: str) -> list[str]:
    """中文按字+双字词切分，英文/数字按词。无第三方分词依赖，
    专有名词、编号、日期靠双字词和数字串精确命中。"""
    tokens: list[str] = []
    for m in re.finditer(r"[a-zA-Z0-9]+|[一-鿿]+", text):
        seg = m.group()
        if seg[0].isascii():
            tokens.append(seg.lower())
        else:
            tokens.extend(seg)  # 单字
            tokens.extend(seg[i:i + 2] for i in range(len(seg) - 1))  # 双字词
    return tokens


class BM25:
    """Okapi BM25 关键词检索，与向量检索互补：向量管语义，BM25 管字面。"""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(d) for d in docs]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avg_len = (sum(self.doc_len) / len(self.doc_len)) if docs else 0
        self.tf = [Counter(t) for t in self.doc_tokens]
        df: Counter = Counter()
        for t in self.doc_tokens:
            df.update(set(t))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q_tokens = tokenize(query)
        out = np.zeros(len(self.doc_tokens), dtype=np.float64)
        for i, tf in enumerate(self.tf):
            dl = self.doc_len[i] or 1
            s = 0.0
            for w in q_tokens:
                f = tf.get(w, 0)
                if not f:
                    continue
                idf = self.idf.get(w, 0.0)
                s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / (self.avg_len or 1)))
            out[i] = s
        return out


# ---------------------------------------------------------------- 向量化
class Embedder:
    """本地向量化。优先 PyTorch + sentence-transformers；不可用时降级
    fastembed ONNX，再降级字符 n-gram 哈希向量。状态接口如实报告模式。"""

    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()
        self.mode = "未加载"
        self.dim = 512

    def _load(self):
        if self._model is not None or self.mode == "hash-fallback":
            return
        with self._lock:
            if self._model is not None or self.mode == "hash-fallback":
                return
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(EMBED_MODEL)
                self.mode = f"pytorch:{EMBED_MODEL}"
                return
            except Exception:
                pass
            try:
                from fastembed import TextEmbedding
                self._model = TextEmbedding(EMBED_MODEL)
                self.mode = f"onnx:{EMBED_MODEL}"
            except Exception:
                self.mode = "hash-fallback"

    def encode(self, texts: list[str]) -> np.ndarray:
        self._load()
        if self.mode.startswith("pytorch:"):
            vecs = self._model.encode(texts, normalize_embeddings=True)
            return np.asarray(vecs, dtype=np.float32)
        if self.mode.startswith("onnx:"):
            vecs = np.asarray(list(self._model.embed(texts)), dtype=np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            return vecs / np.maximum(norms, 1e-9)
        return np.stack([self._hash_vec(t) for t in texts])

    def _hash_vec(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        clean = re.sub(r"\s+", "", text)
        for n in (2, 3):
            for i in range(len(clean) - n + 1):
                gram = clean[i:i + n]
                h = int(hashlib.md5(gram.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec


# ---------------------------------------------------------------- 重排序
class Reranker:
    """CrossEncoder 重排：粗召回 Top-20 后逐个精读打分再取 Top-K。
    模型不可用时降级为融合分数排序，状态如实报告。"""

    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()
        self.mode = "未加载"

    def _load(self):
        if self._model is not None or self.mode == "fusion-fallback":
            return
        with self._lock:
            if self._model is not None or self.mode == "fusion-fallback":
                return
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(RERANK_MODEL)
                self.mode = f"cross-encoder:{RERANK_MODEL}"
            except Exception:
                self.mode = "fusion-fallback"

    def rerank(self, query: str, texts: list[str]) -> list[float] | None:
        self._load()
        if self._model is None:
            return None
        raw = self._model.predict([(query, t) for t in texts])
        # CrossEncoder 输出为 logit，sigmoid 压到 0~1 便于阈值过滤
        return [float(1 / (1 + math.exp(-float(x)))) for x in raw]


# ---------------------------------------------------------------- 向量库
@dataclass
class VectorStore:
    embedder: Embedder = field(default_factory=Embedder)
    reranker: Reranker = field(default_factory=Reranker)
    chunks: list[Chunk] = field(default_factory=list)
    vectors: np.ndarray | None = None
    documents: dict[str, dict] = field(default_factory=dict)
    knowledge_bases: dict[str, dict] = field(
        default_factory=lambda: {DEFAULT_KB: {"kb_id": DEFAULT_KB, "name": "默认知识库"}})

    # ---- 知识库管理
    def create_kb(self, name: str) -> dict:
        kb_id = uuid.uuid4().hex[:8]
        self.knowledge_bases[kb_id] = {"kb_id": kb_id, "name": name}
        self.save()
        return self.knowledge_bases[kb_id]

    def delete_kb(self, kb_id: str) -> bool:
        if kb_id == DEFAULT_KB or kb_id not in self.knowledge_bases:
            return False
        for doc_id in [d for d, m in self.documents.items() if m.get("kb_id") == kb_id]:
            self.remove_document(doc_id)
        del self.knowledge_bases[kb_id]
        self.save()
        return True

    def list_kbs(self) -> list[dict]:
        out = []
        for kb in self.knowledge_bases.values():
            docs = [d for d in self.documents.values() if d.get("kb_id", DEFAULT_KB) == kb["kb_id"]]
            out.append({**kb, "documents": len(docs),
                        "chunks": sum(d["chunks"] for d in docs)})
        return out

    # ---- 文档管理
    def add_document(self, doc_id: str, doc_name: str, text: str,
                     kb_id: str = DEFAULT_KB) -> int:
        if kb_id not in self.knowledge_bases:
            kb_id = DEFAULT_KB
        self.remove_document(doc_id)
        new_chunks = split_document(doc_id, doc_name, text, kb_id=kb_id)
        if not new_chunks:
            return 0
        vecs = self.embedder.encode([c.text for c in new_chunks])
        self.chunks.extend(new_chunks)
        self.vectors = vecs if self.vectors is None else np.vstack([self.vectors, vecs])
        self.documents[doc_id] = {
            "doc_id": doc_id, "name": doc_name, "kb_id": kb_id,
            "chunks": len(new_chunks), "chars": len(text),
        }
        self.save()
        return len(new_chunks)

    def remove_document(self, doc_id: str) -> bool:
        if doc_id not in self.documents:
            return False
        keep = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep] if self.vectors is not None and keep else None
        del self.documents[doc_id]
        self.save()
        return True

    def doc_chunks(self, doc_id: str) -> list[dict]:
        """切片预览：看文档被切成什么样，调切片策略的依据。"""
        return [{**c.to_dict(), "chars": len(c.text)}
                for c in self.chunks if c.doc_id == doc_id]

    # ---- 混合检索 + 重排 + 阈值过滤
    def search(self, query: str, top_k: int = 5, kb_id: str | None = None,
               threshold: float = 0.35, mode: str = 'full') -> list[dict]:
        # mode: vector=纯向量 / hybrid=向量+BM25 / full=混合+重排（评测消融用）
        idx = [i for i, c in enumerate(self.chunks)
               if kb_id in (None, "", "all") or c.kb_id == kb_id]
        if not idx or self.vectors is None:
            return []
        q = self.embedder.encode([query])[0]
        vec_scores = self.vectors[idx] @ q
        bm25 = BM25([self.chunks[i].text for i in idx])
        bm25_scores = bm25.scores(query)

        # RRF（倒数排名融合）：两路排名融合，不依赖分数尺度
        def ranks(scores: np.ndarray) -> np.ndarray:
            order = np.argsort(-scores)
            r = np.empty(len(scores))
            r[order] = np.arange(len(scores))
            return r

        fusion = (1.0 / (60 + ranks(vec_scores)) if mode == 'vector'
                  else 1.0 / (60 + ranks(vec_scores)) + 1.0 / (60 + ranks(bm25_scores)))
        recall_n = min(max(top_k * 4, 20), len(idx))
        cand = np.argsort(-fusion)[:recall_n]

        rerank_scores = None if mode != 'full' else self.reranker.rerank(
            query, [self.chunks[idx[j]].text for j in cand])
        results = []
        for pos, j in enumerate(cand):
            final = rerank_scores[pos] if rerank_scores is not None else float(fusion[j]) * 30  # RRF 归一化到 0~1
            results.append({
                **self.chunks[idx[j]].to_dict(),
                "score": round(float(final), 4),
                "vector_score": round(float(vec_scores[j]), 4),
                "bm25_score": round(float(bm25_scores[j]), 4),
            })
        results.sort(key=lambda h: -h["score"])
        # 阈值过滤：向量相似度太低且关键词也没命中，视为无关，防硬编
        kept = [h for h in results
                if h["vector_score"] >= threshold or h["bm25_score"] >= 3.0]
        return kept[:top_k]

    # ---- 持久化
    def save(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        INDEX_FILE.write_text(json.dumps({
            "documents": self.documents,
            "chunks": [c.to_dict() for c in self.chunks],
            "knowledge_bases": self.knowledge_bases,
        }, ensure_ascii=False), encoding="utf-8")
        if self.vectors is not None:
            np.save(VECTORS_FILE, self.vectors)
        elif VECTORS_FILE.exists():
            VECTORS_FILE.unlink()

    def load(self) -> None:
        if not INDEX_FILE.exists():
            return
        data = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
        self.documents = data.get("documents", {})
        self.chunks = [Chunk(**{**c, "kb_id": c.get("kb_id", DEFAULT_KB)})
                       for c in data.get("chunks", [])]
        self.knowledge_bases = data.get(
            "knowledge_bases",
            {DEFAULT_KB: {"kb_id": DEFAULT_KB, "name": "默认知识库"}})
        if VECTORS_FILE.exists() and self.chunks:
            self.vectors = np.load(VECTORS_FILE)
