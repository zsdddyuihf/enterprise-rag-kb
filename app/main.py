"""企业知识库智能问答（RAG）—— FastAPI 服务入口。

启动：uvicorn app.main:app --host 127.0.0.1 --port 8000
浏览器打开 http://127.0.0.1:8000
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import llm
from .parsers import parse_document
from .rag import DEFAULT_KB, VectorStore

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "sample_docs"
HISTORY_FILE = ROOT / "data" / "history.json"

app = FastAPI(title="企业知识库智能问答", version="2.0.0")
store = VectorStore()
store.load()


def doc_id_for(name: str, content: bytes) -> str:
    return hashlib.md5(name.encode() + content[:4096]).hexdigest()[:12]


def load_samples() -> int:
    count = 0
    for path in sorted(SAMPLE_DIR.glob("*.md")):
        content = path.read_bytes()
        did = doc_id_for(path.name, content)
        if did in store.documents:
            continue
        store.add_document(did, path.name, content.decode("utf-8"))
        count += 1
    return count


@app.on_event("startup")
def _startup() -> None:
    if not store.documents:
        load_samples()


# ------------------------------------------------------------------ 历史
def load_history() -> list[dict]:
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
    return []


def append_history(question: str, answer: str, kb_id: str) -> None:
    history = load_history()
    history.append({"question": question, "answer": answer,
                    "kb_id": kb_id, "ts": int(time.time())})
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.write_text(json.dumps(history[-100:], ensure_ascii=False),
                            encoding="utf-8")


@app.get("/api/history")
def get_history():
    return {"history": load_history()}


@app.delete("/api/history")
def clear_history():
    if HISTORY_FILE.exists():
        HISTORY_FILE.unlink()
    return {"ok": True}


# ------------------------------------------------------------------ 状态/知识库
@app.get("/api/status")
def status():
    settings = llm.load_settings()
    return {
        "documents": len(store.documents),
        "chunks": len(store.chunks),
        "embed_mode": store.embedder.mode,
        "rerank_mode": store.reranker.mode,
        "llm_configured": bool(settings.get("api_key"))
        or "localhost" in settings.get("base_url", ""),
        "llm_model": settings.get("model"),
    }


@app.get("/api/kbs")
def list_kbs():
    return {"kbs": store.list_kbs()}


class KBIn(BaseModel):
    name: str


@app.post("/api/kbs")
def create_kb(body: KBIn):
    if not body.name.strip():
        raise HTTPException(400, "知识库名称不能为空")
    return store.create_kb(body.name.strip())


@app.delete("/api/kbs/{kb_id}")
def delete_kb(kb_id: str):
    if not store.delete_kb(kb_id):
        raise HTTPException(400, "默认知识库不可删除，或知识库不存在")
    return {"ok": True}


# ------------------------------------------------------------------ 文档
@app.get("/api/documents")
def list_documents(kb_id: str | None = None):
    docs = list(store.documents.values())
    if kb_id and kb_id != "all":
        docs = [d for d in docs if d.get("kb_id", DEFAULT_KB) == kb_id]
    return {"documents": docs}


@app.post("/api/documents")
async def upload_document(file: UploadFile = File(...),
                          kb_id: str = Form(DEFAULT_KB)):
    content = await file.read()
    try:
        text = parse_document(file.filename, content)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    if not text.strip():
        raise HTTPException(400, "文档未解析出文本内容")
    did = doc_id_for(file.filename, content)
    chunks = store.add_document(did, file.filename, text, kb_id=kb_id)
    return {"doc_id": did, "name": file.filename, "chunks": chunks, "kb_id": kb_id}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    if not store.remove_document(doc_id):
        raise HTTPException(404, "文档不存在")
    return {"ok": True}


@app.get("/api/documents/{doc_id}/chunks")
def preview_chunks(doc_id: str):
    """切片预览：文档被切成什么样一目了然。"""
    if doc_id not in store.documents:
        raise HTTPException(404, "文档不存在")
    return {"name": store.documents[doc_id]["name"],
            "chunks": store.doc_chunks(doc_id)}


@app.post("/api/samples")
def reload_samples():
    return {"loaded": load_samples()}


# ------------------------------------------------------------------ 检索/问答
class Query(BaseModel):
    question: str
    top_k: int | None = None
    kb_id: str | None = None


def _search(query: Query):
    settings = llm.load_settings()
    hits = store.search(query.question,
                        query.top_k or settings.get("top_k", 5),
                        kb_id=query.kb_id,
                        threshold=settings.get("threshold", 0.35))
    return settings, hits


@app.post("/api/search")
def search(query: Query):
    """命中测试：只检索不生成，先看检索质量（RAG 的命门在检索）。"""
    _, hits = _search(query)
    return {"question": query.question, "hits": hits}


@app.post("/api/chat")
async def chat(query: Query):
    settings, hits = _search(query)
    if not hits:
        answer = "知识库中未找到相关信息（无片段通过相关性阈值），请换个问法或补充文档。"
        append_history(query.question, answer, query.kb_id or DEFAULT_KB)
        return {"answer": answer, "hits": [], "generated": False}
    try:
        answer = await llm.generate(query.question, hits, settings,
                                    history=load_history())
        append_history(query.question, answer, query.kb_id or DEFAULT_KB)
        return {"answer": answer, "hits": hits, "generated": True}
    except RuntimeError:
        return {
            "answer": "尚未配置大模型 API Key（右上角「设置」中填写），"
                      "以下为检索到的原文片段，可先验证检索质量。",
            "hits": hits, "generated": False,
        }
    except Exception as exc:
        return {"answer": f"大模型接口调用失败：{exc}。以下为检索到的原文片段。",
                "hits": hits, "generated": False}


@app.post("/api/chat/stream")
async def chat_stream(query: Query):
    """流式问答：先发命中片段，再逐字发回答（SSE）。"""
    settings, hits = _search(query)

    async def events():
        yield f"data: {json.dumps({'type': 'hits', 'hits': hits}, ensure_ascii=False)}\n\n"
        if not hits:
            answer = "知识库中未找到相关信息（无片段通过相关性阈值），请换个问法或补充文档。"
            yield f"data: {json.dumps({'type': 'delta', 'text': answer}, ensure_ascii=False)}\n\n"
            append_history(query.question, answer, query.kb_id or DEFAULT_KB)
            yield "data: [DONE]\n\n"
            return
        full = ""
        try:
            async for piece in llm.generate_stream(
                    query.question, hits, settings, history=load_history()):
                full += piece
                yield f"data: {json.dumps({'type': 'delta', 'text': piece}, ensure_ascii=False)}\n\n"
        except RuntimeError:
            full = ("尚未配置大模型 API Key（右上角「设置」中填写），"
                    "右侧为检索到的原文片段，可先验证检索质量。")
            yield f"data: {json.dumps({'type': 'delta', 'text': full, 'generated': False}, ensure_ascii=False)}\n\n"
        except Exception as exc:
            full = f"大模型接口调用失败：{exc}。右侧为检索到的原文片段。"
            yield f"data: {json.dumps({'type': 'delta', 'text': full, 'generated': False}, ensure_ascii=False)}\n\n"
        if full:
            append_history(query.question, full, query.kb_id or DEFAULT_KB)
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


# ------------------------------------------------------------------ 设置
class SettingsIn(BaseModel):
    base_url: str
    api_key: str = ""
    model: str
    top_k: int = 5
    threshold: float = 0.35


@app.get("/api/settings")
def get_settings():
    settings = llm.load_settings()
    settings["api_key"] = "********" if settings.get("api_key") else ""
    return settings


@app.put("/api/settings")
def put_settings(body: SettingsIn):
    settings = llm.load_settings()
    settings.update(body.model_dump())
    if body.api_key == "********":
        settings["api_key"] = llm.load_settings().get("api_key", "")
    llm.save_settings(settings)
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
