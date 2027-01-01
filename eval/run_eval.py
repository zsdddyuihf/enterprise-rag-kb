"""检索评测（消融实验）：纯向量 vs 混合检索 vs 混合+重排。

用法（项目根目录、已激活 .venv）：
    python eval/run_eval.py

指标：
- Recall@5：正确片段是否进入前 5
- MRR：正确片段排名倒数的平均（排第1得1分，第2得0.5分）
评测用独立临时索引，不污染正式知识库数据。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.rag import VectorStore  # noqa: E402


def main() -> None:
    store = VectorStore()
    # 临时索引：禁用持久化，避免污染 data/
    store.save = lambda: None  # type: ignore[method-assign]
    docs = sorted((ROOT / "sample_docs").glob("*.md")) + \
        sorted((ROOT / "eval" / "eval_docs").glob("*.md"))
    for i, path in enumerate(docs):
        store.add_document(f"eval{i}", path.name, path.read_text(encoding="utf-8"))
    print(f"评测文档 {len(docs)} 份，切片 {len(store.chunks)} 个，向量化模式加载中…")

    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    modes = [("A 纯向量", "vector"), ("B 混合检索", "hybrid"), ("C 混合+重排", "full")]
    print(f"评测问题 {len(questions)} 个\n")
    print(f"{'配置':<14}{'Recall@1':<12}{'Recall@5':<12}{'MRR':<10}{'平均耗时':<10}")
    print("-" * 58)
    for label, mode in modes:
        hits_at_1, hits_at_5, rr_sum, t0 = 0, 0, 0.0, time.time()
        for item in questions:
            results = store.search(item["q"], top_k=5, threshold=0.0, mode=mode)
            for rank, h in enumerate(results, 1):
                if h["doc_name"] == item["doc"] and h["heading"] == item["heading"]:
                    hits_at_5 += 1
                    hits_at_1 += 1 if rank == 1 else 0
                    rr_sum += 1.0 / rank
                    break
        elapsed = (time.time() - t0) / len(questions) * 1000
        print(f"{label:<14}{hits_at_1 / len(questions):<12.1%}{hits_at_5 / len(questions):<12.1%}"
              f"{rr_sum / len(questions):<10.3f}{elapsed:<10.0f}ms")
    print(f"\n向量化模式：{store.embedder.mode}")
    print(f"重排模式：{store.reranker.mode}")


if __name__ == "__main__":
    main()
