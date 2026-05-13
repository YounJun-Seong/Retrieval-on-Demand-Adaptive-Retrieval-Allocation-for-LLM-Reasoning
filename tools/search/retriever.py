import pickle

import numpy as np


class BM25Retriever:
    def __init__(self, index_path: str):
        with open(index_path, "rb") as f:
            obj = pickle.load(f)
        self.passages = obj["passages"]
        self.bm25 = obj["bm25"]

    def search(self, query: str, top_k: int = 5) -> list[dict[str, str]]:
        scores = self.bm25.get_scores((query or "").lower().split())
        idx = np.argsort(scores)[::-1][:top_k]
        out: list[dict[str, str]] = []
        for i in idx:
            p = self.passages[int(i)]
            out.append(
                {
                    "title": p.get("title", ""),
                    "snippet": p.get("text", "")[:400],
                }
            )
        return out

