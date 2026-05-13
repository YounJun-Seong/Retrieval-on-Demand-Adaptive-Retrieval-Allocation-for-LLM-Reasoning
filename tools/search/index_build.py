import argparse
import json
import os
import pickle

from rank_bm25 import BM25Okapi
from tqdm import tqdm


def tokenize(text: str) -> list[str]:
    return (text or "").lower().split()


def build(passages_jsonl: str, out_index_path: str) -> None:
    passages: list[dict[str, str]] = []
    tokenized: list[list[str]] = []

    with open(passages_jsonl, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Loading passages"):
            p = json.loads(line)
            title = str(p.get("title", "")).strip()
            text = str(p.get("text", "")).strip()
            if not text:
                continue
            passages.append({"title": title, "text": text})
            tokenized.append(tokenize(f"{title} {text}"))

    bm25 = BM25Okapi(tokenized)
    os.makedirs(os.path.dirname(out_index_path), exist_ok=True)
    with open(out_index_path, "wb") as f:
        pickle.dump({"passages": passages, "bm25": bm25}, f)

    print(f"Saved BM25 index: {out_index_path}")
    print(f"Passage count: {len(passages)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--passages", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    build(args.passages, args.output)


if __name__ == "__main__":
    main()

