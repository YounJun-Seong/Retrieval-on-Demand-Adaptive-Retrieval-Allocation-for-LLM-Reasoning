"""
Extract passages from 2WikiMultiHopQA dataset for BM25 index building.

Usage:
    python tools/search/extract_2wiki_passages.py \
        --data data/2wiki/dev.json \
        --output data/2wiki/passages.jsonl

Then build the BM25 index:
    python tools/search/index_build.py \
        --passages data/2wiki/passages.jsonl \
        --output data/2wiki/bm25_index.pkl
"""
import argparse
import json

from tqdm import tqdm


def extract(data_path: str, out_path: str) -> None:
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    seen: set[str] = set()
    count = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for row in tqdm(data, desc="Extracting passages"):
            for entry in row.get("context", []):
                title = str(entry[0]).strip()
                sents = entry[1] if len(entry) > 1 else []
                text = " ".join(str(s) for s in sents).strip()
                if not text or title in seen:
                    continue
                seen.add(title)
                fout.write(json.dumps({"title": title, "text": text}, ensure_ascii=False) + "\n")
                count += 1

    print(f"Extracted {count} unique passages → {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to 2WikiMultiHopQA JSON file")
    parser.add_argument("--output", required=True, help="Output JSONL path for passages")
    args = parser.parse_args()
    extract(args.data, args.output)


if __name__ == "__main__":
    main()
