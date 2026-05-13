import re
from collections import Counter

from core.utils import normalize_answer, parse_json


def hotpot_em(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def hotpot_f1(pred: str, gold: str) -> float:
    pred_tokens = normalize_answer(pred).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def extract_answer_from_json(text: str) -> str:
    obj = parse_json(text)
    if isinstance(obj, dict) and "answer" in obj:
        return str(obj["answer"]).strip()
    m = re.search(r"answer\s*[:=]\s*(.+)", text or "", flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return (text or "").strip()

