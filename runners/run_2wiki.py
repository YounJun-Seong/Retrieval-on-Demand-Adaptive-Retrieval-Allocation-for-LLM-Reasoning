import argparse
import json
import random
import time
from statistics import mean

from tqdm import tqdm

from core.controller import Decision, heuristic_decision
from core.logging import JsonlLogger
from core.metrics import extract_answer_from_json, hotpot_em, hotpot_f1
from core.models import build_default_clients
from core.utils import (
    answer_in_passages,
    entity_coverage,
    evidence_insufficient,
    evidence_insufficient_no_coverage,
    evidence_insufficient_no_support,
    parse_json,
)
from tools.search.retriever import BM25Retriever

TRIAGE_SYSTEM = "You are a routing controller. Output JSON only."

TRIAGE_USER = """Decide routing and whether external search is needed.
Return JSON with:
- confidence: [0,1] confidence you can answer correctly WITHOUT search
- need_search: 0 or 1
- hop: one of ["single","multi"]
- notes: <=12 words

Question:
{question}

Output JSON only."""

QGEN_SYSTEM = "Generate a concise search query to answer the question. Output ONLY the query text."
QGEN_USER = "Question:\n{question}"

ANSWER_SYSTEM = """Use the provided passages to answer.
Think in at most {budget} short steps.
Return JSON with:
- answer: short answer string
- supporting_facts: list of up to 2 items, each "title: evidence snippet"
"""

ANSWER_USER = """Question:
{question}

Passages:
{passages}
"""

SLM_DIRECT_SYSTEM = "Answer the question in a short phrase. Output only the answer text."

ADAPTIVE_RAG_SYSTEM = "You are a query complexity classifier. Output JSON only."

ADAPTIVE_RAG_USER = """Classify the complexity of this question.
Choose one:
- "none": answerable without any retrieval
- "single": requires single-hop retrieval
- "multi": requires multi-hop retrieval

Question: {question}

Output JSON only: {{"complexity": "none" or "single" or "multi"}}"""

IRCOT_STEP_SYSTEM = (
    "You are a multi-hop reasoner. Given a question and retrieved passages, "
    "generate ONE concise reasoning sentence.\n"
    "If you now have enough information to answer, output JSON: "
    '{"done": true, "reasoning": "...", "answer": "..."}\n'
    "Otherwise output JSON: "
    '{"done": false, "reasoning": "...", "next_query": "concise search query for the missing information"}'
)

IRCOT_STEP_USER = """Question:
{question}

Passages:
{passages}

Previous reasoning:
{cot_so_far}"""


def budget_to_max_tokens(budget: int) -> int:
    if budget <= 0:
        return 64
    if budget == 8:
        return 256
    return 512


def load_2wiki_dev(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for i, row in enumerate(data):
        qid = row.get("_id") or row.get("id") or f"row-{i}"
        question = row.get("question", "")
        gold = row.get("answer", "")
        qtype = row.get("type", "")
        out.append({"id": qid, "question": question, "gold_answer": gold, "type": qtype})
    return out


def format_passages(passages: list[dict[str, str]]) -> str:
    chunks = []
    for i, p in enumerate(passages, 1):
        chunks.append(f"[{i}] {p.get('title', '')}\n{p.get('snippet', '')}")
    return "\n\n".join(chunks)


def run_one(
    ex: dict,
    mode: str,
    slm,
    llm,
    retriever: BM25Retriever,
) -> dict:
    t0 = time.time()
    question = ex["question"]
    gold = ex["gold_answer"]

    triage_conf = None
    triage_need_search = None
    triage_hop = None

    total_tokens = 0
    route = "LLM"
    budget = 16
    tool_calls_allowed = 0

    if mode == "always":
        decision = Decision(route="LLM", budget=16, tool_calls=2)
    elif mode == "nosearch":
        decision = Decision(route="LLM", budget=16, tool_calls=0)
    elif mode == "fixed1":
        decision = Decision(route="LLM", budget=16, tool_calls=1)
    elif mode == "ircot":
        decision = Decision(route="LLM", budget=16, tool_calls=2)
    elif mode == "ablation_no_slm":
        decision = Decision(route="LLM", budget=16, tool_calls=2)
    elif mode == "adaptive_rag":
        arag = slm.generate(
            system=ADAPTIVE_RAG_SYSTEM,
            user=ADAPTIVE_RAG_USER.format(question=question),
            max_tokens=32,
            temperature=0.0,
        )
        total_tokens += arag.total_tokens
        aj = parse_json(arag.text)
        complexity = aj.get("complexity", "single")
        if complexity not in ("none", "single", "multi"):
            complexity = "single"
        triage_hop = complexity
        triage_need_search = 0 if complexity == "none" else 1
        if complexity == "none":
            decision = Decision(route="LLM", budget=16, tool_calls=0)
        elif complexity == "single":
            decision = Decision(route="LLM", budget=16, tool_calls=1)
        else:
            decision = Decision(route="LLM", budget=16, tool_calls=2)
    else:
        triage = slm.generate(
            system=TRIAGE_SYSTEM,
            user=TRIAGE_USER.format(question=question),
            max_tokens=128,
            temperature=0.0,
        )
        total_tokens += triage.total_tokens
        tj = parse_json(triage.text)
        triage_conf = float(tj.get("confidence", 0.0))
        triage_need_search = int(tj.get("need_search", 1))
        triage_hop = str(tj.get("hop", "single"))
        decision = heuristic_decision(
            dataset="2WikiMultiHopQA",
            triage_conf=triage_conf,
            need_tool=triage_need_search,
            hop=triage_hop,
        )

    route = decision.route
    budget = decision.budget
    tool_calls_allowed = decision.tool_calls

    queries: list[str] = []
    passages_accum: list[dict[str, str]] = []
    tool_latency_ms: list[int] = []
    tool_calls_used = 0
    pred_answer = ""

    if mode == "ircot":
        # First hop: retrieve using the question directly (no qgen)
        rt0 = time.time()
        passages = retriever.search(query=question, top_k=7)
        tool_latency_ms.append(int((time.time() - rt0) * 1000))
        passages_accum.extend(passages)
        queries.append(question)
        tool_calls_used = 1

        step = llm.generate(
            system=IRCOT_STEP_SYSTEM,
            user=IRCOT_STEP_USER.format(
                question=question,
                passages=format_passages(passages_accum),
                cot_so_far="(none)",
            ),
            max_tokens=256,
            temperature=0.0,
        )
        total_tokens += step.total_tokens
        sj = parse_json(step.text)

        if sj.get("done"):
            pred_answer = str(sj.get("answer", "")).strip()
        else:
            next_query = str(sj.get("next_query", question)).strip().splitlines()[0]
            queries.append(next_query)

            rt0 = time.time()
            passages2 = retriever.search(query=next_query, top_k=3)
            tool_latency_ms.append(int((time.time() - rt0) * 1000))
            passages_accum.extend(passages2)
            tool_calls_used = 2

            ans = llm.generate(
                system=ANSWER_SYSTEM.format(budget=16),
                user=ANSWER_USER.format(
                    question=question,
                    passages=format_passages(passages_accum),
                ),
                max_tokens=budget_to_max_tokens(16),
                temperature=0.0,
            )
            total_tokens += ans.total_tokens
            pred_answer = extract_answer_from_json(ans.text)

    elif route == "SLM" and tool_calls_allowed == 0:
        out = slm.generate(
            system=SLM_DIRECT_SYSTEM,
            user=question,
            max_tokens=budget_to_max_tokens(0),
            temperature=0.0,
        )
        total_tokens += out.total_tokens
        pred_answer = out.text.strip()
    else:
        while tool_calls_used < tool_calls_allowed:
            qgen = llm.generate(
                system=QGEN_SYSTEM,
                user=QGEN_USER.format(question=question),
                max_tokens=48,
                temperature=0.0,
            )
            total_tokens += qgen.total_tokens
            query = qgen.text.strip().splitlines()[0].strip()
            queries.append(query)

            rt0 = time.time()
            passages = retriever.search(query=query, top_k=5)
            tool_latency_ms.append(int((time.time() - rt0) * 1000))
            passages_accum.extend(passages)
            tool_calls_used += 1

            ans = llm.generate(
                system=ANSWER_SYSTEM.format(budget=budget),
                user=ANSWER_USER.format(question=question, passages=format_passages(passages_accum)),
                max_tokens=budget_to_max_tokens(budget),
                temperature=0.0,
            )
            total_tokens += ans.total_tokens
            pred_answer = extract_answer_from_json(ans.text)

            if mode in ("ours", "ablation_no_slm", "ablation_no_coverage", "ablation_no_support"):
                if mode == "ablation_no_coverage":
                    sufficient = not evidence_insufficient_no_coverage(question, passages_accum, pred_answer)
                elif mode == "ablation_no_support":
                    sufficient = not evidence_insufficient_no_support(question, passages_accum, pred_answer)
                else:
                    sufficient = not evidence_insufficient(question, passages_accum, pred_answer)
                if sufficient:
                    break

        if tool_calls_allowed == 0:
            ans = llm.generate(
                system=ANSWER_SYSTEM.format(budget=budget),
                user=ANSWER_USER.format(question=question, passages=""),
                max_tokens=budget_to_max_tokens(budget),
                temperature=0.0,
            )
            total_tokens += ans.total_tokens
            pred_answer = extract_answer_from_json(ans.text)

    cov = entity_coverage(question, passages_accum)
    in_passages = answer_in_passages(pred_answer, passages_accum)
    em = hotpot_em(pred_answer, gold)
    f1 = hotpot_f1(pred_answer, gold)
    latency_ms = int((time.time() - t0) * 1000)

    return {
        "dataset": "2WikiMultiHopQA",
        "mode": mode,
        "id": ex["id"],
        "type": ex.get("type", ""),
        "triage_conf": triage_conf,
        "triage_need_search": triage_need_search,
        "triage_hop": triage_hop,
        "route": route,
        "budget": budget,
        "tool_calls_allowed": tool_calls_allowed,
        "tool_calls_used": tool_calls_used,
        "queries": queries,
        "entity_coverage": cov,
        "answer_in_passages": in_passages,
        "pred_answer": pred_answer,
        "gold_answer": gold,
        "em": em,
        "f1": f1,
        "latency_ms": latency_ms,
        "tool_latency_ms": tool_latency_ms,
        "total_tokens": total_tokens,
    }


def summarize(records: list[dict], mode: str) -> dict:
    rows = [r for r in records if r["mode"] == mode]
    if not rows:
        return {"mode": mode, "count": 0}
    return {
        "mode": mode,
        "count": len(rows),
        "avg_f1": mean(r["f1"] for r in rows),
        "avg_em": mean(r["em"] for r in rows),
        "avg_tool_calls": mean(r["tool_calls_used"] for r in rows),
        "avg_tokens": mean(r["total_tokens"] for r in rows),
        "avg_latency_ms": mean(r["latency_ms"] for r in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", required=True, help="Path to 2WikiMultiHopQA dev JSON")
    parser.add_argument("--index", required=True, help="Path to BM25 index built from 2Wiki passages")
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--mode",
        choices=["always", "fixed1", "nosearch", "ircot", "ours",
                 "ablation_no_coverage", "ablation_no_support", "ablation_no_slm",
                 "adaptive_rag", "all"],
        default="all",
    )
    parser.add_argument("--llm-model", default="Qwen/Qwen2.5-32B-Instruct")
    parser.add_argument("--slm-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Skip first N examples after sampling (for resume).",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    dev = load_2wiki_dev(args.dev)
    if args.sample_size > 0:
        dev = random.sample(dev, min(args.sample_size, len(dev)))
    if args.start_index > 0:
        dev = dev[args.start_index:]
        print(f"Resuming from index {args.start_index}: {len(dev)} examples remaining.")

    retriever = BM25Retriever(args.index)
    llm, slm = build_default_clients(llm_model=args.llm_model, slm_model=args.slm_model)
    logger = JsonlLogger(args.output)

    modes = ["always", "fixed1", "nosearch", "ircot", "ours"] if args.mode == "all" else [args.mode]
    all_records: list[dict] = []

    for mode in modes:
        for ex in tqdm(dev, desc=f"Running mode={mode}"):
            record = run_one(ex=ex, mode=mode, slm=slm, llm=llm, retriever=retriever)
            logger.log(record)
            all_records.append(record)
        print(json.dumps(summarize(all_records, mode), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
