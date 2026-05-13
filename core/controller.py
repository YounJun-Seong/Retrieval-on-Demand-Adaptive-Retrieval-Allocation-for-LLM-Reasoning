from dataclasses import dataclass

CONF_HIGH = 0.75
CONF_LOW = 0.45


@dataclass
class Decision:
    route: str        # "SLM" or "LLM"
    budget: int       # 0, 8, 16
    tool_calls: int   # 0, 1, 2


def heuristic_decision(
    dataset: str,
    triage_conf: float,
    need_tool: int = 0,
    hop: str = "single",
) -> Decision:
    # Retrieval-intensive QA datasets always require search regardless of SLM signal
    if dataset in ("HotpotQA", "2WikiMultiHopQA"):
        need_tool = 1

    if triage_conf >= CONF_HIGH and int(need_tool) == 0:
        return Decision(route="SLM", budget=0, tool_calls=0)

    if triage_conf >= CONF_LOW:
        budget = 8
        tool_calls = 1 if int(need_tool) else 0
    else:
        budget = 16
        tool_calls = 2 if int(need_tool) else 0

    if dataset in ("HotpotQA", "2WikiMultiHopQA") and hop == "multi":
        tool_calls = max(tool_calls, 2)

    return Decision(route="LLM", budget=budget, tool_calls=tool_calls)

