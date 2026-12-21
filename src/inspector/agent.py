"""An inspection agent: a language model that chooses which tool to call next.

The loop, in plain Python:
    1. Send the conversation and the list of tools to the language model.
    2. It answers with a tool call, for example describe_defect(defect_id=0).
    3. Run that tool and add its result to the conversation.
    4. Repeat until it calls submit_decision, or MAX_STEPS is reached.

The agent decides how to investigate; it cannot break the factory rules. Its decision is checked
against them: a wrong one is sent back once, and after that the rules win. If the agent never
finishes, the areas it did not look at are described anyway, so there is always a complete report.

The language model (text only) cannot see photos. It asks the vision model through a tool.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from inspector.pipeline import Inspector, LocatedPart
from inspector.references import DinoEmbedder, ReferenceIndex
from inspector.schemas import InspectionReport
from inspector.tools import TOOL_SPECS, Toolbox
from inspector.vlm import DEFAULT_URL, ollama_chat

DEFAULT_MODEL = "qwen3:4b"  # slower than llama3.2, but it needs far fewer corrections (eval/results/agent_*.md)
MAX_STEPS = 12

SYSTEM = (
    "You are a quality inspection agent. You cannot see the photo, so you must use the tools. "
    "Call one tool at a time and wait for its result. A good order is: compare_with_reference, then "
    "measure_defect and describe_defect for every suspicious area, then get_category_spec, then submit_decision. "
    "Base the decision only on tool results and the factory rules."
)


@dataclass
class AgentRun:
    report: InspectionReport
    steps: list[dict]  # {'tool', 'arguments', 'result'} in order
    proposals: list[str]  # decisions the agent submitted
    finished: bool  # it ended with submit_decision by itself

    @property
    def first_decision_correct(self) -> bool | None:
        """Did the agent's first decision follow the rules? None if it was not needed or never decided."""
        return self.proposals[0] == self.report.decision.value if self.proposals else None


class InspectionAgent:
    def __init__(
        self, inspector: Inspector, references: ReferenceIndex | None = None,
        model: str = DEFAULT_MODEL, url: str = DEFAULT_URL, timeout: float = 300,
    ) -> None:
        self.inspector, self.model, self.url, self.timeout = inspector, model, url, timeout
        self.references = references or ReferenceIndex.for_category(inspector.category, DinoEmbedder())

    def _chat(self, messages: list[dict]) -> dict:
        body = {
            "model": self.model,
            "messages": messages,
            "tools": TOOL_SPECS,
            "stream": False,
            "options": {"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 300},
        }
        if self.model.startswith("qwen3"):  # it reasons in hidden notes before acting, which needs room
            body["think"] = True
            body["options"]["num_predict"] = 2000
        return ollama_chat(self.url, body, self.timeout)

    def run(self, image_path: str | Path, out_dir: str | Path) -> AgentRun:
        """Writes <name>.json (report), <name>_trace.json (what the agent did) and the mask PNGs."""
        return self.run_part(self.inspector.locate(image_path, out_dir))

    def run_part(self, part: LocatedPart) -> AgentRun:
        """The agent loop, for a part that has already been through PatchCore and SAM 2."""
        if not part.flagged:  # nothing unusual: nothing to investigate
            return AgentRun(self.inspector.write_report(part, []), [], [], True)

        box, steps = Toolbox(self.inspector, part, self.references), []
        ids = ", ".join(str(a.id) for a in part.areas)
        task = (
            f"Part type: {self.inspector.category}. The anomaly detector flagged this part "
            f"(score {part.score:.1f}, limit {part.threshold:.1f}) and marked {len(part.areas)} suspicious "
            f"area(s), with defect_id: {ids}. Investigate and submit your decision."
        )
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
        while not box.finished and len(steps) < MAX_STEPS:
            reply = self._chat(messages)
            messages.append({k: v for k, v in reply.items() if k != "thinking"})  # keep the chat short
            calls = reply.get("tool_calls") or []
            if not calls:  # it talked instead of acting; this also counts as a step, so the loop ends
                steps.append({"tool": None, "arguments": {}, "result": {"text": reply.get("content", "")[:300]}})
                messages.append({"role": "user", "content": box.next_step()})
            for call in calls:
                name, arguments = call["function"]["name"], call["function"].get("arguments") or {}
                result = box.call(name, arguments)
                steps.append({"tool": name, "arguments": arguments, "result": result})
                messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result)})
                if box.finished:
                    break

        finished = box.finished
        for area in part.areas:
            box.describe_defect(area.id)  # does nothing for areas the agent already described
        defects = [box.defects[a.id] for a in part.areas]
        report = self.inspector.write_report(part, defects, {"agent": self.model})
        run = AgentRun(report, steps, box.proposals, finished)
        trace = {"steps": steps, "proposals": box.proposals, "finished": finished}
        (part.out_dir / f"{part.image_path.stem}_trace.json").write_text(json.dumps(trace, indent=2))
        return run
