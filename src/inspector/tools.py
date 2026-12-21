"""The tools the agent can call for one part, and the descriptions the language model sees.

Every tool returns a small dict of plain values. Mistakes (an unknown id, a missing argument) come
back as {"error": ...} so the model can read what went wrong and try again.
"""

from __future__ import annotations

from PIL import Image

from inspector.pipeline import Inspector, LocatedPart
from inspector.references import ReferenceIndex
from inspector.schemas import CATEGORY_SPECS, Defect, decide


def _tool(name: str, description: str, **parameters: dict) -> dict:
    """One tool in the format Ollama (and OpenAI-style APIs) expect."""
    schema = {"type": "object", "properties": parameters, "required": list(parameters)}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}


_ID = {"type": "integer", "description": "Number of the suspicious area, starting at 0"}

TOOL_SPECS = [
    _tool("compare_with_reference", "Find the most similar good part, and say how similar this part is to it. "
          "describe_defect then uses that photo for comparison, so call this first."),
    _tool("measure_defect", "Get the size and position of one suspicious area.", defect_id=_ID),
    _tool("describe_defect", "Ask the vision model what one suspicious area is. Returns the defect type.", defect_id=_ID),
    _tool("get_category_spec", "Get the factory rules for this kind of part: severity and action per defect type."),
    _tool(
        "submit_decision",
        "Finish the inspection. Call this last, after every area has been described.",
        decision={"type": "string", "enum": ["reject", "review"], "description": "Verdict for the whole part"},
        reason={"type": "string", "description": "One short sentence"},
    ),
]


class Toolbox:
    """Runs tool calls for one located part and remembers what they found."""

    def __init__(self, inspector: Inspector, part: LocatedPart, references: ReferenceIndex) -> None:
        self.inspector, self.part, self.references = inspector, part, references
        self.reference_image = inspector.reference
        self.defects: dict[int, Defect] = {}
        self.proposals: list[str] = []  # every decision the agent submitted once all areas were described
        self.spec_read = False
        self.finished = False

    def next_step(self) -> str:
        """A reminder for a model that stopped calling tools: what is still missing."""
        todo = [a.id for a in self.part.areas if a.id not in self.defects]
        if todo:
            return f"Not finished: call describe_defect with defect_id={todo[0]}."
        if not self.spec_read:
            return "All areas are described. Now call get_category_spec."
        return "You have everything you need. Now call submit_decision. " + self._hint("submit_decision")

    def call(self, name: str, arguments: dict) -> dict:
        tools = {spec["function"]["name"]: spec["function"]["parameters"] for spec in TOOL_SPECS}
        if name not in tools:
            return {"error": f"There is no tool {name!r}. Tools: {', '.join(tools)}"}
        # Small models often add arguments the tool does not have. Those are harmless, so drop them.
        known = {k: v for k, v in arguments.items() if k in tools[name]["properties"]}
        missing = [k for k in tools[name]["required"] if k not in known]
        if missing:
            return {"error": f"{name} needs {', '.join(missing)}. {self._hint(name)}"}
        try:
            return getattr(self, name)(**known)
        except (TypeError, ValueError) as e:
            return {"error": f"Bad arguments for {name}: {e}. {self._hint(name)}"}

    @staticmethod
    def _hint(name: str) -> str:
        if name == "submit_decision":
            return "Example: submit_decision(decision='reject', reason='bent tab must be scrapped'). decision is 'reject' or 'review'."
        return f"Example: {name}(defect_id=0)."

    def _area(self, defect_id: int):
        i = int(defect_id)  # small models often send "0" instead of 0
        if not 0 <= i < len(self.part.areas):
            raise ValueError(f"defect_id must be 0 to {len(self.part.areas) - 1}")
        return self.part.areas[i]

    def compare_with_reference(self) -> dict:
        match = self.references.closest(self.part.image)
        self.reference_image = Image.open(match.path).convert("RGB")
        return {
            "closest_good_part": match.path.name,
            "similarity": round(match.similarity, 3),
            "usual_similarity_between_good_parts": round(match.typical, 3),
        }

    def measure_defect(self, defect_id: int) -> dict:
        area = self._area(defect_id)
        x0, y0, x1, y1 = area.box
        return {
            "defect_id": area.id,
            "area_percent_of_photo": round(100 * area.area_fraction, 2),
            "width_px": x1 - x0,
            "height_px": y1 - y0,
            "position": area.region.value,
        }

    def describe_defect(self, defect_id: int) -> dict:
        area = self._area(defect_id)
        if area.id not in self.defects:  # the vision model is slow; never ask the same thing twice
            answer, attempts = self.inspector.describer.describe(
                self.part.image, self.part_category, area.box, area.area_fraction, self.reference_image
            )
            self.inspector.vlm_attempts.append(attempts)
            self.defects[area.id] = self.inspector.grade_area(area, answer)
        d = self.defects[area.id]
        return {
            "defect_id": d.id,
            "defect_type": d.defect_type,
            "description": d.description,
            "confidence": d.confidence,
            "area_percent_of_photo": round(100 * area.area_fraction, 2),
            "clear_area": not area.weak,
        }

    @property
    def part_category(self) -> str:
        return self.inspector.category

    def get_category_spec(self) -> dict:
        self.spec_read = True
        spec = CATEGORY_SPECS[self.part_category]
        rules = {}
        for name, rule in spec.rules.items():
            text = f"{rule.severity.value}, {rule.action[rule.severity].value}"
            if rule.escalate_at is not None:
                text += f"; if area is {100 * rule.escalate_at:g}% of the photo or more: major, scrap"
            rules[name] = text
        return {
            "part": spec.part,
            "rules": rules,
            "how_to_decide": [
                f"An area with confidence under {spec.min_confidence}, type unknown or clear_area false counts as review.",
                "If any other area needs scrap or rework, the decision is reject.",
                "Otherwise the decision is review. A flagged part is never accepted automatically.",
            ],
        }

    def submit_decision(self, decision: str, reason: str) -> dict:
        missing = [a.id for a in self.part.areas if a.id not in self.defects]
        if missing:
            return {"error": f"Describe these areas first with describe_defect: {missing}"}
        decision = str(decision).strip().lower()
        if decision not in ("reject", "review"):
            raise ValueError(f"{decision!r} is not a possible decision")
        self.proposals.append(decision)
        expected = decide(list(self.defects.values()), self.part.flagged).value
        if decision != expected and len(self.proposals) == 1:
            return {"error": f"The factory rules do not support {decision!r}. Read get_category_spec again and resubmit."}
        self.finished = True
        return {"status": "done"}
