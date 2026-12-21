"""The web page, built with Gradio."""

from __future__ import annotations

import gradio as gr

from app.service import BadPhoto, InspectionService, Result, read_photo
from inspector.data import DEFAULT_ROOT
from inspector.schemas import DEFECT_TYPES
from inspector.vlm import OllamaError

LABELS = {"bottle": "Bottle", "metal_nut": "Metal nut", "screw": "Screw"}
VERDICTS = {
    "accept": "## ✅ Accept\nNothing unusual found.",
    "review": "## 🔍 Needs a person to check",
    "reject": "## ❌ Reject",
}
HEADERS = ["#", "Defect", "What the model sees", "Severity", "Action", "Size %", "Sure"]
BUTTONS = ["download", "fullscreen"]  # no "share" button: photos stay on this computer
WIDTHS = ["5%", "15%", "32%", "14%", "14%", "10%", "10%"]
EXAMPLES = [
    ("bottle", "broken_large", "000.png"),
    ("metal_nut", "bent", "000.png"),
    ("screw", "scratch_neck", "008.png"),
    ("metal_nut", "good", "000.png"),
]


def words(name: str) -> str:
    return name.replace("_", " ")


def table(result: Result) -> list[list]:
    return [
        [
            d.id + 1,
            words(d.defect_type),
            d.description,
            d.severity.value,
            words(d.recommended_action.value),
            round(100 * d.location.mask.area_fraction, 1),
            f"{d.confidence:.0%}",
        ]
        for d in result.report.defects
    ]


def verdict(result: Result) -> str:
    text = VERDICTS[result.report.decision.value]
    if result.report.defects:
        reasons = dict.fromkeys(result.report.decision_reason.split("; "))  # say each one once
        text += f"\n{words('; '.join(reasons))}"
    if result.steps:
        text += "\n\nAgent's steps: " + " → ".join(words(s["tool"] or "reminder") for s in result.steps)
    return text


def build_page(service: InspectionService) -> gr.Blocks:
    def run(path: str | None, part_type: str, use_agent: bool):
        if not path:
            raise gr.Error("Choose a photo first.")
        try:
            with open(path, "rb") as f:
                result = service.inspect(read_photo(f.read()), part_type, use_agent)
        except (BadPhoto, OllamaError) as e:
            raise gr.Error(str(e)) from e
        return verdict(result), result.overlay, result.heatmap, table(result), result.report.model_dump(mode="json")

    # analytics_enabled=False: Gradio would otherwise report usage to its makers.
    with gr.Blocks(title="Visual Inspection", analytics_enabled=False) as page:
        gr.Markdown(
            "# Visual inspection\nUpload a photo of a bottle (from above), metal nut or screw, like the ones in the "
            "MVTec AD dataset. Other objects or backgrounds will be flagged as unusual."
        )
        with gr.Row():
            with gr.Column(scale=1):
                photo = gr.Image(type="filepath", label="Photo", sources=["upload", "clipboard"], height=320)
                part_type = gr.Radio([(LABELS[c], c) for c in DEFECT_TYPES], value="bottle", label="Part type")
                use_agent = gr.Checkbox(label="Let the agent choose the steps (about 4 minutes)", value=False)
                button = gr.Button("Inspect", variant="primary")
                examples = [
                    [str(p), c] for c, t, name in EXAMPLES if (p := DEFAULT_ROOT / c / "test" / t / name).exists()
                ]
                if examples:
                    gr.Examples(examples, inputs=[photo, part_type], label="Try one of these")
            with gr.Column(scale=2):
                summary = gr.Markdown("Results appear here. Allow about half a minute for each defect, and longer for the first photo.")
                with gr.Row():
                    overlay = gr.Image(label="Defects found", interactive=False, buttons=BUTTONS)
                    heatmap = gr.Image(label="Heatmap (red = unusual)", interactive=False, buttons=BUTTONS)
                defects = gr.Dataframe(
                    headers=HEADERS, column_widths=WIDTHS, label="Defects (size = share of the photo)", interactive=False, wrap=True
                )
                with gr.Accordion("Full report (JSON)", open=False):
                    report = gr.JSON(show_label=False)
        button.click(run, [photo, part_type, use_agent], [summary, overlay, heatmap, defects, report], api_name=False)
    return page
