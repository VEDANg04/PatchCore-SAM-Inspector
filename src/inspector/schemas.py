"""Inspection report schema (Phase 4) and per-category acceptance rules.

Lines marked `# GUESS:` are example factory rules, not facts from the dataset. Change them freely:
everything downstream reads them from CATEGORY_SPECS.

Flow this schema is built for:
    PatchCore heatmap -> candidate regions -> SAM 2 masks -> VLM describes each region
    -> rules in CATEGORY_SPECS turn (defect type, size) into severity and action
    -> InspectionReport, validated here.

Two models are defined on purpose:
    VLMDefectOutput    the small part the VLM fills in (sent to Ollama as the JSON schema).
                       Kept short: a smaller schema means fewer hallucinated fields.
    InspectionReport   the full report. Geometry, scores and the decision are filled in by
                       code (masks, tools, rules), never by the VLM.

Coordinates are pixels in the ORIGINAL image (not the 256x256 model input), origin top-left.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

SCHEMA_VERSION = "0.1.0"

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

Category = Literal["bottle", "metal_nut", "screw"]

# MVTec AD folder names, so VLM output can be scored against the ground-truth label directly.
DEFECT_TYPES: dict[str, tuple[str, ...]] = {
    "bottle": ("broken_large", "broken_small", "contamination"),
    "metal_nut": ("bent", "color", "flip", "scratch"),
    "screw": ("manipulated_front", "scratch_head", "scratch_neck", "thread_side", "thread_top"),
}
# The VLM may answer "unknown" when a region is anomalous but fits no known type.
UNKNOWN = "unknown"


class Severity(str, Enum):
    """How bad one defect is. Decided by rules, not by the VLM."""

    MINOR = "minor"
    """Cosmetic only. Does not affect fit, function, sealing or safety. Part is still usable."""

    MAJOR = "major"
    """May affect function or would be refused by a customer on sight. Part should not ship as is."""

    CRITICAL = "critical"
    """Part cannot do its job or is unsafe (broken, wrong geometry, damaged thread or tip)."""


class Action(str, Enum):
    """What to do with the part because of one defect."""

    ACCEPT = "accept"            # harmless by the rules; the flagged part still gets a review
    REWORK = "rework"            # fixable (clean, re-orient); inspect again after
    SCRAP = "scrap"              # throw away
    MANUAL_REVIEW = "manual_review"  # a person must look: unknown type or low confidence


class Decision(str, Enum):
    """Verdict for the whole part."""

    ACCEPT = "accept"
    REJECT = "reject"
    REVIEW = "review"


class Region(str, Enum):
    """Coarse position in the photo, from a 3x3 grid over the image."""

    TOP_LEFT = "top_left"
    TOP = "top"
    TOP_RIGHT = "top_right"
    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"
    BOTTOM_LEFT = "bottom_left"
    BOTTOM = "bottom"
    BOTTOM_RIGHT = "bottom_right"


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

class BBox(BaseModel):
    """Axis-aligned box in original-image pixels. x_max / y_max are exclusive."""

    model_config = ConfigDict(frozen=True)

    x_min: int = Field(ge=0)
    y_min: int = Field(ge=0)
    x_max: int = Field(gt=0)
    y_max: int = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> BBox:
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("bbox needs x_max > x_min and y_max > y_min")
        return self


class MaskRef(BaseModel):
    """Where the defect's binary mask is stored. The mask itself is never put in the JSON.

    A PNG file next to the report (white = defect) keeps reports small and opens in any viewer.
    """

    path: str = Field(description="PNG, same size as the original image, 255 = defect pixel")
    source: Literal["patchcore", "sam2"] = Field(description="Which stage produced this mask")
    area_px: int = Field(ge=1, description="Defect pixels in the mask")
    area_fraction: float = Field(gt=0, le=1, description="area_px / (image width * height)")


class Location(BaseModel):
    region: Region
    description: str = Field(
        max_length=400,
        description="Plain words, e.g. 'chip on the rim at about 2 o'clock'",
    )
    bbox: BBox
    mask: MaskRef


# ---------------------------------------------------------------------------
# What the VLM fills in
# ---------------------------------------------------------------------------

class VLMDefectOutput(BaseModel):
    """The VLM's answer for ONE candidate region (a crop and the full image are both shown to it).

    The order matters: the model says where the defect is and what it sees before it has to name it.
    """

    location_description: str = Field(max_length=400, description="Where on the part it is, in a few words")
    description: str = Field(max_length=400, description="What looks wrong, in one short sentence")
    defect_type: str
    confidence: float = Field(ge=0, le=1, description="VLM's own confidence in defect_type")


# Some names are partly about size, and the mask measures size better than a VLM can judge it.
# (smallest, largest) share of the photo a type can cover; types not listed can have any size.
# Set from the defect sizes in the "tune" half of the test set.
SIZE_LIMITS: dict[str, dict[str, tuple[float, float]]] = {
    "bottle": {"broken_large": (0.06, 1.0), "broken_small": (0.0, 0.06)},
    # An upside-down nut differs everywhere, so nearly the whole nut (about 48%) lights up.
    "metal_nut": {"flip": (0.3, 1.0), "bent": (0.0, 0.3), "color": (0.0, 0.3), "scratch": (0.0, 0.3)},
}


def possible_types(category: str, area_fraction: float) -> tuple[str, ...]:
    """The category's defect types that can have this measured size."""
    limits = SIZE_LIMITS.get(category, {})
    return tuple(
        t for t in DEFECT_TYPES[category] if limits.get(t, (0, 1))[0] <= area_fraction <= limits.get(t, (0, 1))[1]
    )


def vlm_output_model(category: str, area_fraction: float) -> type[VLMDefectOutput]:
    """VLMDefectOutput with defect_type limited to the possible types plus 'unknown'.

    If the measured size leaves only one type, that is the answer, and the VLM only describes it.

    Its JSON schema goes to Ollama, which then cannot produce any other defect type.
    """
    types = possible_types(category, area_fraction)
    allowed = Literal[types if len(types) == 1 else (*types, UNKNOWN)]
    return create_model(f"VLMDefectOutput_{category}", __base__=VLMDefectOutput, defect_type=(allowed, ...))


# ---------------------------------------------------------------------------
# Full report
# ---------------------------------------------------------------------------

class Defect(BaseModel):
    id: int = Field(ge=0, description="Index within this report")
    defect_type: str = Field(description="MVTec defect name for the category, or 'unknown'")
    description: str = Field(max_length=400)
    location: Location
    anomaly_score: float = Field(ge=0, description="Max PatchCore score inside the mask")
    confidence: float = Field(ge=0, le=1, description="Confidence in defect_type (from the VLM)")
    severity: Severity
    recommended_action: Action
    rule: str = Field(description="Which rule in CATEGORY_SPECS gave the severity, for auditing")


class InspectionReport(BaseModel):
    schema_version: str = SCHEMA_VERSION
    image_path: str
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    category: Category
    image_anomaly_score: float = Field(ge=0, description="PatchCore image-level score")
    anomaly_threshold: float = Field(ge=0, description="Threshold used to call the image anomalous")
    defects: list[Defect] = Field(default_factory=list)
    decision: Decision
    decision_reason: str = Field(max_length=300)
    models: dict[str, str] = Field(
        default_factory=dict,
        description="Model names and versions, e.g. {'anomaly': 'patchcore-wrn50', 'vlm': 'qwen2.5vl:7b'}",
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def is_flagged(self) -> bool:
        """PatchCore found the image as a whole abnormal."""
        return self.image_anomaly_score > self.anomaly_threshold

    @model_validator(mode="after")
    def _consistent(self) -> InspectionReport:
        allowed = set(DEFECT_TYPES[self.category]) | {UNKNOWN}
        for d in self.defects:
            if d.defect_type not in allowed:
                raise ValueError(f"defect_type {d.defect_type!r} is not valid for {self.category}")
            b = d.location.bbox
            if b.x_max > self.image_width or b.y_max > self.image_height:
                raise ValueError(f"defect {d.id}: bbox lies outside the image")
        expected = decide(self.defects, self.is_flagged)
        if self.decision != expected:
            raise ValueError(f"decision {self.decision.value!r} disagrees with rules ({expected.value!r})")
        return self


# ---------------------------------------------------------------------------
# Acceptance rules (used by the get_category_spec tool in Phase 5)
# ---------------------------------------------------------------------------

class DefectRule(BaseModel):
    """Severity for one defect type. If area_fraction >= escalate_at, severity goes up one level."""

    severity: Severity
    escalate_at: float | None = Field(default=None, gt=0, le=1)
    action: dict[Severity, Action]
    note: str = ""


class CategorySpec(BaseModel):
    category: Category
    part: str
    rules: dict[str, DefectRule]
    min_confidence: float = Field(
        default=0.5, ge=0, le=1,
        description="Below this VLM confidence a defect goes to manual review",  # GUESS: 0.5
    )


_SCRAP_ALL = {Severity.MINOR: Action.SCRAP, Severity.MAJOR: Action.SCRAP, Severity.CRITICAL: Action.SCRAP}
_BY_SIZE = {Severity.MINOR: Action.ACCEPT, Severity.MAJOR: Action.SCRAP, Severity.CRITICAL: Action.SCRAP}

CATEGORY_SPECS: dict[str, CategorySpec] = {
    "bottle": CategorySpec(
        category="bottle",
        part="glass bottle, seen from above (rim and inside)",
        rules={
            "broken_large": DefectRule(severity=Severity.CRITICAL, action=_SCRAP_ALL,
                                       note="Broken glass: unsafe, always scrap."),
            # GUESS: a small chip on the rim is still a cut and leak risk, so major, never accept.
            "broken_small": DefectRule(severity=Severity.MAJOR, action=_SCRAP_ALL,
                                       note="Any chip on glass is rejected."),
            # GUESS: small contamination can be washed out (rework); large = major. 5% of image
            # (the typical contamination in the test photos covers 7%).
            "contamination": DefectRule(
                severity=Severity.MINOR, escalate_at=0.05,
                action={Severity.MINOR: Action.REWORK, Severity.MAJOR: Action.SCRAP,
                        Severity.CRITICAL: Action.SCRAP},
                note="Foreign matter inside. Small = wash and re-inspect.",
            ),
        },
    ),
    "metal_nut": CategorySpec(
        category="metal_nut",
        part="metal nut with four tabs, seen from above",
        rules={
            "bent": DefectRule(severity=Severity.CRITICAL, action=_SCRAP_ALL,
                               note="Bent tab: wrong geometry, will not fit."),
            # GUESS: 'flip' means the nut is upside down, not damaged. Re-orient and re-inspect.
            "flip": DefectRule(
                severity=Severity.MAJOR,
                action={Severity.MINOR: Action.REWORK, Severity.MAJOR: Action.REWORK,
                        Severity.CRITICAL: Action.REWORK},
                note="Part is upside down. Turn it over and inspect again.",
            ),
            # GUESS: discoloration is cosmetic unless large (2% of image, the typical size).
            "color": DefectRule(severity=Severity.MINOR, escalate_at=0.02, action=_BY_SIZE,
                                note="Stain or discoloration."),
            # GUESS: small scratches are cosmetic; 5% of image or more = major.
            "scratch": DefectRule(severity=Severity.MINOR, escalate_at=0.05, action=_BY_SIZE,
                                  note="Surface scratch."),
        },
    ),
    "screw": CategorySpec(
        category="screw",
        part="screw lying on its side (head, neck, thread, tip)",
        rules={
            "manipulated_front": DefectRule(severity=Severity.CRITICAL, action=_SCRAP_ALL,
                                            note="Damaged tip: screw will not start."),
            "thread_side": DefectRule(severity=Severity.CRITICAL, action=_SCRAP_ALL,
                                      note="Damaged thread: will not fasten."),
            "thread_top": DefectRule(severity=Severity.CRITICAL, action=_SCRAP_ALL,
                                     note="Damaged thread: will not fasten."),
            # GUESS: head scratch is cosmetic unless large; it could stop a driver from seating.
            "scratch_head": DefectRule(severity=Severity.MINOR, escalate_at=0.003, action=_BY_SIZE,
                                       note="Scratch on the head."),
            # GUESS: neck is under load, so treat any scratch there as major.
            "scratch_neck": DefectRule(severity=Severity.MAJOR, action=_SCRAP_ALL,
                                       note="Scratch on the neck (load-bearing)."),
        },
    ),
}

_ORDER = [Severity.MINOR, Severity.MAJOR, Severity.CRITICAL]


def grade(
    category: str, defect_type: str, area_fraction: float, confidence: float, weak_region: bool = False
) -> tuple[Severity, Action, str]:
    """Turn one detected defect into (severity, action, rule name).

    weak_region: the region is only the hottest spot of a flagged image, not a clear blob, so its
    position is uncertain and a person should look.
    """
    spec = CATEGORY_SPECS[category]
    if defect_type == UNKNOWN or defect_type not in spec.rules:
        # GUESS: unknown anomalies are treated as major and sent to a person.
        return Severity.MAJOR, Action.MANUAL_REVIEW, f"{category}.unknown"
    rule = spec.rules[defect_type]
    severity = rule.severity
    if rule.escalate_at is not None and area_fraction >= rule.escalate_at and severity != Severity.CRITICAL:
        severity = _ORDER[_ORDER.index(severity) + 1]
    if confidence < spec.min_confidence:
        return severity, Action.MANUAL_REVIEW, f"{category}.{defect_type}.low_confidence"
    if weak_region:
        return severity, Action.MANUAL_REVIEW, f"{category}.{defect_type}.weak_region"
    return severity, rule.action[severity], f"{category}.{defect_type}"


def decide(defects: list[Defect], flagged: bool) -> Decision:
    """Whole-part verdict: reject if any defect needs scrap or rework, otherwise review if flagged.

    A part that PatchCore flags is never accepted automatically, even when every defect found looks
    harmless: the VLM may have named it wrongly (it called some bent nuts "scratch"). A person decides.
    GUESS: rework counts as reject (the part does not ship as is).
    """
    actions = {d.recommended_action for d in defects}
    if Action.SCRAP in actions or Action.REWORK in actions:
        return Decision.REJECT
    if flagged or Action.MANUAL_REVIEW in actions:
        return Decision.REVIEW
    return Decision.ACCEPT
