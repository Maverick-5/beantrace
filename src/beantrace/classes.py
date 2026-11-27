"""Bean classes and how each one counts towards a grade.

Defect weights follow the Specialty Coffee Association (SCA) green arabica
grading method: a number of beans with a given defect add up to one
"full defect". Check the figures against the current SCA handbook before
quoting them in the report.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BeanClass:
    name: str
    category: int  # 0 = sound bean, 1 = primary defect, 2 = secondary defect
    beans_per_full_defect: int  # 0 for sound beans
    description: str


# Transfer-phase label set. Kept small on purpose: rare classes are merged
# until there are enough photos to split them.
BEAN_CLASSES: tuple[BeanClass, ...] = (
    BeanClass("normal", 0, 0, "Sound bean, even colour, no visible damage"),
    BeanClass("full_black", 1, 1, "Whole bean black or very dark"),
    BeanClass("full_sour", 1, 1, "Whole bean yellow-red or brown, fermented"),
    BeanClass("severe_insect", 1, 5, "Three or more insect holes"),
    BeanClass("partial_black", 2, 3, "Black on less than half of the bean"),
    BeanClass("partial_sour", 2, 3, "Sour colouring on part of the bean"),
    BeanClass("broken", 2, 5, "Broken, chipped or cut"),
    BeanClass("slight_insect", 2, 10, "One or two insect holes"),
    BeanClass("immature", 2, 5, "Pale, wrinkled or underdeveloped"),
    # Roasted-bean defects. They count as defective beans but have no SCA green-grading weight.
    BeanClass("quaker", 2, 0, "Roasted: pale, under-developed bean among normally roasted ones"),
    BeanClass("burnt", 2, 0, "Roasted: much darker, shiny or oily, over-roasted"),
    BeanClass("under_roasted", 2, 0, "Roasted: yellow-green or very pale, barely roasted"),
)

CLASS_NAMES: tuple[str, ...] = tuple(c.name for c in BEAN_CLASSES)
CLASS_BY_NAME: dict[str, BeanClass] = {c.name: c for c in BEAN_CLASSES}

SPECIES: tuple[str, ...] = ("arabica", "robusta")

# Public-dataset label sets (see public.py). Neither is a BeanTrace defect
# label, so these models never load as the intake defect model.
# Roast degree, lightest to darkest (Kaggle "Coffee Bean Dataset Resized").
ROAST_LEVELS: tuple[str, ...] = ("green", "light", "medium", "dark")
# Green arabica bean grade (USK-Coffee dataset).
GRADE_CLASSES: tuple[str, ...] = ("premium", "peaberry", "longberry", "defect")
# Combined bean model: whether a bean is green or roasted, and its grade or roasted defect.
ROASTED_CLASSES: tuple[str, ...] = ("normal", "quaker", "fragment", "under", "burnt", "insect_mold")
BEAN_MODEL_CLASSES: tuple[str, ...] = tuple(f"green_{c}" for c in GRADE_CLASSES) + tuple(
    f"roasted_{c}" for c in ROASTED_CLASSES
)

# Areas of the chain. The inspector picks one before uploading; each has its own labels and model classes.
# Harvesting covers picked cherries and green beans (no cherry model yet); roasting covers roasted batches.
AREAS: dict[str, str] = {"harvest": "Harvesting", "roast": "Roasting"}
AREA_STAGE: dict[str, str] = {"harvest": "green", "roast": "roasted"}
ROAST_ONLY: frozenset[str] = frozenset({"quaker", "burnt", "under_roasted"})
# Damage that is visible on a roasted bean as well as on a green one.
ROAST_LABELS: frozenset[str] = ROAST_ONLY | {"normal", "broken", "severe_insect", "slight_insect"}


def area_labels(area: str | None) -> tuple[str, ...]:
    """Reviewer labels for an area. Inspections from before areas existed (None) keep every label."""
    if area is None:
        return CLASS_NAMES
    if area == "roast":
        return tuple(n for n in CLASS_NAMES if n in ROAST_LABELS)
    if area == "harvest":
        return tuple(n for n in CLASS_NAMES if n not in ROAST_ONLY)
    raise ValueError(f"Unknown area {area!r}. Known: {', '.join(AREAS)}")


def get_class(name: str) -> BeanClass:
    try:
        return CLASS_BY_NAME[name]
    except KeyError as exc:
        raise ValueError(f"Unknown bean class {name!r}. Known: {', '.join(CLASS_NAMES)}") from exc


# Lot quality: one overall label the inspector gives a tray, best to worst. It is the main record
# of a lot in both areas; labelling single beans is optional detail underneath it.
LOT_GRADES: tuple[str, ...] = ("excellent", "good", "fair", "poor", "reject")
LOT_GRADE_GUIDE: dict[str | None, dict[str, str]] = {
    "harvest": {
        "excellent": "Even size and colour, hardly any defects, no black, sour or insect-damaged beans",
        "good": "A few broken or immature beans, no primary defects",
        "fair": "Noticeable defects; usable after sorting",
        "poor": "Many defects, or black, sour or insect-damaged beans",
        "reject": "Not fit to roast: mould, heavy insect damage or mostly defective",
    },
    "roast": {
        "excellent": "Even roast colour, no quakers, burnt or broken beans",
        "good": "Mostly even, a few quakers or broken beans",
        "fair": "Uneven roast or noticeable quakers or burnt beans",
        "poor": "Many under- or over-roasted beans",
        "reject": "Not saleable: scorched, baked or mostly defective batch",
    },
    None: {
        "excellent": "Hardly any defects",
        "good": "A few minor defects",
        "fair": "Noticeable defects; usable after sorting",
        "poor": "Many or serious defects",
        "reject": "Not usable",
    },
}


def lot_grade_guide(area: str | None) -> dict[str, str]:
    """What each lot label means in an area, best first."""
    return LOT_GRADE_GUIDE.get(area, LOT_GRADE_GUIDE[None])
