"""Evaluation metrics shared by the baseline and the CNN."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)


def summarise(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    """Accuracy, macro F1, Cohen's kappa, per-class report and confusion matrix.

    Macro F1 is the headline number: defect classes are rare, so plain
    accuracy would look good for a model that calls every bean "normal".
    """
    seen = set(y_true) | set(y_pred)
    present = [name for name in labels if name in seen]
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)) if len(set(y_true) | set(y_pred)) > 1 else 1.0,
        "labels": present,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=present).tolist(),
        "per_class": classification_report(y_true, y_pred, labels=present, output_dict=True, zero_division=0),
    }


def save(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=_jsonable))


def _jsonable(o):
    if isinstance(o, (np.integer, np.floating)):
        return o.item()
    raise TypeError(type(o))


def print_summary(name: str, report: dict) -> None:
    print(
        f"{name}: n={report['n']}  accuracy={report['accuracy']:.3f}  "
        f"macro_F1={report['macro_f1']:.3f}  kappa={report['cohen_kappa']:.3f}"
    )
