"""Random-forest baseline on hand-made features.

python -m beantrace.baseline --labels data/labels.csv --out runs/baseline
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import metrics
from .classes import CLASS_NAMES
from .dataset import class_counts, read_labels, split_by_lot
from .features import FEATURE_NAMES, extract_many


def run(labels_csv: Path, out_dir: Path, seed: int = 42) -> dict:
    splits = split_by_lot(read_labels(labels_csv), seed=seed)
    X = {k: extract_many([s.path for s in v]) for k, v in splits.items()}
    y = {k: [s.label for s in v] for k, v in splits.items()}

    model = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1),
    )
    model.fit(X["train"], y["train"])

    results = {}
    for split in ("val", "test"):
        report = metrics.summarise(y[split], list(model.predict(X[split])), list(CLASS_NAMES))
        metrics.print_summary(f"baseline/{split}", report)
        metrics.save(report, out_dir / f"{split}_metrics.json")
        results[split] = report

    rf = model.named_steps["randomforestclassifier"]
    importance = sorted(zip(FEATURE_NAMES, rf.feature_importances_.tolist(), strict=False), key=lambda t: -t[1])
    (out_dir / "feature_importance.json").write_text(json.dumps(importance, indent=2))
    (out_dir / "split_counts.json").write_text(json.dumps({k: class_counts(v) for k, v in splits.items()}, indent=2))
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/baseline"))
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    run(a.labels, a.out, a.seed)


if __name__ == "__main__":
    main()
