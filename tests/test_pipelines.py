import json

import pytest

from beantrace import baseline


def test_baseline_runs_and_learns_synthetic_colours(synthetic, tmp_path):
    results = baseline.run(synthetic / "labels.csv", tmp_path)
    assert (tmp_path / "test_metrics.json").exists()
    # Synthetic classes differ mainly by colour, so the baseline should do well.
    assert results["test"]["macro_f1"] > 0.6
    assert json.loads((tmp_path / "feature_importance.json").read_text())


def test_cnn_smoke_run(synthetic, tmp_path):
    pytest.importorskip("timm")
    from beantrace.train import TrainConfig, run

    cfg = TrainConfig(
        model="mobilenetv3_small_050",
        pretrained=False,
        epochs=1,
        batch_size=16,
        image_size=64,
        num_workers=0,
        out_dir=str(tmp_path),
    )
    results = run(cfg, synthetic / "labels.csv")
    assert 0.0 <= results["test"]["accuracy"] <= 1.0
    import cv2

    from beantrace.predict import DefectModel
    from beantrace.segment import find_beans

    predictor = DefectModel(next(tmp_path.glob("*/best.pt")))
    photo = cv2.imread(str(next((synthetic / "photos").rglob("*.png"))))
    beans = find_beans(photo)
    suggestions = predictor(beans)
    assert len(suggestions) == len(beans) > 0
    assert set(suggestions) <= set(predictor.labels)
