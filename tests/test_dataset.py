import pytest

from beantrace.dataset import read_labels, split_by_lot


def test_labels_load_and_files_exist(synthetic):
    samples = read_labels(synthetic / "labels.csv")
    assert len(samples) > 200
    assert all(s.path.exists() for s in samples)


def test_split_never_shares_a_lot(synthetic):
    splits = split_by_lot(read_labels(synthetic / "labels.csv"))
    lots = {k: {s.lot_id for s in v} for k, v in splits.items()}
    assert lots["train"] and lots["val"] and lots["test"]
    assert not lots["train"] & lots["val"]
    assert not lots["train"] & lots["test"]
    assert not lots["val"] & lots["test"]


def test_bad_label_is_rejected(tmp_path):
    (tmp_path / "labels.csv").write_text("path,label,species,lot_id\na.png,banana,arabica,l1\n")
    with pytest.raises(ValueError, match="unknown label"):
        read_labels(tmp_path / "labels.csv")


def test_defect_training_allows_unverified_species(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("path,label,lot_id\na.png,normal,lot1\n")
    assert read_labels(path)[0].species == ""
