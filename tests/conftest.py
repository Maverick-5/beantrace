import random
from pathlib import Path

import pytest

from scripts.make_synthetic import main as make_synthetic


@pytest.fixture(scope="session")
def synthetic(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("synthetic")
    random.seed(0)
    make_synthetic(["--out", str(out), "--lots", "6", "--photos-per-lot", "2"])
    return out
