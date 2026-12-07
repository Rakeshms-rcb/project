import sys, tempfile
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def demo_ds():
    from src import dataset
    d = Path(tempfile.mkdtemp())
    m = dataset.prepare_demo(d, n_train=300, n_val=60, n_test=80, natural_leaks=8)
    return d, m, d / "images"
