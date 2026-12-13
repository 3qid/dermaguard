import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from dermaguard.config import load_config


@pytest.fixture(scope="session")
def config():
    return load_config()
