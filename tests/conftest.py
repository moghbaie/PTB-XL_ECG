from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PTBXL = ROOT / "data" / "ptb-xl"
PTBXL_PLUS = ROOT / "data" / "ptb-xl-plus"


@pytest.fixture(scope="session")
def ptbxl_root() -> Path:
    if not (PTBXL / "ptbxl_database.csv").exists():
        pytest.skip("PTB-XL not downloaded; run scripts/download.sh")
    return PTBXL


@pytest.fixture(scope="session")
def ptbxl_plus_root() -> Path:
    if not (PTBXL_PLUS / "SHA256SUMS.txt").exists():
        pytest.skip("PTB-XL+ not downloaded; run scripts/download.sh")
    return PTBXL_PLUS
