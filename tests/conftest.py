"""Fixture bersama: bangun database leksikon sekali per sesi pytest."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def lexicon_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_path = tmp_path_factory.mktemp("lexicon") / "jv_lexicon.sqlite"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "build_lexicon.py"),
            "--db",
            str(db_path),
            "--quiet",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    return db_path
