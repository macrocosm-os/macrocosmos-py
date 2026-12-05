"""AGENTS.md stays short and true: every path it names exists, every env var is real."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENTS = (ROOT / "AGENTS.md").read_text()
PATH = re.compile(
    r"(?<![\w/.])((?:src|tests|scripts|examples|protos|\.github)/[\w./-]*\w)(?![\w*])"
)


def test_agents_md_is_short():
    assert len(AGENTS.splitlines()) <= 150


def test_every_path_in_agents_md_exists():
    missing = [p for p in set(PATH.findall(AGENTS)) if not (ROOT / p).exists()]
    assert not missing, missing


def test_every_env_var_in_agents_md_is_read_by_the_client():
    http = (ROOT / "src/macrocosmos/post_training/_http.py").read_text()
    unknown = [
        v
        for v in set(re.findall(r"MACROCOSMOS_[A-Z_]+", AGENTS))
        if f'"{v}"' not in http
    ]
    assert not unknown, unknown
