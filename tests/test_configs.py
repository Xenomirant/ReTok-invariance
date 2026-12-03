"""Every shipped arm config parses under the current trainer (no stale or misspelled keys)."""
import sys
from pathlib import Path

import pytest

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs").rglob("*.json"))


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda p: str(p.relative_to(p.parents[2])))
def test_config_parses(cfg, monkeypatch):
    from retok.train import train_invariance
    monkeypatch.setattr(sys, "argv", ["train_invariance", "--config", str(cfg)])
    args = train_invariance.parse_args()
    assert args.output_dir.startswith("outputs/")
    assert not args.model_name.startswith("/"), "configs must name models by HF id"
