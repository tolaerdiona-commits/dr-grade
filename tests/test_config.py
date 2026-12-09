from pathlib import Path

import pytest

from dr_grade.config import TrainConfig, load_config

REPO = Path(__file__).resolve().parents[1]


def test_baseline_config_loads():
    cfg = load_config(REPO / "configs/baseline.yaml")
    assert cfg.model_name == "efficientnet_b0"
    assert cfg.seed == 42 and cfg.amp and cfg.pretrained


def test_overrides_apply(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("epochs: 3\n")
    cfg = load_config(path, batch_size=2)
    assert (cfg.epochs, cfg.batch_size) == (3, 2)


def test_unknown_key_rejected(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("epocs: 3\n")
    with pytest.raises(ValueError, match="epocs"):
        load_config(path)


def test_bad_loss_rejected():
    with pytest.raises(ValueError, match="loss"):
        TrainConfig(loss="l1")
