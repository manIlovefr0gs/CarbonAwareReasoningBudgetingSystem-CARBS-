"""configs/infgen/main.toml holds the settings of the measurement runs.

Every measurement run writes the measurement_hash of its settings to meta.json. The data of the thesis
comes from five runs. Each differs from main.toml only in the values listed below; with
them filled in, the hash of the run must come out. The test needs neither GPU nor measurement data.
"""
from dataclasses import replace
from pathlib import Path

import pytest

from cab.infgen.config import load_config

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "infgen" / "main.toml"
BUDGETS = [128, 256, 512, 1024, 1500, 2000, 3000, 4000, 5000, 6000, 8000, 16000]

# model, difference of the run from main.toml, measurement_hash from data/results/<model>/meta.json or meta16k.json
RUNS = [
    ("r1-distill-qwen-1.5b", {"engine": {"max_num_seqs": 16}},
     "c5348b515ce537c9623d017c9fb6c6fef167d4595485e9bba7274b5dab4f7560"),
    ("r1-distill-qwen-7b", {"thinking": {"budgets": BUDGETS[:-1]}},
     "1af6fded497730a1464f8eccfe5c0c721ca9306acfe4e0805bc81cbccb838d88"),
    ("r1-distill-qwen-7b", {"thinking": {"budgets": BUDGETS[-1:]}},
     "eea1b071e75938fded308d5900bd4cec4d062b1b6f61773ccc4e4faf494e131d"),
    ("r1-distill-llama-8b", {"thinking": {"budgets": BUDGETS[:-1]}},
     "88c85a2e6959d41fdf07385daf7b6dc15c65c0e77c21cd4a8df73b2189147d99"),
    ("r1-distill-llama-8b", {"thinking": {"budgets": BUDGETS[-1:], "natural": False}},
     "08d37bcf340a5b847a0e4549c6995c27494800abd7a4835e01eb8e4bb048d45e"),
]


@pytest.mark.parametrize("model, changes, expected", RUNS)
def test_main_config_reproduces_the_measurement_hash(model, changes, expected):
    cfg = load_config(CONFIG)
    assert cfg.thinking.budgets == BUDGETS
    for section, values in changes.items():
        cfg = replace(cfg, **{section: replace(getattr(cfg, section), **values)})
    models = {m.name: m for m in cfg.models}
    assert cfg.measurement_hash(models[model]) == expected
