import sys
import types

import pytest

from fixtures import write_ci_csv, write_generator_output


@pytest.fixture
def gen_output(tmp_path):
    return write_generator_output(tmp_path / "results")


@pytest.fixture
def ci_csv(tmp_path):
    return write_ci_csv(tmp_path / "DE-2024-hourly.csv")


@pytest.fixture
def generation_config(monkeypatch):
    """Stands in for transformers.GenerationConfig, which token_spec asks for further EOS tokens.

    The returned dict holds the EOS ids that the model repository declares; None stands for a
    repository without generation_config.json.
    """
    declared = {"eos": None}

    class GenerationConfig:
        @classmethod
        def from_pretrained(cls, hf_id, revision=None):
            if declared["eos"] is None:
                raise OSError(f"{hf_id} has no generation_config.json")
            return types.SimpleNamespace(eos_token_id=declared["eos"])

    module = types.ModuleType("transformers")
    module.GenerationConfig = GenerationConfig
    monkeypatch.setitem(sys.modules, "transformers", module)
    return declared
