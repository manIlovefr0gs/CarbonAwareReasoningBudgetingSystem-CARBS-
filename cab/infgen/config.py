"""Load the configuration and check it statically"""
from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

SCHEMA_VERSION = 1
SPLITS = ("stratified", "train", "test")
GOLD_FORMATS = ("plain", "gsm8k")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class RunCfg:
    schema_version: int
    output_dir: str
    seed: int
    store_text: bool


@dataclass(frozen=True)
class EngineCfg:
    dtype: str
    max_model_len: int
    max_num_seqs: int
    gpu_memory_utilization: float
    tensor_parallel_size: int
    enable_prefix_caching: bool
    batch_invariant: bool


@dataclass(frozen=True)
class PromptCfg:
    system: str
    think_start: str


@dataclass(frozen=True)
class ThinkingCfg:
    budgets: list[int]
    natural: bool
    natural_cap: int
    wait: str
    think_end: str
    max_rounds: int
    temperature: float
    top_p: float


@dataclass(frozen=True)
class AnswerCfg:
    trigger: str
    max_tokens: int


@dataclass(frozen=True)
class SplitCfg:
    test_fraction: float
    seed: int


@dataclass(frozen=True)
class EnergyCfg:
    gpu_indices: list[int]
    window_size: int
    idle_seconds: float
    stable_band_w: float
    stable_seconds: float
    stable_timeout_s: float


@dataclass(frozen=True)
class ModelCfg:
    name: str
    hf_id: str
    revision: str
    chat_template_kwargs: dict = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetCfg:
    name: str
    hf_path: str
    hf_config: str
    hf_split: str
    revision: str
    n_items: int
    id_field: str
    id_prefix: str
    question_field: str
    answer_field: str
    gold_format: str
    split: str
    level: int | None = None
    level_field: str | None = None


_SECTIONS = {"run": RunCfg, "engine": EngineCfg, "prompt": PromptCfg, "thinking": ThinkingCfg,
             "answer": AnswerCfg, "split": SplitCfg, "energy": EnergyCfg}
_HASHED = ("prompt", "thinking", "answer", "engine", "energy", "split", "datasets")


@dataclass(frozen=True)
class Config:
    run: RunCfg
    engine: EngineCfg
    prompt: PromptCfg
    thinking: ThinkingCfg
    answer: AnswerCfg
    split: SplitCfg
    energy: EnergyCfg
    models: list[ModelCfg]
    datasets: list[DatasetCfg]

    @property
    def output_dir(self) -> Path:
        return Path(self.run.output_dir)

    def runs(self) -> list[int | None]:
        """Budgets in ascending order, then None for the natural run."""
        return [*self.thinking.budgets, *([None] if self.thinking.natural else [])]

    def as_dict(self) -> dict:
        return asdict(self)

    def measurement_hash(self, model: ModelCfg) -> str:
        """Hash over all settings of this model that affect the measurement."""
        full = self.as_dict()
        payload = {k: full[k] for k in _HASHED} | {"run_seed": self.run.seed, "model": asdict(model)}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_config(path: str | Path) -> Config:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    todo = sorted(_find_todo(raw))
    if todo:
        raise ConfigError("Platzhalter TODO ersetzen: " + ", ".join(todo))
    unknown = set(raw) - set(_SECTIONS) - {"models", "datasets"}
    if unknown:
        raise ConfigError(f"Unbekannte Abschnitte: {sorted(unknown)}")
    cfg = Config(
        **{key: _make(cls, raw.get(key, {}), key) for key, cls in _SECTIONS.items()},
        models=[_make(ModelCfg, m, f"models[{i}]") for i, m in enumerate(raw.get("models", []))],
        datasets=[_make(DatasetCfg, d, f"datasets[{i}]") for i, d in enumerate(raw.get("datasets", []))],
    )
    validate(cfg)
    return cfg


def validate(cfg: Config) -> None:
    errors: list[str] = []

    def need(ok: bool, msg: str) -> None:
        if not ok:
            errors.append(msg)

    th, en = cfg.thinking, cfg.energy
    need(cfg.run.schema_version == SCHEMA_VERSION, f"run.schema_version muss {SCHEMA_VERSION} sein")
    need(bool(cfg.models) and bool(cfg.datasets), "mindestens ein Modell und ein Datensatz nötig")
    for kind, names in (("models", [m.name for m in cfg.models]),
                        ("datasets", [d.name for d in cfg.datasets])):
        need(len(names) == len(set(names)), f"{kind}: Namen nicht eindeutig")
    need(bool(th.budgets) or th.natural, "weder Budgets noch natürlicher Lauf konfiguriert")
    need(all(b > 0 for b in th.budgets) and all(a < b for a, b in zip(th.budgets, th.budgets[1:])),
         "thinking.budgets: streng steigend und > 0")
    need(not th.budgets or max(th.budgets) <= th.natural_cap, "max(thinking.budgets) > natural_cap")
    need(bool(th.wait and th.think_end and cfg.answer.trigger), "wait, think_end und trigger dürfen nicht leer sein")
    need(th.max_rounds >= 1 and cfg.answer.max_tokens >= 1, "max_rounds und answer.max_tokens ≥ 1")
    need(en.window_size >= 4 * cfg.engine.max_num_seqs, "energy.window_size < 4 × engine.max_num_seqs")
    need(len(en.gpu_indices) >= cfg.engine.tensor_parallel_size,
         "energy.gpu_indices muss alle GPUs des Modells enthalten (≥ tensor_parallel_size)")
    need(0 < cfg.split.test_fraction < 1, "split.test_fraction muss in (0, 1) liegen")
    for d in cfg.datasets:
        need((d.level is None) != (d.level_field is None), f"{d.name}: genau eines von level/level_field")
        need(d.split in SPLITS, f"{d.name}: split ∈ {SPLITS}")
        need(d.gold_format in GOLD_FORMATS, f"{d.name}: gold_format ∈ {GOLD_FORMATS}")
        need(d.n_items > 0, f"{d.name}: n_items > 0")
    if errors:
        raise ConfigError("Ungültige Konfiguration:\n  - " + "\n  - ".join(errors))


def _make(cls, raw: dict, where: str):
    unknown = set(raw) - {f.name for f in fields(cls)}
    if unknown:
        raise ConfigError(f"{where}: unbekannte Schlüssel {sorted(unknown)}")
    try:
        return cls(**raw)
    except TypeError as e:
        raise ConfigError(f"{where}: {e}") from None


def _find_todo(obj, path: str = ""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _find_todo(v, f"{path}.{k}" if path else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _find_todo(v, f"{path}[{i}]")
    elif obj == "TODO":
        yield path
