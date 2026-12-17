"""Load the configuration and check it statically"""
from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

SCHEMA_VERSION = 2      # 2: the sampling of the thinking phase is set per model, no longer under [thinking]
SPLITS = ("stratified", "train", "test")
GOLD_FORMATS = ("plain", "gsm8k")
FORCINGS = ("rounds", "wait")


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
    # True: load a multimodal model without its vision part (vLLM: --language-model-only). Text
    # requests never use that part; its memory then goes to the KV cache.
    language_model_only: bool = False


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
    # How the wait cue gets into a forced trace. "rounds": one request per insertion, as in the thesis.
    # "wait": one request per question; vLLM writes the cue in place of a stop token (waitproc).
    forcing: str = "rounds"
    # True: think only once per question, up to the largest budget. Every budget then takes the first
    # n tokens of that trace and only the answer phase runs again.
    sweep: bool = False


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
    # Sampling of the thinking phase, as recommended for the model. The answer phase is always greedy.
    temperature: float
    top_p: float
    top_k: int                  # 0 = off
    presence_penalty: float     # 0.0 = off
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
    thinking = raw.get("thinking")
    moved = sorted({"temperature", "top_p"} & set(thinking)) if isinstance(thinking, dict) else []
    if moved:
        raise ConfigError(f"thinking: {moved} stehen seit schema_version 2 je Modell unter [[models]]")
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
    need(th.forcing in FORCINGS, f"thinking.forcing ∈ {FORCINGS}")
    need(not th.sweep or (th.forcing == "wait" and bool(th.budgets)),
         'thinking.sweep braucht forcing = "wait" und mindestens ein Budget')
    need(en.window_size >= 4 * cfg.engine.max_num_seqs, "energy.window_size < 4 × engine.max_num_seqs")
    need(len(en.gpu_indices) >= cfg.engine.tensor_parallel_size,
         "energy.gpu_indices muss alle GPUs des Modells enthalten (≥ tensor_parallel_size)")
    need(0 < cfg.split.test_fraction < 1, "split.test_fraction muss in (0, 1) liegen")
    for m in cfg.models:        # the ranges are the ones vLLM accepts
        need(_is_number(m.temperature) and 0 <= m.temperature <= 2, f"{m.name}: temperature muss in [0, 2] liegen")
        need(_is_number(m.top_p) and 0 < m.top_p <= 1, f"{m.name}: top_p muss in (0, 1] liegen")
        need(type(m.top_k) is int and m.top_k >= 0, f"{m.name}: top_k muss eine ganze Zahl ≥ 0 sein (0 = aus)")
        need(_is_number(m.presence_penalty) and -2 <= m.presence_penalty <= 2,
             f"{m.name}: presence_penalty muss in [-2, 2] liegen")
        # vLLM counts only the tokens generated in the current request. Forcing in rounds sends a new
        # request per round, so the penalty would start again in every round.
        need(not th.budgets or th.forcing != "rounds" or m.presence_penalty == 0,
             f"{m.name}: presence_penalty ≠ 0 geht nicht zusammen mit thinking.budgets und "
             f'forcing = "rounds" (die Penalty beginnt in jeder Runde neu); forcing = "wait" nutzen')
    for d in cfg.datasets:
        need((d.level is None) != (d.level_field is None), f"{d.name}: genau eines von level/level_field")
        need(d.split in SPLITS, f"{d.name}: split ∈ {SPLITS}")
        need(d.gold_format in GOLD_FORMATS, f"{d.name}: gold_format ∈ {GOLD_FORMATS}")
        need(d.n_items > 0, f"{d.name}: n_items > 0")
    if errors:
        raise ConfigError("Ungültige Konfiguration:\n  - " + "\n  - ".join(errors))


def energy_runs(cfg: Config) -> Config:
    """The same configuration with every budget as a run of its own, measured as in the thesis,
    instead of cut from one trace. Own output folder. The natural run is not repeated: it is a
    measured run of its own in either case."""
    out = replace(
        cfg,
        run=replace(cfg.run, output_dir=cfg.run.output_dir.rstrip("/\\") + "_energy"),
        thinking=replace(cfg.thinking, sweep=False, natural=False),
    )
    validate(out)
    return out


def smoke(cfg: Config) -> Config:
    """The same configuration as a short functional test: few questions, two of its small budgets,
    short idle measurements, own output folder. Engine and models stay as they are, so the start-up
    of the real run is tested as well (model, chat template, context length, wait insertion)."""
    th = cfg.thinking
    small = [b for b in th.budgets if b <= 1000] or th.budgets[:1]
    budgets = sorted({*small[:1], *small[-1:]})
    out = replace(
        cfg,
        run=replace(cfg.run, output_dir=cfg.run.output_dir.rstrip("/\\") + "_smoke"),
        thinking=replace(th, budgets=budgets, natural_cap=max([min(th.natural_cap, 2000), *budgets])),
        energy=replace(cfg.energy, idle_seconds=min(cfg.energy.idle_seconds, 5.0), stable_seconds=0.0,
                       stable_timeout_s=min(cfg.energy.stable_timeout_s, 5.0)),
        datasets=[replace(d, n_items=min(d.n_items, 8)) for d in cfg.datasets],
    )
    validate(out)
    return out


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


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
