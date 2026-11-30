"""Read and check the configuration."""
import hashlib
import json
import tomllib
from pathlib import Path

KEYS = {
    "run": {"results_dir", "output_dir", "models"},
    "data": {"judgment", "energy", "budgets"},
    "carbon": {"csv", "metric", "n_buckets"},
    "weights": {"levels"},
    "operating_point": {"tolerance", "sensitivity"},
}


class ConfigError(Exception):
    pass


def load_config(path):
    path = Path(path)
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    errors = check(cfg)
    if errors:
        raise ConfigError("Ungültige Konfiguration:\n  - " + "\n  - ".join(errors))
    cfg["base_dir"] = str(path.resolve().parent)
    return cfg


def check(cfg):
    errors = []
    for section in cfg:
        if section not in KEYS:
            errors.append(f"unbekannter Abschnitt [{section}]")
    for section, keys in KEYS.items():
        if section not in cfg:
            errors.append(f"Abschnitt [{section}] fehlt")
            continue
        present = set(cfg[section])
        if present - keys:
            errors.append(f"[{section}]: unbekannte Schlüssel {sorted(present - keys)}")
        if keys - present:
            errors.append(f"[{section}]: fehlende Schlüssel {sorted(keys - present)}")
    if errors:
        return errors

    models = cfg["run"]["models"]
    if not models or len(set(models)) != len(models):
        errors.append("run.models: mindestens ein Modell, jedes nur einmal")
    data = cfg["data"]
    if data["judgment"] not in ("measured", "first_box"):
        errors.append('data.judgment: "measured" oder "first_box"')
    if data["energy"] not in ("total", "thinking"):
        errors.append('data.energy: "total" oder "thinking"')
    budgets = data["budgets"]
    if not budgets or not all(is_int(b) and b > 0 for b in budgets) or budgets != sorted(set(budgets)):
        errors.append("data.budgets: positive ganze Zahlen, aufsteigend, jede nur einmal")
    if cfg["carbon"]["metric"] not in ("direct", "lca"):
        errors.append('carbon.metric: "direct" oder "lca"')
    n_buckets = cfg["carbon"]["n_buckets"]
    if not is_int(n_buckets) or n_buckets < 1:
        errors.append("carbon.n_buckets: ganze Zahl ab 1")
    if cfg["weights"]["levels"] not in ("level", "questions", "middle", "easy", "hard"):
        errors.append('weights.levels: "level", "questions", "middle", "easy" oder "hard"')
    op = cfg["operating_point"]
    if not isinstance(op["sensitivity"], list):
        errors.append("operating_point.sensitivity: Liste von Toleranzen")
    else:
        values = [op["tolerance"]] + op["sensitivity"]
        if not all(is_number(v) and 0 <= v <= 100 for v in values) or len(set(values)) != len(values):
            errors.append("operating_point: Toleranzen in pp zwischen 0 und 100, jede nur einmal")
    return errors


def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def resolve(cfg, value):
    """Relative paths are relative to the folder of the config file."""
    path = Path(value)
    if path.is_absolute():
        return path
    return (Path(cfg["base_dir"]) / path).resolve()


def sections(cfg):
    """The config without the inserted folder path, for the provenance in the artifact."""
    return {name: cfg[name] for name in KEYS}


def config_hash(cfg):
    """Hash over everything that changes a policy; paths and the model list do not count."""
    carbon = {k: v for k, v in cfg["carbon"].items() if k != "csv"}
    relevant = {"data": cfg["data"], "carbon": carbon, "weights": cfg["weights"],
                "operating_point": cfg["operating_point"]}
    return hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()
