"""Read and check the configuration."""
import tomllib
from pathlib import Path

KEYS = {
    "run": {"results_dir", "policies_dir", "output_dir", "models", "weights"},
    "carbon": {"csv"},
    "energy": {"window_factors"},
}
OPTIONAL = {"grids": {"countries", "output_dir"}}     # only for python main.py plots grids


WEIGHT_MODES = ("level", "questions", "middle", "easy", "hard")


class ConfigError(Exception):
    pass


def load_config(path):
    path = Path(path)
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    errors = []
    for section in cfg:
        if section not in KEYS and section not in OPTIONAL:
            errors.append(f"unbekannter Abschnitt [{section}]")
    for section, keys in OPTIONAL.items():
        if section in cfg and set(cfg[section]) != keys:
            errors.append(f"[{section}]: Schlüssel {sorted(keys)} erwartet, gefunden {sorted(cfg[section])}")
    for section, keys in KEYS.items():
        if section not in cfg:
            errors.append(f"Abschnitt [{section}] fehlt")
            continue
        present = set(cfg[section])
        if present - keys:
            errors.append(f"[{section}]: unbekannte Schlüssel {sorted(present - keys)}")
        if keys - present:
            errors.append(f"[{section}]: fehlende Schlüssel {sorted(keys - present)}")
    if not errors:
        models = cfg["run"]["models"]
        if not models or len(set(models)) != len(models):
            errors.append("run.models: mindestens ein Modell, jedes nur einmal")
        if cfg["run"]["weights"] not in WEIGHT_MODES:
            errors.append("run.weights: " + ", ".join(f'"{m}"' for m in WEIGHT_MODES))
    if errors:
        raise ConfigError("Ungültige Konfiguration:\n  - " + "\n  - ".join(errors))
    cfg["base_dir"] = str(path.resolve().parent)
    return cfg


def resolve(cfg, value):
    """Relative paths are relative to the folder of the config file."""
    path = Path(value)
    if path.is_absolute():
        return path
    return (Path(cfg["base_dir"]) / path).resolve()


def policy_dir(cfg, model):
    """Policies of a model under one weighting: <policies_dir>/<model>/<weights>."""
    return resolve(cfg, cfg["run"]["policies_dir"]) / model / cfg["run"]["weights"]


def output_dir(cfg, model):
    """Output of a model under one weighting: <output_dir>/<model>/<weights>."""
    return resolve(cfg, cfg["run"]["output_dir"]) / model / cfg["run"]["weights"]


def check_weights(cfg, provenance, where):
    """The weighting in the folder name must be the one the generator built the policies with."""
    built = provenance["config"]["weights"]["levels"]
    if built != cfg["run"]["weights"]:
        raise ConfigError(f"{where}: Policies mit Gewichtung {built!r} gebaut, run.weights ist {cfg['run']['weights']!r}")
    return built
