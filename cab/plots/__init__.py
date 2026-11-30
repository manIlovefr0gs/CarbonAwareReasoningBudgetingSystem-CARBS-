"""Figures and tables of the thesis from the results of eval and variants."""
import tomllib
from pathlib import Path

# default config of all scripts: the main case (Germany). For another grid pass --config.
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "eval" / "DE.toml"


def variants_dir(cfg):
    """Output folder of the variants from the config with the same name in configs/variants/."""
    vcfg = cfg.resolve().parent.parent / "variants" / cfg.name
    if not vcfg.exists():
        raise SystemExit(f"{vcfg} nicht gefunden; --variants-dir angeben")
    with open(vcfg, "rb") as fh:
        return (vcfg.parent / tomllib.load(fh)["run"]["output_dir"]).resolve()
