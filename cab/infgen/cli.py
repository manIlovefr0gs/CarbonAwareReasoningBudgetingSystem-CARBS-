"""Inference generator.
Usage: python main.py infgen <config> [--model NAME] [--gpu N] [--energy] [--smoke] [--diagnose]"""
import argparse
import asyncio
import os
import logging
from dataclasses import replace

from cab.infgen.config import energy_runs, load_config, smoke, validate


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Inference generator (vLLM, budget forcing, energy measurement)")
    ap.add_argument("config", help="path to the config file, e.g. configs/infgen/main.toml")
    ap.add_argument("--model", help="only this model (models[].name)")
    ap.add_argument("--gpu", type=int, help="physical GPU of this process, instead of energy.gpu_indices; "
                                            "a model folder stays bound to the GPU it was started on")
    ap.add_argument("--energy", action="store_true", help="energy runs: every budget as a run of its own instead of "
                                                          "cut from one trace, output in <output_dir>_energy")
    ap.add_argument("--smoke", action="store_true", help="short functional test of this config: a few questions, "
                                                         "two small budgets, output in <output_dir>_smoke")
    ap.add_argument("--diagnose", action="store_true", help="only diagnose existing runs")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.gpu is not None:
        cfg = replace(cfg, energy=replace(cfg.energy, gpu_indices=[args.gpu]))
        validate(cfg)
    if args.energy:
        cfg = energy_runs(cfg)
    if args.smoke:
        cfg = smoke(cfg)
    # Physical GPU(s) from energy.gpu_indices: vLLM sees only these, NVML measures exactly these.
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, cfg.energy.gpu_indices))
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    if args.diagnose:
        from cab.infgen import diagnose
        diagnose.run(cfg, args.model)
    else:
        from cab.infgen import runner
        asyncio.run(runner.run(cfg, args.model))
