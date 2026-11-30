"""Inference generator.  Usage: python main.py infgen <config> [--model NAME] [--diagnose]"""
import argparse
import asyncio
import os
import logging

from cab.infgen.config import load_config


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Inference generator (vLLM, budget forcing, energy measurement)")
    ap.add_argument("config", help="path to the config file, e.g. configs/infgen/main.toml")
    ap.add_argument("--model", help="only this model (models[].name)")
    ap.add_argument("--diagnose", action="store_true", help="only diagnose existing runs")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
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
