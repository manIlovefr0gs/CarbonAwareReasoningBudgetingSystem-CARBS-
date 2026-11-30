"""Orchestration: model → runs → measurement windows """
from __future__ import annotations

import asyncio
import logging
import platform
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version

from . import data, store
from .config import Config, ModelCfg
from .energy import GpuMeter, PhaseMeter, await_exclusive, measure_idle
from .forcing import GenResult, Thinking, TokenSpec, answer, derive_seed, think
from .scoring import is_correct, last_boxed

log = logging.getLogger("infgen")
J_PER_KWH = 3.6e6
PACKAGES = ("vllm", "torch", "transformers", "datasets", "math-verify", "nvidia-ml-py")


async def run(cfg: Config, only_model: str | None = None) -> None:
    models = [m for m in cfg.models if only_model in (None, m.name)]
    if not models:
        raise ValueError(f"Modell {only_model!r} steht nicht in der Konfiguration")
    items = data.load_items(cfg)
    items_hash = data.sync_items(cfg.output_dir / "items.jsonl", items)
    order = data.run_order(items, cfg.split.seed)
    log.info("%d Fragen (%d Test)", len(items), sum(it.split == "test" for it in items))
    meter = GpuMeter(cfg.energy.gpu_indices)
    try:
        for model in models:
            await run_model(cfg, model, order, items_hash, meter)
    finally:
        meter.close()


async def run_model(cfg: Config, model: ModelCfg, order: list[data.Item], items_hash: str,
                    meter: GpuMeter) -> None:
    from .engine import VLLMEngine, load_tokenizer, prompt_ids, prompt_text, token_spec

    model_dir = cfg.output_dir / model.name
    store.replay_pending(model_dir)
    await await_exclusive(meter)
    meta = store.Meta.open(model_dir, {
        "schema_version": cfg.run.schema_version,
        "measurement_hash": cfg.measurement_hash(model),
        "items_sha256": items_hash,
        "config": cfg.as_dict(),
        "model": asdict(model),
        "versions": _versions(),
        "system": meter.describe(),
    })

    tok = load_tokenizer(model)
    tk = token_spec(tok, cfg, model)
    texts = {it.sample_id: prompt_text(tok, cfg, model, it.question) for it in order}
    prompts = {sid: prompt_ids(tok, text) for sid, text in texts.items()}
    _check_context(cfg, tk, prompts)
    meta.ensure("tokenizer", {**asdict(tk), "prompt_example": texts[order[0].sample_id]})

    log.info("[%s] Leerlauf vor dem Laden", model.name)
    meta.set_idle("deep", await measure_idle(meter, cfg.energy))
    engine = VLLMEngine(cfg, model)
    try:
        await engine.warmup(prompts[order[0].sample_id])
        log.info("[%s] Leerlauf mit geladenem Modell", model.name)
        meta.set_idle("loaded_start", await measure_idle(meter, cfg.energy))
        datasets = [d.name for d in cfg.datasets]
        for budget in cfg.runs():
            done = store.done_ids(model_dir, datasets, budget, cfg.run.seed)
            todo = [it for it in order if it.sample_id not in done]
            k = store.next_window_index(model_dir, budget)
            for chunk in data.split_even(todo, cfg.energy.window_size):
                window_id = f"{store.window_tag(budget)}-w{k:03d}"
                await run_window(cfg, model, engine, meter, tok, tk, prompts, chunk, budget, window_id, model_dir)
                k += 1
        meta.set_idle("loaded_end", await measure_idle(meter, cfg.energy))
    finally:
        engine.shutdown()
    meta.finish()
    log.info("[%s] fertig", model.name)


async def run_window(cfg: Config, model: ModelCfg, engine, meter, tok, tk: TokenSpec,
                     prompts: dict[str, list[int]], chunk: list[data.Item], budget: int | None,
                     window_id: str, model_dir) -> None:
    capacity = cfg.engine.max_num_seqs

    phase = PhaseMeter(meter, capacity, len(chunk))
    p0 = engine.preemptions()

    async def think_one(it: data.Item) -> Thinking:
        async with phase.slot() as count:
            return await think(engine, prompts[it.sample_id], budget, tk, cfg.thinking,
                               lambda r: derive_seed(cfg.run.seed, it.sample_id, r), count)

    thoughts = await _gather(think_one(it) for it in chunk)
    think_row = phase.finish(window_id, "think", budget, _delta(p0, engine.preemptions()))

    live = [i for i, th in enumerate(thoughts) if th.stop_reason != "invalid_token"]
    phase = PhaseMeter(meter, capacity, len(live))
    p0 = engine.preemptions()

    async def answer_one(i: int) -> GenResult:
        async with phase.slot() as count:
            return await answer(engine, prompts[chunk[i].sample_id], thoughts[i].tokens, tk,
                                cfg.answer.max_tokens, count)

    answers = dict(zip(live, await _gather(answer_one(i) for i in live)))
    answer_row = phase.finish(window_id, "answer", budget, _delta(p0, engine.preemptions()))

    records = [_record(cfg, model, tok, it, len(prompts[it.sample_id]), budget, thoughts[i],
                       answers.get(i), think_row, answer_row)
               for i, it in enumerate(chunk)]
    store.commit_window(model_dir, cfg.run.seed, [think_row, answer_row], records)
    acc = sum(r["correct"] for r in records) / len(records)
    log.info("[%s] %s: %d Aufgaben | Acc %.3f | %.1f + %.1f s | %.0f J/1k Token (Denken, stationär=%s)",
             model.name, window_id, len(chunk), acc, think_row["duration_s"], answer_row["duration_s"],
             1e3 * think_row["j_per_token"], think_row["steady"])


def _record(cfg: Config, model: ModelCfg, tok, it: data.Item, prompt_len: int, budget: int | None,
            th: Thinking, ans: GenResult | None, think_row: dict, answer_row: dict) -> dict:
    ans_ids = ans.token_ids if ans else []
    answer_text = tok.decode(ans_ids, skip_special_tokens=True)
    response = cfg.answer.trigger + answer_text
    e_think = think_row["j_per_token"] * len(th.tokens) / J_PER_KWH
    e_answer = answer_row["j_per_token"] * len(ans_ids) / J_PER_KWH
    keep = cfg.run.store_text
    return {
        "sample_id": it.sample_id, "idx": it.idx, "dataset": it.dataset, "level": it.level,
        "model": model.hf_id, "budget": budget,
        "seed": derive_seed(cfg.run.seed, it.sample_id, 1),
        "correct": ans is not None and is_correct(response, it.gold),
        "guess": last_boxed(response) if ans is not None else "",
        "prompt_tokens": prompt_len,
        "gen_tokens": len(th.tokens) + len(ans_ids),
        "answer_tokens": len(ans_ids),
        "n_waits": th.n_waits, "n_rounds": th.n_rounds, "stop_reason": th.stop_reason,
        "answer_finish": ans.finish_reason if ans is not None else "skipped",
        "energy_kwh": e_think + e_answer,
        "energy_thinking_kwh": e_think,
        "window_id": think_row["window_id"],
        "timestamp_utc": think_row["t_start_utc"],
        "thinking": tok.decode(th.tokens, skip_special_tokens=False) if keep else None,
        "answer": answer_text if keep else None,
    }


async def _gather(coros) -> list:
    """Like asyncio.gather, but cancels all sibling tasks on an error."""
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(c) for c in coros]
    return [t.result() for t in tasks]


def _delta(before: int | None, after: int | None) -> int | None:
    return None if before is None or after is None else after - before


def _check_context(cfg: Config, tk: TokenSpec, prompts: dict[str, list[int]]) -> None:
    think_max = max([*cfg.thinking.budgets, cfg.thinking.natural_cap if cfg.thinking.natural else 0])
    need = max(map(len, prompts.values())) + think_max + 1 + len(tk.trigger_ids) + cfg.answer.max_tokens
    if need > cfg.engine.max_model_len:
        raise ValueError(f"engine.max_model_len={cfg.engine.max_model_len} zu klein, benötigt {need}")


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for pkg in PACKAGES:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out
