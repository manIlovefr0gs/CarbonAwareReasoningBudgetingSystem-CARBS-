"""Orchestration: model → runs → measurement windows """
from __future__ import annotations

import asyncio
import logging
import platform
from array import array
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version

from . import data, store
from .config import Config, ModelCfg
from .energy import GpuMeter, PhaseMeter, await_exclusive, measure_idle
from .forcing import GenResult, Thinking, TokenSpec, answer, check_wait, cut, derive_seed, think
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
    from .engine import (VLLMEngine, check_thinking_open, load_tokenizer, prompt_ids, prompt_text,
                         token_spec)

    # Checks of tokenizer and prompts come first: if one fails, no meta.json is left behind
    # whose hash would then reject the corrected configuration.
    tok = load_tokenizer(model)
    tk = token_spec(tok, cfg, model)
    check_thinking_open(tok, cfg, model)
    texts = {it.sample_id: prompt_text(tok, cfg, model, it.question) for it in order}
    prompts = {sid: prompt_ids(tok, text) for sid, text in texts.items()}
    _check_context(cfg, tk, prompts)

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
    meta.ensure("tokenizer", {**asdict(tk), "prompt_example": texts[order[0].sample_id]})

    log.info("[%s] Leerlauf vor dem Laden", model.name)
    meta.set_idle("deep", await measure_idle(meter, cfg.energy))
    engine = VLLMEngine(cfg, model)
    try:
        await engine.warmup(prompts[order[0].sample_id])
        if cfg.thinking.budgets and cfg.thinking.forcing == "wait":
            await check_wait(engine, prompts[order[0].sample_id], tk)
        log.info("[%s] Leerlauf mit geladenem Modell", model.name)
        meta.set_idle("loaded_start", await measure_idle(meter, cfg.energy))
        datasets = [d.name for d in cfg.datasets]
        runs = cfg.runs()
        if cfg.thinking.sweep:          # all budgets from one trace per question; only the natural run is left
            await run_sweep(cfg, model, engine, meter, tok, tk, prompts, order, model_dir)
            runs = [b for b in runs if b is None]
        for budget in runs:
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
    """One measurement window of a real run: all thinking phases, then all answer phases."""
    thoughts, think_row = await _think_phase(cfg, model, engine, meter, tk, prompts, chunk, budget, window_id)
    answers, answer_row = await _answer_phase(cfg, engine, meter, tk, prompts, chunk, thoughts, budget, window_id)
    records = [_record(cfg, model, tok, it, len(prompts[it.sample_id]), budget, thoughts[i],
                       answers.get(i), think_row, answer_row)
               for i, it in enumerate(chunk)]
    store.commit_window(model_dir, cfg.run.seed, [think_row, answer_row], records)
    acc = sum(r["correct"] for r in records) / len(records)
    log.info("[%s] %s: %d Aufgaben | Acc %.3f | %.1f + %.1f s | %.0f J/1k Token (Denken, stationär=%s)",
             model.name, window_id, len(chunk), acc, think_row["duration_s"], answer_row["duration_s"],
             1e3 * think_row["j_per_token"], think_row["steady"])


async def run_sweep(cfg: Config, model: ModelCfg, engine, meter, tok, tk: TokenSpec,
                    prompts: dict[str, list[int]], order: list[data.Item], model_dir) -> None:
    """Think once per question up to the largest budget, then answer at every budget from that trace.

    Stage 1 stores the traces as token IDs. Stage 2 takes, per budget, the first n tokens of each
    trace and runs only the answer phase. Both stages skip what is already on disk, so an interrupted
    run continues where it stopped and never thinks twice about a question.
    """
    datasets = [d.name for d in cfg.datasets]
    top = cfg.thinking.budgets[-1]
    traces = store.read_traces(model_dir, datasets, top)

    todo = [it for it in order if it.sample_id not in traces]
    k = store.next_window_index(model_dir, top)
    for chunk in data.split_even(todo, cfg.energy.window_size):
        window_id = f"{store.window_tag(top)}-w{k:03d}"
        thoughts, think_row = await _think_phase(cfg, model, engine, meter, tk, prompts, chunk, top, window_id)
        store.append_traces(model_dir, [_trace(cfg, model, tok, it, th, think_row) for it, th in zip(chunk, thoughts)])
        store.commit_window(model_dir, cfg.run.seed, [think_row], [])
        traces.update({it.sample_id: (array("i", th.tokens), th.stop_reason) for it, th in zip(chunk, thoughts)})
        log.info("[%s] %s: %d Traces bis %d Tokens | %.1f s | %.0f J/1k Token (stationär=%s)",
                 model.name, window_id, len(chunk), top, think_row["duration_s"],
                 1e3 * think_row["j_per_token"], think_row["steady"])
        k += 1

    for budget in cfg.thinking.budgets:
        done = store.done_ids(model_dir, datasets, budget, cfg.run.seed)
        todo = [it for it in order if it.sample_id not in done]
        k = store.next_window_index(model_dir, budget)
        for chunk in data.split_even(todo, cfg.energy.window_size):
            window_id = f"{store.window_tag(budget)}-w{k:03d}"
            thoughts = [cut(*traces[it.sample_id], budget, tk) for it in chunk]
            answers, answer_row = await _answer_phase(cfg, engine, meter, tk, prompts, chunk, thoughts,
                                                      budget, window_id)
            records = [_record(cfg, model, tok, it, len(prompts[it.sample_id]), budget, thoughts[i],
                               answers.get(i), None, answer_row)
                       for i, it in enumerate(chunk)]
            store.commit_window(model_dir, cfg.run.seed, [answer_row], records)
            acc = sum(r["correct"] for r in records) / len(records)
            log.info("[%s] %s: %d Antworten aus den Traces | Acc %.3f | %.1f s",
                     model.name, window_id, len(chunk), acc, answer_row["duration_s"])
            k += 1


async def _think_phase(cfg: Config, model: ModelCfg, engine, meter, tk: TokenSpec, prompts: dict[str, list[int]],
                       chunk: list[data.Item], budget: int | None, window_id: str) -> tuple[list[Thinking], dict]:
    phase = PhaseMeter(meter, cfg.engine.max_num_seqs, len(chunk))
    p0 = engine.preemptions()

    async def think_one(it: data.Item) -> Thinking:
        async with phase.slot() as count:
            return await think(engine, prompts[it.sample_id], budget, tk, cfg.thinking, model,
                               lambda r: derive_seed(cfg.run.seed, it.sample_id, r), count)

    thoughts = await _gather(think_one(it) for it in chunk)
    return thoughts, phase.finish(window_id, "think", budget, _delta(p0, engine.preemptions()))


async def _answer_phase(cfg: Config, engine, meter, tk: TokenSpec, prompts: dict[str, list[int]],
                        chunk: list[data.Item], thoughts: list[Thinking], budget: int | None,
                        window_id: str) -> tuple[dict[int, GenResult], dict]:
    """Answers by position in the chunk; a thinking phase that broke off gets none."""
    live = [i for i, th in enumerate(thoughts) if th.stop_reason != "invalid_token"]
    phase = PhaseMeter(meter, cfg.engine.max_num_seqs, len(live))
    p0 = engine.preemptions()

    async def answer_one(i: int) -> GenResult:
        async with phase.slot() as count:
            return await answer(engine, prompts[chunk[i].sample_id], thoughts[i].tokens, tk,
                                cfg.answer.max_tokens, count)

    answers = dict(zip(live, await _gather(answer_one(i) for i in live)))
    return answers, phase.finish(window_id, "answer", budget, _delta(p0, engine.preemptions()))


def _trace(cfg: Config, model: ModelCfg, tok, it: data.Item, th: Thinking, think_row: dict) -> dict:
    return {
        "sample_id": it.sample_id, "idx": it.idx, "dataset": it.dataset, "level": it.level,
        "model": model.hf_id, "budget": think_row["budget"],
        "seed": derive_seed(cfg.run.seed, it.sample_id, 1),
        "stop_reason": th.stop_reason, "n_waits": th.n_waits,
        "window_id": think_row["window_id"], "timestamp_utc": think_row["t_start_utc"],
        "tokens": th.tokens,
        "thinking": tok.decode(th.tokens, skip_special_tokens=False) if cfg.run.store_text else None,
    }


def _record(cfg: Config, model: ModelCfg, tok, it: data.Item, prompt_len: int, budget: int | None,
            th: Thinking, ans: GenResult | None, think_row: dict | None, answer_row: dict) -> dict:
    """think_row=None: the thinking phase is the head of a stored trace (sweep). Such a record carries
    no energy, because no thinking phase of this budget was measured, and no thinking text, because the
    trace file holds it once."""
    ans_ids = ans.token_ids if ans else []
    answer_text = tok.decode(ans_ids, skip_special_tokens=True)
    response = cfg.answer.trigger + answer_text
    measured = think_row is not None
    e_think = think_row["j_per_token"] * len(th.tokens) / J_PER_KWH if measured else None
    e_answer = answer_row["j_per_token"] * len(ans_ids) / J_PER_KWH
    window = think_row if measured else answer_row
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
        "energy_kwh": e_think + e_answer if measured else None,
        "energy_thinking_kwh": e_think,
        "window_id": window["window_id"],
        "timestamp_utc": window["t_start_utc"],
        "thinking": tok.decode(th.tokens, skip_special_tokens=False) if keep and measured else None,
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
