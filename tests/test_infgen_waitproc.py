"""The wait processor: what it does to the logits of a batch, and how vLLM loads and asks it.

Skipped where vLLM is missing. Everything runs on the CPU and without a model: the processor gets
logits and the slot of each row, as the sampler of vLLM hands them over. Inside a running engine it
is covered by the self-test at the start of every run (forcing.check_wait), not here.
"""
import dataclasses
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")
np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from cab.infgen.engine import WAIT_PROCESSOR, sampling_kwargs                       # noqa: E402
from cab.infgen.forcing import WAIT_ARG, GenParams                                  # noqa: E402
from cab.infgen.waitproc import MAX_STOPS, WaitProcessor, wait_args                 # noqa: E402

VOCAB = 40
WAIT, END, EOS = 7, 3, 5        # token IDs of the wait cue, of </think> and of EOS in this toy vocabulary


def processor(slots=4) -> WaitProcessor:
    states = SimpleNamespace(device=torch.device("cpu"), max_num_reqs=slots, vocab_size=VOCAB)
    return WaitProcessor(None, states)


def request(temperature=1.0, stops=(END, EOS), wait=WAIT):
    """A request as the generator sends it; wait=None: without wait insertion (natural run, answer phase)."""
    from vllm import SamplingParams
    return SamplingParams(**sampling_kwargs(GenParams(64, tuple(stops), temperature, 0.95, 7, 20, 1.5, wait)))


def batch(slots):
    """The batch layout of one step: row i belongs to the request in slot slots[i]."""
    return SimpleNamespace(idx_mapping_np=np.array(sorted(set(slots))),
                           expanded_idx_mapping=torch.tensor(slots, dtype=torch.int32))


def logits_for(rows, seed=0):
    return 3 * torch.randn(rows, VOCAB, generator=torch.Generator().manual_seed(seed))


def others(*taken):
    return [t for t in range(VOCAB) if t not in taken]


# ---------------------------------------------------------------- what happens to the logits ---

@pytest.mark.parametrize("temperature", [1.0, 0.6, 1.7])
def test_the_probability_of_the_stop_tokens_moves_to_the_wait_token(temperature):
    """… at the temperature of the request, because vLLM applies the temperature after the processor."""
    proc = processor()
    assert proc.add_request(0, request(temperature)) is True
    before = logits_for(1)
    after = proc.apply(before.clone(), batch([0]))

    p, q = torch.softmax(before[0] / temperature, -1), torch.softmax(after[0] / temperature, -1)
    assert p[END] + p[EOS] > 1e-4                                       # there is something to move
    assert q[WAIT] == pytest.approx(float(p[WAIT] + p[END] + p[EOS]), rel=1e-5)
    assert q[END] == q[EOS] == 0
    rest = others(WAIT, END, EOS)
    assert torch.equal(after[0, rest], before[0, rest])                 # no other logit is touched
    assert torch.allclose(q[rest], p[rest], rtol=1e-5)                  # so no other probability changes


def test_greedy_decoding_writes_the_wait_token_where_it_would_have_stopped():
    proc = processor()
    proc.add_request(0, request(temperature=0.0))
    before = logits_for(2)
    before[0, END] = 50.0                           # row 0: the model wants to end its thinking
    before[1, 20] = 50.0                            # row 1: it wants to go on with token 20
    after = proc.apply(before.clone(), batch([0, 0]))

    assert after.argmax(-1).tolist() == [WAIT, 20]
    assert after[0, WAIT] == 50.0
    assert after[1, WAIT] == max(before[1, WAIT], before[1, END], before[1, EOS])
    assert torch.isneginf(after[:, [END, EOS]]).all()
    rest = others(WAIT, END, EOS)
    assert torch.equal(after[:, rest], before[:, rest])


def test_every_row_is_treated_as_its_own_request_asks():
    proc = processor()
    assert proc.add_request(0, request(temperature=1.0, stops=(END, EOS))) is True
    assert proc.add_request(1, request(wait=None)) is False                 # e.g. a natural run in the same batch
    assert proc.add_request(2, request(temperature=0.6, stops=(END,), wait=9)) is True
    before = logits_for(4)
    after = proc.apply(before.clone(), batch([2, 0, 1, 2]))                 # rows are reordered every step

    assert torch.equal(after[2], before[2])                                 # the request without wait insertion
    p, q = torch.softmax(before[1], -1), torch.softmax(after[1], -1)
    assert q[WAIT] == pytest.approx(float(p[WAIT] + p[END] + p[EOS]), rel=1e-5)
    for row in (0, 3):                                                      # slot 2: other wait token, one stop, T 0.6
        p, q = torch.softmax(before[row] / 0.6, -1), torch.softmax(after[row] / 0.6, -1)
        assert q[9] == pytest.approx(float(p[9] + p[END]), rel=1e-5) and q[END] == 0
        assert torch.equal(after[row, others(9, END)], before[row, others(9, END)])     # EOS and " Wait" included


@pytest.mark.parametrize("n_stops", [1, 2, MAX_STOPS])
def test_any_number_of_stop_tokens_up_to_the_limit_is_removed(n_stops):
    stops = list(range(10, 10 + n_stops))
    proc = processor()
    proc.add_request(3, request(stops=stops))
    before = logits_for(1, seed=n_stops)
    after = proc.apply(before.clone(), batch([3]))

    p, q = torch.softmax(before[0], -1), torch.softmax(after[0], -1)
    assert q[WAIT] == pytest.approx(float(p[WAIT] + p[stops].sum()), rel=1e-5)
    assert torch.isneginf(after[0, stops]).all()
    assert torch.equal(after[0, others(WAIT, *stops)], before[0, others(WAIT, *stops)])


def test_a_slot_is_set_up_again_for_every_request():
    """vLLM reuses the slots of finished requests."""
    proc = processor()
    proc.add_request(0, request(stops=(END, EOS)))
    proc.add_request(1, request(stops=(END, EOS)))                          # stays active throughout
    proc.apply(logits_for(2), batch([0, 1]))

    assert proc.add_request(0, request(wait=None)) is False                 # next request in slot 0: no wait
    before = logits_for(2, seed=1)
    after = proc.apply(before.clone(), batch([0, 1]))
    assert torch.equal(after[0], before[0])
    assert torch.isneginf(after[1, [END, EOS]]).all()

    proc.add_request(0, request(stops=(END,)))                              # and then one with a single stop token
    after = proc.apply(before.clone(), batch([0, 1]))
    assert torch.isneginf(after[0, END]) and after[0, EOS] == before[0, EOS]
    assert torch.isneginf(after[1, [END, EOS]]).all()


def test_a_batch_without_wait_requests_is_passed_through():
    proc = processor()
    proc.add_request(0, request(wait=None))
    proc.add_request(1, request(wait=None))
    before = logits_for(2)
    assert proc.apply(before, batch([0, 1])) is before

    proc.add_request(2, request())                                          # a wait request elsewhere in the engine …
    assert proc.apply(before, batch([0, 1])) is before                      # … but not in this batch


def test_stop_tokens_that_are_already_impossible_stay_harmless():
    """E.g. masked by an earlier stage: nothing is moved, and no NaN appears."""
    proc = processor()
    proc.add_request(0, request())
    before = logits_for(1)
    before[0, [END, EOS]] = float("-inf")
    after = proc.apply(before.clone(), batch([0]))
    assert after[0, WAIT] == pytest.approx(float(before[0, WAIT]), rel=1e-6)
    assert not torch.isnan(after).any()


# ------------------------------------------------------------- arguments of a request ---

def test_a_request_without_the_argument_does_not_ask_for_wait_insertion():
    assert wait_args(request(wait=None)) is None
    assert wait_args(request()) == (WAIT, [END, EOS])


@pytest.mark.parametrize("argument, message", [
    ({"wait_id": WAIT, "stop_ids": [WAIT, END]}, "darf kein Stop-Token sein"),
    ({"wait_id": WAIT, "stop_ids": []}, "Stop-Tokens erwartet"),
    ({"wait_id": WAIT, "stop_ids": list(range(10, 11 + MAX_STOPS))}, "Stop-Tokens erwartet"),
    ({"wait_id": WAIT, "stop_ids": [END, -1]}, "ganze Zahlen"),
    ({"wait_id": 7.0, "stop_ids": [END]}, "ganze Zahlen"),
    ({"wait_id": True, "stop_ids": [END]}, "ganze Zahlen"),
    ({"wait_id": WAIT}, "erwartet"),
    ([WAIT, END], "erwartet"),
])
def test_malformed_arguments_are_refused(argument, message):
    with pytest.raises(ValueError, match=message):
        wait_args(SimpleNamespace(extra_args={WAIT_ARG: argument}))
    with pytest.raises(ValueError, match=message):
        WaitProcessor.validate_params(SimpleNamespace(extra_args={WAIT_ARG: argument}))


def test_token_ids_outside_the_vocabulary_are_refused():
    proc = processor()
    with pytest.raises(ValueError, match="außerhalb des Vokabulars"):
        proc.add_request(0, request(wait=VOCAB))
    with pytest.raises(ValueError, match="außerhalb des Vokabulars"):
        proc.add_request(0, request(stops=(END, VOCAB + 3)))


# -------------------------------------------------------------------- the side of vLLM ---

def test_vllm_loads_the_processor_by_its_name_and_checks_requests_with_it():
    from vllm.exceptions import VLLMValidationError
    from vllm.v1.worker.gpu.sample.logits_processor import build_custom_logits_processors_params_validator

    validate = build_custom_logits_processors_params_validator([WAIT_PROCESSOR])
    validate(request())
    validate(request(wait=None))
    bad = request()
    bad.extra_args[WAIT_ARG]["stop_ids"] = [WAIT]
    with pytest.raises(VLLMValidationError, match="darf kein Stop-Token sein"):
        validate(bad)


def test_vllm_builds_the_processor_for_its_sampler_from_the_same_name():
    from vllm.v1.worker.gpu.sample.logits_processor import build_custom_logits_processors

    states = SimpleNamespace(device=torch.device("cpu"), max_num_reqs=4, vocab_size=VOCAB,
                             all_token_ids=None, prompt_len=None, prefill_len=None, total_len=None)
    (proc,) = build_custom_logits_processors(None, states, False, [WAIT_PROCESSOR])
    assert type(proc) is WaitProcessor and proc.vocab_size == VOCAB
    assert proc.add_request(0, request(temperature=0.0)) is True
    proc.apply_staged_writes()                                              # as the sampler calls it
    before = logits_for(1)
    before[0, END] = 50.0
    assert proc.apply(before, batch([0])).argmax(-1).tolist() == [WAIT]


def test_the_arguments_survive_the_way_from_the_frontend_to_the_model_process():
    """vLLM sends the sampling parameters of a request between its processes as msgpack."""
    import msgspec
    from vllm import SamplingParams

    received = msgspec.msgpack.decode(msgspec.msgpack.encode(request()), type=SamplingParams)
    assert wait_args(received) == (WAIT, [END, EOS])
    assert processor().add_request(0, received) is True


def test_the_processor_uses_only_what_the_interface_of_vllm_offers():
    """Written for vLLM 0.34.0; the interface is marked as subject to change."""
    from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext, LogitsProcessor, LogitsProcRequestState

    assert issubclass(WaitProcessor, LogitsProcessor)
    assert {"device", "max_num_reqs", "vocab_size"} <= {f.name for f in dataclasses.fields(LogitsProcRequestState)}
    assert {"idx_mapping_np", "expanded_idx_mapping"} <= {f.name for f in dataclasses.fields(LogitsContext)}
    for method in ("validate_params", "add_request", "apply_staged_writes", "apply"):
        assert method in vars(LogitsProcessor) and method in vars(WaitProcessor)
