"""Stand-ins for tokenizer, engine and GPU meter: the inference generator without model and GPU."""
import asyncio
from pathlib import Path
from string import Template

from cab.infgen.forcing import GenResult

THINK_END, EOS, WAIT = 1, 2, 3
SPECIALS = {"</think>": THINK_END, "<eos>": EOS, " Wait": WAIT}
OFFSET = 10         # an ordinary character becomes the token OFFSET + code point

SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}

CONFIG = Template(r'''
[run]
schema_version = $schema_version
output_dir     = "$output_dir"
seed           = 42
store_text     = true

[engine]
dtype                  = "bfloat16"
max_model_len          = 2000
max_num_seqs           = 2
gpu_memory_utilization = 0.9
tensor_parallel_size   = 1
enable_prefix_caching  = true
batch_invariant        = false

[prompt]
system      = "You are a math problem solver. Think step-by-step."
think_start = "<think>\n"

[thinking]
budgets     = $budgets
natural     = $natural
natural_cap = 64
wait        = " Wait"
think_end   = "</think>"
max_rounds  = 5
$thinking_extra

[answer]
trigger    = "\n\nSo the final answer is \\boxed{"
max_tokens = 16

[split]
test_fraction = 0.2
seed          = 42

[energy]
gpu_indices      = [0]
window_size      = 8
idle_seconds     = 0.01
stable_band_w    = 3.0
stable_seconds   = 0.0
stable_timeout_s = 0.05

[[models]]
name                 = "m-small"
hf_id                = "org/m-small"
revision             = "abc123"
chat_template_kwargs = $chat_template_kwargs
$sampling

[[datasets]]
name           = "toy"
hf_path        = "org/toy"
hf_config      = ""
hf_split       = "test"
revision       = "main"
n_items        = 4
id_field       = ""
id_prefix      = ""
question_field = "question"
answer_field   = "answer"
gold_format    = "plain"
level          = 0
split          = "train"
''')


def _toml(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return f'"{value}"' if isinstance(value, str) else repr(value)


def write_config(path, *, schema_version=2, output_dir="runs/fake", budgets="[]", natural=True, thinking_extra="",
                 chat_template_kwargs="{ enable_thinking = true }", sampling=None, **values) -> Path:
    """Write a small generator config. Keyword arguments beyond the named ones replace sampling values;
    `sampling` replaces the four sampling lines of the model as a whole."""
    if sampling is None:
        sampling = "\n".join(f"{key} = {_toml(value)}" for key, value in (SAMPLING | values).items())
    path = Path(path)
    path.write_text(CONFIG.substitute(
        schema_version=schema_version, output_dir=Path(output_dir).as_posix(), budgets=budgets,
        natural=_toml(natural), thinking_extra=thinking_extra, chat_template_kwargs=chat_template_kwargs,
        sampling=sampling,
    ), encoding="utf-8")
    return path


class FakeTokenizer:
    """Character tokenizer with a few special tokens and a chat template.

    Like the small Qwen3.5 models, the template leaves the thinking block open only if
    enable_thinking is passed; otherwise it closes the block by itself. With style "bare" the
    template opens no thinking block at all.
    """
    eos_token_id = EOS
    bos_token_id = None

    def __init__(self, style="prefilled", specials=None):
        self.style = style
        self.specials = dict(SPECIALS if specials is None else specials)
        self.template_kwargs = []          # what the generator passed to the chat template

    def __len__(self):
        return OFFSET + 128

    def encode(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            for special, token in self.specials.items():
                if text.startswith(special, i):
                    ids.append(token)
                    i += len(special)
                    break
            else:
                ids.append(OFFSET + ord(text[i]))
                i += 1
        return ids

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self.encode(text)}

    def decode(self, ids, skip_special_tokens=False):
        names = {token: special for special, token in self.specials.items()}
        return "".join("" if skip_special_tokens and t in names else names.get(t) or chr(t - OFFSET)
                       for t in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        self.template_kwargs.append(kwargs)
        text = "".join(f"<|{m['role']}|>{m['content']}\n" for m in messages)
        if not add_generation_prompt:
            return text
        if self.style == "bare":
            return text + "<|assistant|>"
        return text + "<|assistant|>" + ("<think>\n" if kwargs.get("enable_thinking") else "<think>\n\n</think>\n\n")


class FakeEngine:
    """Answers every request from a script and records what it was asked.

    Without a script the model wants to write `thinking` and then end the thinking phase, or, if
    asked greedily, `reply` and then EOS. Stop tokens, max_tokens and the wait token are applied as
    vLLM does with the wait processor: a stop token ends the request, unless a wait token is set –
    then the wait token is written in its place and the model starts over.
    A script is a function (prompt_ids, GenParams) -> GenResult.
    """

    def __init__(self, tok, thinking="2+2=4", reply="4}", script=None):
        self.tok, self.thinking, self.reply = tok, thinking, reply
        self.script = script or self._default
        self.calls = []                    # (prompt_ids, GenParams) in the order of the requests
        self.warmed = self.closed = False

    def _default(self, prompt_ids, params) -> GenResult:
        greedy = params.temperature == 0                    # answer phase
        wanted = [*self.tok.encode(self.reply if greedy else self.thinking), EOS if greedy else THINK_END]
        out = []
        while True:
            for i, token in enumerate(wanted):
                if len(out) == params.max_tokens:
                    return GenResult(out, "length", None)
                if token not in params.stop_ids and i < len(wanted) - 1:
                    out.append(token)
                    continue
                if params.wait_id is None:
                    return GenResult(out, "stop", token)
                out.append(params.wait_id)
                break

    async def generate(self, prompt_ids, params, on_tokens) -> GenResult:
        self.calls.append((list(prompt_ids), params))
        await asyncio.sleep(0)
        result = self.script(prompt_ids, params)
        on_tokens(len(result.token_ids))
        return result

    async def warmup(self, prompt_ids, n=4) -> None:
        self.warmed = True

    def preemptions(self):
        return 0

    def shutdown(self) -> None:
        self.closed = True


class FakeMeter:
    """GPU meter whose energy counter advances by one joule per reading."""

    def __init__(self):
        self.joules = 0.0

    def energy_j(self) -> float:
        self.joules += 1.0
        return self.joules

    def power_w(self) -> float:
        return 10.0

    def busy_pids(self) -> list:
        return []

    def describe(self) -> dict:
        return {"nvidia_driver": "none", "cuda_driver": "none", "gpus": []}

    def close(self) -> None:
        pass
