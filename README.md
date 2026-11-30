# Carbon-Aware Reasoning Budgets (CARBS)



A reasoning model answers more accurately when it may think longer, but every thinking token costs
energy. This system chooses the reasoning budget of each request from two inputs: the difficulty
level of the request and the carbon intensity (CI) of the electricity grid in the current hour. It
measures accuracy and GPU energy per question and budget, builds a policy (one budget per
difficulty level and CI bucket) and evaluates that policy on held-out questions with the CI of a
later year.

## Pipeline

Everything starts from one entry point:

```
python main.py <command> [arguments]
python main.py <command> --help
```

| Command | What it does | Writes to |
|---|---|---|
| `infgen` | Measures accuracy and GPU energy for every question at every budget. Runs the model with vLLM and holds it to the budget: it inserts ` Wait` if the model stops early and ends the thinking phase at the budget. Energy comes from the energy counter of the GPU. | `runs/<name>/` |
| `firstbox` | Judges every answer by its first box only. | `first_box.jsonl` in each model folder |
| `polgen` | Builds all policies along λ from the training questions and the CI of the policy year. | `outputs/policies/<grid>/` |
| `eval` | Evaluates the policies on the test questions with the CI of the evaluation year. | `outputs/evaluation/<grid>/` |
| `variants` | Compares the full system with a fixed budget, difficulty-only and carbon-only. | `outputs/variants/<grid>/` |
| `plots <name>` | Draws the figures and tables of the thesis. `python main.py plots` lists the names. | see each script's `--help` |
| `infserv` | Online service: reads a policy and the current CI, picks the budget and lets the model answer. | `outputs/online/` |

## Setup

Python 3.11 or newer.

```
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Linux
python -m pip install -r requirements.txt
```

`polgen`, `eval`, `variants`, `plots`, `firstbox` and the tests run on any machine. `infgen` and
`infserv` load a model and read the energy counter of the GPU, so they need Linux with an NVIDIA
GPU. `requirements.txt` installs their packages only on Linux.

`infserv` with live CI needs an Electricity Maps API token. Copy `.env.example` to `.env` and enter
the token there.

## Carbon intensity data
 
The CI files are not part of this repository. They come from Electricity Maps
(https://portal.electricitymaps.com/datasets): access and reuse follow their terms.
 
Download the hourly CSV of each zone and year and save it under this name:
 
```
data/ci/<ZONE>-<YEAR>-hourly.csv          for example data/ci/DE-2024-hourly.csv
```
 
The thesis uses the zones DE, PL and FR, with 2024 as the policy year and 2025 as the evaluation
year. That makes six files.
 
Keep the columns of the Electricity Maps export. The code reads `Datetime (UTC)`, `Zone name`,
`Zone id`, `Data estimated` and the carbon intensity column of the metric set in the config
(`direct`).
 
Without these files `polgen`, `eval` and `variants` cannot run. The results in `outputs/` are
complete without them. Each policy records the checksum of the CI file it was built from
(`provenance.carbon.sha256`). With a different version of a file, `polgen` refuses to write into
the existing folder. You have to set another `output_dir` in that case.

## Reproducing the results

The measurement data of the thesis is in `data/results`. From it, the results follow in three
steps. Each config stands for one grid.

```
python main.py polgen   configs/polgen/DE.toml
python main.py eval     configs/eval/DE.toml
python main.py variants configs/variants/DE.toml
python main.py plots main_result
```

`--model r1-distill-qwen-7b` limits a run to one model. Relative paths in a config are resolved
from the folder of the config file.

`polgen` stops if its output folder already holds policies that were built from a different
config, different measurement data or a different CI file. `eval` and `variants` stop if the
policies do not match the questions, the measurement or the grid they are given.

## Measuring again

On a Linux machine with an NVIDIA GPU that no other process uses:

```
python main.py infgen configs/infgen/test.toml              # short trial run
python main.py infgen configs/infgen/main.toml              # all models, all budgets
python main.py infgen configs/infgen/main.toml --diagnose   # coverage and anomalies of existing runs
python main.py firstbox runs/main
```

An interrupted run continues with the same call. The settings that affect the measurement must
not change in between; `infgen` checks this with a hash in `meta.json`.

`firstbox` overwrites `first_box.jsonl`. Point it at `data/results` only if you want to judge the
measurement data of the thesis again.

## Data

| | |
|---|---|
| Models | DeepSeek-R1-Distill-Qwen-1.5B, DeepSeek-R1-Distill-Qwen-7B, DeepSeek-R1-Distill-Llama-8B |
| Questions | 660: the first 100 of the GSM8K test split, MATH-500, AIME 2024 I and II, AIME 2025 |
| Difficulty levels | 0 = GSM8K, 1 to 5 = level of MATH-500, 6 = AIME |
| Split | 510 training questions, 150 test questions |
| Budgets | 128 to 16000 thinking tokens (12 budgets) and natural reasoning without a forced budget |
| Hardware | NVIDIA L4, vLLM 0.29.0 |
| CI | hourly values from Electricity Maps, direct emission factors; policy year 2024, evaluation year 2025 |

Qwen-1.5B was measured with 16 parallel requests, the two larger models with 8. Absolute energy
values are therefore not comparable between the models.

## Layout

```
main.py               entry point
cab/                  the package
  loader/             reads measurement data and CI series, builds the CI buckets
  infgen/             inference generator, first-box judgment
  polgen/             policy generator
  peval/              evaluation
  pvar/               variants
  infserv/            online service
  plots/              figures and tables
configs/<command>/    one config per run
data/ci/              hourly CI per zone and year: <ZONE>-<YEAR>-hourly.csv
data/results/         measurement data: items.jsonl and one folder per model
outputs/              policies, evaluation, variants, online
tests/
```

## Output files

Each of the three steps writes one folder per model and weighting, for example
`outputs/policies/DE/r1-distill-qwen-7b/level/`.

| Step | File | Content |
|---|---|---|
| `polgen` | `peak.json` | the most accurate policy (λ = 0) |
| | `policy.json` | the policy at the permissible loss set as `tolerance`; `infserv` reads this file |
| | `sens_<τ>.json` | the policies at the further values in `sensitivity` |
| | `path.csv` | all policies along λ with accuracy, emissions, energy and mean budget |
| | `tables.csv` | the budget of every cell in every policy |
| | `frontier.csv` | accuracy and energy per level and budget, with the Pareto front and its upper concave hull |
| `eval` | `front.csv` | every policy on training and test questions |
| | `points.csv` | operating points and reference points (natural reasoning, oracle, each single budget) with 95% intervals |
| | `front.png` | accuracy over emissions on the test questions |
| `variants` | `variants_front.csv` | every policy of every variant |
| | `variants_points.csv` | operating points of every variant |
| | `variants_edges.csv` | what each input adds: pairs of variants that differ in one input |
| | `variants.png` | the four fronts with their operating points |

## Tests

```
python -m pytest -q
```

The tests need no GPU.