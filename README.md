# LLM-Guided Evolutionary Search for Constraint Model Reformulation

Code and results of the paper

> Kostis Michailidis, Dimos Tsouros, Nguyen Dang and Tias Guns.
> *LLM-Guided Evolutionary Search for Constraint Model Reformulation to Improve Solver Efficiency.*
> AAAI 2027. Extended version: [arXiv:2607.28268](https://arxiv.org/abs/2607.28268).

The search starts from a correct [CPMpy](https://github.com/CPMpy/cpmpy) model of
a problem and asks an LLM for reformulations that solve the same instances
faster. Every proposed model is solved on a set of training instances with
OR-Tools CP-SAT, its solutions are checked against the original model, and the
measured runtimes go back into the next prompt. A search strategy decides which
earlier attempts the prompt shows. The paper compares ten strategies on eight
CSPLib problems, and compares them with StreamLLM.

## Contents

| Folder | Content |
|---|---|
| `reformulation/` | The search: strategies, prompts, evaluation of a proposed model, and the launcher of the experiments. |
| `streamllm_baseline/` | A CPMpy implementation of the StreamLLM search, used as a baseline. |
| `data/` | The eight baseline models, the list of instances, and the scripts that fetch and select them ([details](data/README.md)). |
| `results/` | One row per run of the paper, and the model each run returned ([details](results/README.md)). |
| `analysis/` | Scripts that build the tables and figures of the paper from `results/`. |
| `tests/` | Unit tests. |

## Installation

The experiments ran with Python 3.12 on Ubuntu 22.04.

```bash
git clone https://github.com/ML-KULeuven/CP-reform
cd CP-reform
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests
```

The tests need no API key and no instances, and take less than a minute.

## Tables and figures of the paper

```bash
python analysis/make_tables.py
python analysis/make_figures.py
```

Both scripts read `results/` and write to `analysis/out/`. They make no LLM
call and solve nothing. The speedup of a run, the treatment of timeouts and the
confidence intervals are defined in [results/README.md](results/README.md).

## Running the search

1. Get the instances (they are not part of this repository):

   ```bash
   git clone https://github.com/conjure-cp/EssenceCatalog
   git -C EssenceCatalog checkout 5ae9e5a6844682eed674cf5cc4aecafe236cb21e
   python data/prepare_instances.py EssenceCatalog
   ```

2. Copy `.env.example` to `.env` and add the API key of the LLM provider.

3. Launch an experiment. A spec file lists the problems, the strategies, the
   number of repetitions, the LLM and the evaluation settings. The launcher
   writes one configuration per run and executes the runs in parallel.

   ```bash
   python -m reformulation.launch --spec reformulation/experiment_specs/deepseek_v4_flash.json
   ```

   `deepseek_v4_flash.json` holds the main experiment: 8 problems, 10
   strategies and 3 repetitions, 240 runs of 100 iterations. The specs
   `claude_haiku_5_5.json` and `gpt_6_luna.json` run Sampling, PDR and EoH
   with feedback with the two other LLMs. Add `--smoke` to run a short version
   of a spec instead (one problem, three iterations per strategy) and check
   that the setup works. `--max_parallel` sets the number of runs executed at
   the same time.

Each run writes its prompts, LLM answers, proposed models and evaluations to
`reformulation/logs/<experiment>/<problem>/<strategy>/run_0N/`. Launching a
spec again skips the runs that completed.
`python analysis/extract_from_logs.py reformulation/logs` turns the logs of all
experiments into the files of `results/`.

The search and the StreamLLM baseline execute Python code written by an LLM,
without a sandbox. Run them on a machine or in a container that holds nothing
you need to protect.

A full rerun is expensive. The 240 DeepSeek runs took 1,640 hours of wall-clock
time in total (median 5.0 hours per run) and cost USD 32.57 in API calls at the
prices of July 2026. LLM answers are not deterministic and solve times depend
on the machine, so a rerun gives different models and different speedups.
Compare runtimes only between runs on the same machine.

## StreamLLM baseline

```bash
python -m streamllm_baseline.launch --spec streamllm_baseline/experiment_specs/deepseek_v4_flash.json
python -m streamllm_baseline.single_model_selection \
    --source-dir reformulation/logs/dsv4flash_aaai27_streamllm_all8_3runs \
    --output-dir reformulation/logs/dsv4flash_aaai27_streamllm_single_model_selection
```

The first command runs the StreamLLM search: 20 LLM calls that each propose 5
streamlining constraints. The second selects one streamlined model per run on
the validation instances and solves the test instances with it. This is the
StreamLLM-single row of the paper.

## Where the method is in the code

| Paper | Code |
|---|---|
| Algorithm 1, the search loop | `reformulation/search.py` |
| Search strategies: Sampling, Last-k, Top-k, Hybrid, Full-history, PDR, PDR warm-start, EoH, EoH with feedback | `reformulation/strategies.py` |
| The ten configurations of the experiments | `STRATEGY_SPECS` in `reformulation/generate_matrix.py` |
| Prompt | `reformulation/prompting.py` |
| Evaluation of a model on a set of instances, time caps | `reformulation/evaluation.py`, `reformulation/baseline.py` |
| Solution validity (Definition 1) | `reformulation/semantic_check.py` |
| Selection on validation, test evaluation | `reformulation/model_selection.py` |
| Instance split | `reformulation/selection.py`, `reformulation/make_split.py` |
| StreamLLM search and StreamLLM-single | `streamllm_baseline/run.py`, `streamllm_baseline/single_model_selection.py` |

The names of four strategies differ between the code and the paper: `walk` is
Last-k, `elitist` is Top-k, `walk+elitist` is Hybrid, and the runs of Top-5 are
stored as `elitist_x5`.

## Citation

```bibtex
@inproceedings{michailidis2027llmguided,
  title     = {{LLM}-Guided Evolutionary Search for Constraint Model Reformulation to Improve Solver Efficiency},
  author    = {Michailidis, Kostis and Tsouros, Dimos and Dang, Nguyen and Guns, Tias},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Licence

The code is released under the Apache License 2.0. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the sources of the
problems, the instances and the StreamLLM prompt.
