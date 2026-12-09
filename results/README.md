# Results

Outcomes of every run reported in the paper. `analysis/make_tables.py` and
`analysis/make_figures.py` read only this folder. `analysis/extract_from_logs.py`
builds it from the raw run logs.

| File | Rows | Content |
| --- | --- | --- |
| `runs.csv` | 384 | One search run per row: 240 with DeepSeek V4 Flash (8 problems, 10 strategies, 3 repetitions), 72 each with Claude Haiku 5.5 and GPT-6 Luna (8 problems, 3 strategies, 3 repetitions). |
| `streamllm_runs.csv` | 72 | One StreamLLM-single run per row: 8 problems, 3 repetitions, 3 LLMs. |
| `train_incumbents.csv` | 1854 | The training incumbents of every search run, for the incumbent curve. |
| `portfolio_diagnostic.csv` | 48 | Portfolio reconstruction for StreamLLM and PDR (DeepSeek V4 Flash). |
| `selected_models/` | 278 files | The model each search run returned, as `<llm>/<problem>/<strategy>/run_0N.py`. A run that returned the baseline has no file. |

## Names

`llm` holds the model identifier sent to the provider: `deepseek-v4-flash`,
`claude-haiku-5-5`, `gpt-6-luna`. `problem` is the folder name in `data/`.
`run` is the repetition, 1 to 3. `strategy` uses the names of the search code:

| `strategy` | Paper |
| --- | --- |
| `sampling` | Sampling |
| `walk` | Last-1 |
| `elitist` | Top-1 |
| `elitist_x5` | Top-5 |
| `walk+elitist` | Hybrid |
| `full_history` | Full-history |
| `pdr` | PDR |
| `pdr_warmstart` | PDR warm-start |
| `eoh` | EoH |
| `eoh_feedback` | EoH + feedback |

## Metrics

All times are in seconds and cover only the solver's solve call. A total is the
sum over the instances of a set. The time limit is 300 s per instance.

**Speedup.** A search run returns the model with the lowest total validation
time among its training incumbents and the baseline. Its `speedup` is the
baseline test total divided by the test total of the returned model, both
measured in the same run.

- A returned baseline scores 1.0.
- A test instance that times out counts 600 s, twice the limit (PAR2), in the
  model's test total (`test_status = timeout_instance`).
- A returned model that gives a wrong answer or fails on a test instance scores
  0.5 (`test_status = invalid_semantic`, one run).

**StreamLLM-single.** The same ratio, except that a selected model that does
not solve every test instance correctly within the limit scores 0.5 and its
test total is left blank. This applies to 10 of the 72 runs, each with at least
one test timeout.

**Aggregation.** A problem cell is the geometric mean (GM) of the speedups of
its three repetitions. "All" is the GM over all runs of a strategy or method.
The 95% intervals resample the eight problems with replacement 10,000 times,
keep all runs of a drawn problem, and take the 2.5th and 97.5th percentiles of
the resampled GMs.

**Instances.** The split is 8 training, 8 validation and 16 test instances per
problem. A run drops an instance when its baseline times out on it or when
checking its answer takes more than 60 s, so 104 runs use fewer training or
test instances. The instance counts are in `runs.csv`.

## Columns

### `runs.csv`

| Column | Meaning |
| --- | --- |
| `llm`, `problem`, `strategy`, `run` | Identify the run. |
| `selected_iteration` | Iteration (1 to 100) that proposed the returned model; 0 when the baseline is returned. |
| `returned_baseline` | True when validation selected the baseline. |
| `test_status` | `baseline`, `valid`, `timeout_instance` or `invalid_semantic` (see Metrics). |
| `train_instances`, `val_instances`, `test_instances` | Instances the run used. |
| `baseline_train_s`, `baseline_test_s` | Baseline total on the training and test instances. |
| `selected_test_s` | Test total of the returned model, PAR2 included. Blank for the one run with a wrong answer. |
| `speedup` | Test speedup of the returned model. |
| `speedup_train_selected` | Test speedup when the run returns its last training incumbent without validation; 1.0 when it has no incumbent. |
| `valid_proposals` | Proposals out of 100 that solved every training instance correctly within the time limits. |
| `cached_input_tokens`, `uncached_input_tokens`, `output_tokens`, `reasoning_tokens` | Token counts reported by the provider, summed over the run. |
| `llm_cost_usd` | API cost of the run. |
| `wall_clock_s` | Time from the start to the end of the run. |
| `llm_s` | Sum of the LLM response times. |
| `train_solve_s` | Sum of the training totals of all candidates. A candidate that fails adds nothing. |

### `streamllm_runs.csv`

| Column | Meaning |
| --- | --- |
| `llm`, `problem`, `run` | Identify the run. |
| `returned_baseline` | True when validation selected the baseline. |
| `test_instances` | Test instances the run used. |
| `test_timeouts` | Test instances on which the selected model timed out. |
| `baseline_test_s` | Baseline test total. |
| `selected_test_s` | Test total of the selected model. Blank when `test_timeouts` is above 0. |
| `speedup` | Test speedup of the selected model. |
| `streamliner` | The constraint the selected model adds to the baseline. Empty when the baseline is returned. |

### `train_incumbents.csv`

A candidate becomes the training incumbent when it solves every training
instance correctly and its training total is below that of every earlier
candidate of the run.

| Column | Meaning |
| --- | --- |
| `llm`, `problem`, `strategy`, `run` | Identify the run. |
| `iteration` | Iteration at which the candidate became the incumbent. |
| `train_total_s` | Its total on the training instances. |

### `portfolio_diagnostic.csv`

| Column | Meaning |
| --- | --- |
| `method` | `streamllm_portfolio`: the three streamliners StreamLLM selects on training, raced with the baseline. `pdr_with_baseline`: the model a PDR run returned, raced with the baseline. |
| `problem`, `run` | Identify the run. |
| `baseline_test_s` | Baseline test total. |
| `portfolio_test_s` | Sum over the test instances of the fastest member's time. For PDR, the baseline time is used on an instance where the model returns no valid solution. |
| `speedup` | `baseline_test_s / portfolio_test_s`. |

The portfolio times are computed from runtimes measured separately for each
member. They leave out process startup and contention between members.
