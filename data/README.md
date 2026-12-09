# Problems and instances

Each problem folder holds two files:

| File | Content |
|---|---|
| `model.py` | The baseline CPMpy model. `build_model(data)` returns the model and a function that extracts the solution. Its docstring describes the problem and the data format, and is part of the prompt. |
| `instance_parser.py` | Converts an Essence instance file (`.param`) into the data that `build_model` takes. |

The instances are not part of this repository. They come from
[EssenceCatalog](https://github.com/conjure-cp/EssenceCatalog), where they were
generated with AutoIG for earlier work on streamlining (references in
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)).

## Getting the instances of the paper

```bash
git clone https://github.com/conjure-cp/EssenceCatalog
git -C EssenceCatalog checkout 5ae9e5a6844682eed674cf5cc4aecafe236cb21e
python data/prepare_instances.py EssenceCatalog
```

`instances.csv` lists the 256 instances of the paper: 8 training, 8 validation
and 16 test instances per problem, with the SHA-256 hash of every file. The
script reads these files from the checkout, checks the hashes, parses the files
and writes `data/<problem>/cpmpy_instances_ortools.json`. The experiment specs
then run as they are.

| Problem | EssenceCatalog folder (in `problems/`) | Pool | Solved in 1 to 300 s | Baseline time of the selected instances (s) |
|---|---|---:|---:|---:|
| Car sequencing | `csplib-prob001-CarSequencing/params/generated` | 1000 | 435 | 1.0 to 21.4 |
| Vessel loading | `csplib-prob008-VesselLoading/params` | 1000 | 40 | 1.0 to 16.8 |
| Social golfers | `csplib-prob010-SocialGolfers/params` | 980 | 964 | 1.5 to 254.2 |
| Balanced incomplete block design | `csplib-prob028-BIBD/params` | 558 | 534 | 3.6 to 222.1 |
| Balanced academic curriculum | `csplib-prob030-BACP/params` | 430 | 80 | 1.0 to 146.5 |
| Fixed-length error-correcting codes | `csplib-prob036-FLECC/params/generated` | 1000 | 1000 | 6.3 to 109.6 |
| Covering array | `csplib-prob045-CoveringArray/params` | 1000 | 828 | 1.0 to 29.1 |
| Tail assignment | `csplib-prob115-TailAssignment/params` | 1000 | 60 | 1.0 to 2.6 |

## How the instances were selected

1. **Pool.** We solved the instances of a problem with the baseline model in
   file-name order (OR-Tools CP-SAT, one thread, seed 42, time limit 300 s) and
   kept those the baseline solved, until 1000 were kept or 24 hours had passed.
   The column "Pool" gives the number kept.
2. **Split.** The instances with a solve time between 1 and 300 seconds were
   sorted by solve time and cut into eight bins of equal size. From each bin we
   sampled one training, one validation and two test instances (seed 42).

The result is `instances.csv`. The search reads the same split from
`reformulation/instance_splits/aaai27_runtime_stratified_seed42.json`.

To repeat the selection on another machine:

```bash
python data/measure_pool.py csplib-prob008-vessel-loading EssenceCatalog/problems/csplib-prob008-VesselLoading/params
python -m reformulation.make_split my_split.json
```

The first command is run once per problem and replaces the instance file of
that problem by the measured pool. The second draws a split from the eight
pools. Solve times depend on the machine, so this gives a different split than
the one of the paper. To use it, set `selection.split_manifest_path` in a spec
to the new file.

Every search run measures the baseline again on its own machine and uses those
times. The times in `instances.csv` only determined which instances were
selected.
