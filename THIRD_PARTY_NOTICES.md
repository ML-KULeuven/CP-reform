# Third-party material

The code in this repository is released under the Apache License 2.0 (`LICENSE`),
with the two exceptions below. Python dependencies are listed in
`requirements.txt` and are installed under their own licences.

## CSPLib problems and instances

The eight problems are [CSPLib](https://www.csplib.org/) problems. The problem
descriptions in the docstrings of `data/*/model.py` are based on the CSPLib entries,
and CSPLib content is licensed under CC BY 4.0.

The instances are not redistributed here. They are read from
[EssenceCatalog](https://github.com/conjure-cp/EssenceCatalog), where they were
generated with the AutoIG framework in earlier work on automated streamlining
(see `data/README.md`).

> Ian P. Gent and Toby Walsh. CSPLib: A Benchmark Library for Constraints.
> In Principles and Practice of Constraint Programming (CP'99), pages 480-481, 1999.
> https://doi.org/10.1007/978-3-540-48085-3_36

> Nguyen Dang, Özgür Akgün, Joan Espasa, Ian Miguel, and Peter Nightingale.
> A Framework for Generating Informative Benchmark Instances. CP 2022.

> Patrick Spracklen, Nguyen Dang, Özgür Akgün, and Ian Miguel.
> Automated streamliner portfolios for constraint satisfaction problems.
> Artificial Intelligence 319, 2023.

## StreamLLM prompt

`streamllm_baseline/` is our CPMpy implementation of the StreamLLM search, used
as a baseline in the paper. The wording of its base prompt
(`streamllm_baseline/prompting.py`) is adapted from the StreamLLM artifact,
which is MIT licensed. The upstream copyright and permission notice is in
`licenses/STREAMLLM-MIT.txt`. No upstream source file is included.

> Florentina Voboril, Vaidyanathan Peruvemba Ramaswamy, and Stefan Szeider.
> Generating Streamlining Constraints with Large Language Models.
> Journal of Artificial Intelligence Research 84, Article 16, 2025.
> https://doi.org/10.1613/jair.1.18965 (artifact: https://doi.org/10.5281/zenodo.17465819)
