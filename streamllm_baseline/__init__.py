"""A CPMpy implementation of the StreamLLM search, the baseline of the paper.

StreamLLM asks an LLM for streamliners, which are constraints added to a model
to make it faster to solve (see `prompting` for the reference).

`launch` runs the search for the problems of a spec file (`run` is one search).
`single_model_selection` then returns one streamlined model per search run.
"""
