# Contributing

Contributions should remain focused on reproducible five-class DR grading.

1. Create a virtual environment.
2. Install the development dependencies with `python -m pip install -e ".[dev]"`.
3. Run `ruff check .` and `pytest`.
4. Do not commit datasets, patient images, checkpoints, credentials, absolute
   local paths, or institution-specific integrations.
5. Describe scientific behavior changes separately from code cleanup.

Keep command-line modules thin. Reusable behavior belongs in `data`, `model`,
`engine`, `training`, `inference`, or `explainability`; CLI modules should
parse arguments and call those APIs.

By contributing, you agree that your code is provided under the MIT License.
