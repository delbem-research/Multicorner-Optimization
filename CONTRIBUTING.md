# Contributing

Thank you for your interest in `multicorner`.

## Reporting problems and asking questions

Open an issue at <https://github.com/delbem-research/Multicorner-Optimization/issues>.

- **Bugs:** include the version (`python -c "import multicorner; print(multicorner.__version__)"`), your NumPy and Python versions, a minimal script that reproduces the problem, and the full error message.
- **Questions and support:** open an issue with the `question` label. We try to answer within two weeks. For matters that should not be public, write to <luiseduardoaires@usp.br>.
- **Feature requests:** describe the use case and, if possible, the expected interface.

## Contributing code

1. Fork the repository and create a branch from `main`.
2. Install in editable mode with the test dependencies:

   ```bash
   pip install -e ".[test]"
   ```

3. Make your change and add tests for it in `tests/`.
4. Run the test suite:

   ```bash
   pytest
   ```

5. Open a pull request describing what changed and why.

Guidelines:

- Keep the core package dependent on NumPy only. Integrations with other frameworks go in `src/multicorner/integrations/` and must import their framework lazily.
- Changes to the algorithm itself (anything in `corner_tables.py` that alters results for a fixed seed) must be justified in the pull request, preferably with a benchmark comparison, and recorded in `CHANGELOG.md`.
- Document new public functions with a docstring that states inputs, outputs and units.

## Code of conduct

Everyone participating in this project is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
