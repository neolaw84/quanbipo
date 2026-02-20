# Contributing & Testing

## Setting Up

```bash
git clone https://github.com/neolaw84/quanbipo.git
cd quanbipo
pip install -e .[dev]
pre-commit install
```

## Running Tests

```bash
pytest
```

Or use the project test runner which also enforces coverage thresholds:

```bash
python scripts/run_tests.py
```

### Coverage Thresholds

| Codebase size | Minimum coverage |
|---------------|-----------------|
| < 1 000 lines | 60 %            |
| ≥ 1 000 lines | 80 %            |

## Branch Strategy

- `main` – stable; PRs accepted **only** from `dev`
- `dev` – integration branch; all feature PRs target `dev`
- Feature branches: `feature/<name>` or `fix/<name>`

## Releasing

1. Merge `dev` → `main` via a pull request
2. Label the PR with `bump:major`, `bump:minor` (default), or `bump:patch`
3. The CI pipeline automatically bumps the version, creates a GitHub
   Release, and publishes to PyPI
