# Contributing

This document outlines the guidelines for contributing to the crop recommendation project.

## Branching Strategy

This is a solo project. Use one branch per phase of development. Branch naming convention:
- Use phase naming convention (e.g., `phase-01-eda`, `phase-02-preprocessing`, `phase-03-models`)

Example:
```bash
git checkout -b phase-02-preprocessing
```

## Pull Requests

1. After completing work on a phase branch, create a pull request to `main`
2. Ensure your code passes all tests (`pytest`)
3. Ensure your code passes linting (`ruff check .`)
4. Wait for CI to pass
5. Merge the pull request yourself

## Commit Message Style

Use conventional commit messages with the following prefixes:

- `feat:` - New features
- `fix:` - Bug fixes
- `docs:` - Documentation changes
- `test:` - Test additions or modifications

Examples:
```
feat(knn): add distance-weighted voting implementation
fix(preprocessing): handle missing values in rainfall column
docs(readme): update setup instructions
test(metrics): add precision-recall tests
```

## Code Quality

- Run `ruff check .` before committing
- Run `pytest` before pushing
- Pre-commit hooks will automatically run ruff on commit
