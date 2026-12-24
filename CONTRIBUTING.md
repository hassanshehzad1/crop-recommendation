# Contributing

This document outlines the guidelines for contributing to the crop recommendation project.

## Branching Strategy

Each team member should work on their own branch. Branch naming convention:
- Use descriptive names for your work (e.g., `feature-knn`, `fix-preprocessing`, `docs-readme`)
- For phased development, use the phase naming convention (e.g., `phase-01-eda`, `phase-02-preprocessing`)

Example:
```bash
git checkout -b feature-your-work
```

## Pull Requests

1. After completing your work on a branch, create a pull request to `main`
2. Ensure your code passes all tests (`pytest`)
3. Ensure your code passes linting (`ruff check .`)
4. Request review from at least one team member
5. Address any feedback before merging

## Commit Message Style

Use conventional commit messages with the following prefixes:

- `feat:` - New features
- `fix:` - Bug fixes
- `docs:` - Documentation changes
- `test:` - Test additions or modifications
- `refactor:` - Code refactoring
- `style:` - Code style changes (formatting, etc.)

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
