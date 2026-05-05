# Contributing to MemBrain

Thank you for your interest in contributing to MemBrain! This guide will help you get started.

## Getting Started

1. Fork the repository on GitHub
2. Clone your fork locally
3. Set up the development environment (see below)
4. Create a feature branch
5. Make your changes
6. Run tests and linting
7. Submit a pull request

## Development Environment

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/membrain.git
cd membrain

# Create virtual environment and install dependencies
make dev
source .venv/bin/activate

# Copy environment template
cp .env.example .env

# Start infrastructure
make up

# Run tests to verify setup
make test
```

## Code Style

- **Formatter/Linter:** [Ruff](https://github.com/astral-sh/ruff) — configured in `pyproject.toml`
- **Line length:** 100 characters
- **Target:** Python 3.11+
- **Type hints:** Required for all function signatures (mypy strict mode)
- **Docstrings:** Google style for public functions and classes

```bash
# Format code
make format

# Check linting
make lint

# Type checking
make mypy
```

## Testing

- Write tests for all new features and bug fixes
- Use appropriate pytest markers (`@pytest.mark.unit`, `@pytest.mark.integration`, etc.)
- Unit tests should have no external dependencies (use mocks)
- Integration tests require running infrastructure services

```bash
# Run all tests
make test

# Unit tests only
make test-unit

# With coverage
make test-cov
```

## Commit Messages

Use conventional commits format:

```
type(scope): description

[optional body]
[optional footer]
```

Types:
- `feat` — New feature
- `fix` — Bug fix
- `docs` — Documentation
- `test` — Tests
- `refactor` — Code refactoring
- `perf` — Performance improvement
- `chore` — Build/CI/tooling

Examples:
```
feat(retrieval): add emotion channel to retrieval engine
fix(pipeline): handle empty text in cue extractor
docs(api): update retrieval endpoint documentation
test(association): add unit tests for spreading activation
```

## Pull Request Process

1. Update documentation if your change affects the public API
2. Add or update tests as appropriate
3. Ensure all tests pass: `make test`
4. Ensure linting passes: `make lint`
5. Ensure type checking passes: `make mypy`
6. Keep PRs focused — one feature or fix per PR
7. Write a clear PR description explaining what and why

## Architecture Guidelines

- **Vendor-agnostic:** All LLM and storage calls go through abstract base classes
- **Module-replaceable:** Each component can be independently swapped
- **Graceful degradation:** Components should work when optional dependencies are missing
- **Structured logging:** Use `structlog` for all log output
- **Pydantic models:** Use Pydantic for all data validation and serialization

## Reporting Issues

Use the GitHub issue templates:
- **Bug report** — for unexpected behavior
- **Feature request** — for new functionality

Include:
- Steps to reproduce (for bugs)
- Expected vs. actual behavior
- Environment details (OS, Python version, etc.)
- Relevant logs or error messages

## License

By contributing, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
