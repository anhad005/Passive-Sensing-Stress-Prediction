# Contributing

Thank you for your interest in contributing to BRF-TED!

## How to Contribute

1. **Fork** the repository and create a feature branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes, following the code style guidelines below.

3. **Test** your changes by running the full pipeline on StudentLife data.

4. Submit a **Pull Request** with a clear description of what changed and why.

## Code Style

- Follow PEP-8.
- Add type hints to all public functions.
- Add NumPy-style docstrings to all public modules and functions.
- Use `logging` instead of `print` statements.
- Do not hardcode paths — use `configs/paths.yaml`.

## Reporting Issues

- Use the [GitHub Issues](https://github.com/yourusername/BRF-TED-Passive-Sensing-Stress-Prediction/issues) tracker.
- Provide a minimal reproducible example where possible.

## Scientific Contributions

If you extend BRF-TED with new features, models, or datasets, please:
- Document the methodology in `docs/`.
- Add a corresponding entry in `experiments/`.
- Update `CHANGELOG.md`.
