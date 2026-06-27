# Changelog

All notable changes to BRF-TED are documented here.

## [1.0.0] — 2025-01-01

### Added
- Initial public release accompanying the research paper.
- Complete BRF-TED pipeline: preprocessing, feature engineering, LOSO evaluation, ablation, SHAP.
- Modular `src/` library with type hints and docstrings.
- Configuration-driven experiment management via YAML files.
- Publication-ready figure generation (13 figures, 300 DPI, PNG + PDF).
- Checkpoint-based ablation resumption for long-running experiments.
- Statistical significance tests: paired t-test + Wilcoxon signed-rank.
- ICC, Jaccard feature similarity, temporal persistence baseline, stress transition matrix.
- MIT License.
