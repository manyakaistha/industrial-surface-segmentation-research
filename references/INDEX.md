# Repository references

- [Research report](../docs/REPORT.md): data, methods, distillation, experimental progression, and limitations.
- [Reproduce the release](../docs/REPRODUCIBILITY.md): environment, access requirements, commands, and evidence.
- [Final ensemble recipe](../docs/FINAL_RECIPE.md): the selected probability blend, mask decoder, and map manifest.
- [Development history](../docs/HISTORY.md): preserved provenance and publication scope.

The source package contains the selected training and inference implementation. Figures are regenerated from the released evidence tables. Data, weights, and probability caches are external inputs.

- [Release verification](../docs/VERIFICATION.md): executed training, inference, teacher export, decoder and evidence checks.

- [Largest gains and best strategy](../docs/REPORT.md#11-which-steps-gave-the-largest-gains): ranked public-score transitions, phase comparisons, and the selected research strategy. Regenerate `evidence/strategy_gains.csv` with `uv run python scripts/summarize_gains.py`.

- [Project overview](../README.md): the inspection task, work completed, design rationale, results, code map, and entry points for readers new to the project.
