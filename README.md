# hallucinations — Public pre-registration mirror

This repository is the **public auditable mirror** of the pre-registration for the manuscript:

> **Hallucinations as parametric regimes of hierarchical predictive inference: a unified four-parameter account validated on EEG, psychophysics, and pre-registered clinical predictions**
>
> N. Dibot — ENS-PSL · TRACeR · 2026.

The full development repository is **private** (containing checkpoints, training data, and unpublished analyses). This public mirror exposes only the artefacts that must be auditable to support the OSF pre-registration:

- [rapports/preregistration_osf.md](rapports/preregistration_osf.md) — the full pre-registration document (FR + EN), with B1–B5 predictions and falsification thresholds.
- [scripts/test_B1_B5_predictions.py](scripts/test_B1_B5_predictions.py) — frozen analysis script that evaluates the 11 pre-registered predictions against any forthcoming `observed.json`.
- [ODE/src/parameters.py](ODE/src/parameters.py) — the four canonical clinical profiles (HEALTHY, CBS, LEWY_VIGNANDO, LEWY_CLERET, PSYCHEDELIC, KETAMINE, SCHIZOPHRENIA), frozen at the pre-registration tag.

## Verifying the lock date

```bash
git log --pretty=format:'%h %ai %s' --tags=preregistration-locked-*
git tag --list 'preregistration-locked-*' --format='%(refname:short) %(creatordate:iso)'
```

The relevant tag is `preregistration-locked-2026-04-27`. Any analysis script changes after that date are in the private development repository and do **not** affect the frozen predictions evaluated by this mirror.

## Profile integrity

Run

```bash
python scripts/test_B1_B5_predictions.py
```

The script verifies that the frozen profile values have not drifted (`LEWY_CLERET = (0.34, 1.16, 0.64, 0.3)`, `LEWY_VIGNANDO = (0.5, 2.0, 0.7, 0.3)`, `HEALTHY = (1.0, 1.0, 1.0, 0.0)`) and aborts otherwise. Without an `--observed-json`, the script lists all 11 predictions as `PENDING`.

## Cross-references

- OSF deposit DOI: *to be inserted upon registration* (see [rapports/preregistration_osf.md](rapports/preregistration_osf.md) §6).
- Manuscript skeleton: held in the private repository ; will be made public upon journal acceptance.

## License

The pre-registration document is released under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). The analysis scripts are released under the [MIT License](https://opensource.org/license/mit/).
