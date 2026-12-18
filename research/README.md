# The `research` package

The controlled FairLens pipeline: verified data, saved splits, training-only preprocessing, the model and postprocessing recipes, validation policies, metrics, immutable run artifacts and the gated campaign executor. The analysis that turns saved runs into tables and figures lives in [`scripts/`](../scripts). For setup and reproduction see the [repository README](../README.md) and [docs/REPRODUCE.md](../docs/REPRODUCE.md).

Every `.py` file here and every configuration in `configs/` is part of the code identity recorded with each fitted stage ([artifacts.py](artifacts.py)). Changing any of them gives new stages a different identity, so saved results are never silently reused under changed code.

## Modules

| Module | Purpose |
| --- | --- |
| [prepare_data.py](prepare_data.py) | Download the pinned public sources, verify their checksums and rebuild the four historical CSV files exactly |
| [data.py](data.py) | Load a dataset with its verified favorable outcome, protected group, exclusions and stable sample IDs |
| [splits.py](splits.py) | Generate and validate the 60/20/20 splits stratified by group and outcome (seeds 2000 to 2009), keeping Adult's repeated records together |
| [preprocessing.py](preprocessing.py) | Fit imputers, encoders and scalers on training rows only, for one-hot or ordinal encoding with the protected attribute in or out |
| [smoke.py](smoke.py) | Check prepared data, all saved splits and all preprocessing conditions without fitting a model |
| [methods/classical.py](methods/classical.py) | Logistic regression, random forest, XGBoost, LightGBM, TabNet and Exponentiated Gradient recipes with explicit weight routing |
| [methods/neural.py](methods/neural.py) | The pinned AIF360 adversarial debiasing and its matched neural control in isolated CPU sessions |
| [methods/resampling.py](methods/resampling.py) | Matched uniform and reweighted resampling for adversarial debiasing (decision D17) |
| [methods/postprocessing.py](methods/postprocessing.py) | Calibrated equalized odds and threshold optimization fitted on validation scores of an already fitted parent |
| [methods/aif_bridge.py](methods/aif_bridge.py), [methods/base.py](methods/base.py) | AIF360 data construction and the common output contract (decisions and scores kept separate) |
| [policies.py](policies.py) | The validation guard and the legacy adaptive policy, applied to recorded outcomes only |
| [evaluation.py](evaluation.py) | Full-precision overall and per-group metrics, fairness gaps and explicit reasons for undefined values |
| [frozen.py](frozen.py) | Replay of randomized postprocessor decisions from saved state for any prediction seed |
| [artifacts.py](artifacts.py) | Immutable stage artifacts and run identity; failures are kept and never retried silently |
| [registry.py](registry.py) | The planned experiment graph (32,468 controlled stages plus 600 historical tasks); planning only, never trains |
| [campaign.py](campaign.py), [campaign_stages.py](campaign_stages.py) | Bind the graph to the data, code and environment, and execute selected stages behind the protocol gates |
| [run.py](run.py) | Execute explicit stages; [apply_policies.py](apply_policies.py) derives policy stages from saved runs |
| [environment.py](environment.py) | Identity and validation of the reference environment |

## Other files

- [analysis_plan.md](analysis_plan.md): the registered statistical analysis plan (v1.1, frozen 4 December 2026).
- [configs/datasets](configs/datasets): one specification per dataset with sources, checksums, feature types, label and group mappings and exclusions. [configs/experiments](configs/experiments): run configuration.
- [environments](environments): the exact package lock with wheel hashes, and how it was validated.
- `requirements-foundation.txt`, `requirements-methods.txt`: the direct dependencies before locking. Install from the lock instead.

## Conventions

- Favorable outcome `y = 1` and reference group `A = 1` on every dataset. Signed gaps are group 0 minus group 1.
- Split, training, prediction, sampler and bootstrap seeds are separate: splits 2000 to 2009, training 1000 to 1029, prediction 3000 to 3029, sampler 5000, bootstrap 4000.
- Undefined metrics stay undefined with a recorded reason; scores carry declared semantics and are never replaced by sampled decisions.
- German Credit uses the AIF360 reference definition age above 25. [docs/phase0/dataset_verification.md](../docs/phase0/dataset_verification.md) records every mapping check.
