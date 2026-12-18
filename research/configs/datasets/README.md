# Dataset specifications

Each `.yaml` file uses JSON syntax, a valid subset of YAML 1.2. The research
loader deliberately uses Python's `json` module; arbitrary YAML tags, aliases and
implicit scalar typing are not supported.

The files declare the complete historical CSV schema and SHA-256, exact cached
FYP feature order, source files and hashes, favorable-label mapping, reference
group, predictor types, excluded columns, missing-value policy and identity
policy. Predictors never contain the target or a direct representation of the
protected attribute. The preprocessor adds the mapped binary group once when
requested.

`german.yaml` records that historical `age_binary=1` meant `age >=25`;
the controlled loader derives **age >25** from the row-aligned original source.
Its raw CSV remains unchanged. These are approved working specifications, not a
claim that the complete experimental protocol has been frozen.

The COMPAS specification’s second `exclusion_notes` entry calls all eight
historical predictors assessment-time features. The 4 December 2026 erratum
supersedes that description. Recorded age matches 19 April 2016, and age
category follows it. [COMPAS specification erratum v1 and source verification](../../../docs/phase0/dataset_verification.md#compas-specification-erratum-v1)
