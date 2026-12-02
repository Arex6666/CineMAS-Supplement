# CineMAS Review Supplement

Version: reference. Prepared as a local archive for attachment to the revision. This is not a claim that a public repository is already available.

## Contents

| Reviewer item | Included material |
| --- | --- |
| 11 | PPO source, configuration, environment documentation, selected unit tests |
| 13 | Scoring/statistical methods, full-precision aggregate results, exact-U and ANCOVA functions, conditional reanalysis entry point |
| 14 | Ordinal-agreement methods, aggregate student and technical-subset coefficients, calculation functions |
| 15 | Instrument reference form and scoring reference, internal-consistency results, variable and thematic codebooks |
| 18 | This versioned archive, reproduction instructions, file manifest, SHA-256 checksums |

The standalone parameter-reference Markdown requested by the author is delivered separately and is not substituted for a historical experiment configuration.

## Data scope and access

This archive contains no individual student responses, expert initial-score records, reflection quotations, allocation identities, unredacted consent forms, checkpoints, or generated demonstration datasets. Aggregate estimates retain full precision.

Methods, aggregate results, codebooks, and reusable code are included. Recalculation from individual observations requires authorized access to those records.

Archived reference instruments retain their version labels; v1.1 is not represented as the v1.0 form named in analyzed administration records.

The reference questionnaire and scoring guide are provided in English, with a PDF reading copy of the questionnaire. These are reference translations. Aggregate labels are in English; all numerical values are preserved. Current and original source hashes are recorded in the parent package's provenance file.

## Statistical code

Create a separate Python environment using analysis/requirements.txt. Run from the analysis directory:

    python -B statistical_core.py

The self-tests compare tied exact probabilities against brute-force enumeration and SciPy, and check the U/delta identity and Holm correction. Toy arrays used in these numerical tests are not study observations.

To rerun the student analysis with an authorized CSV:

    python -B rerun_student_analysis.py --input authorized_input.csv --output recalculated_results.json

The CSV needs group, pre, post, sus, narrative, character, visual, creativity. One row is one student; group uses A1 (CineMAS) or B1 (control), 15 each. Artifact columns contain means of three independent initial scores. No example student rows are bundled. The entry point retains the reported seed, resampling count, effect direction, and Holm family. Original item scoring and allocation records must be verified before preparing the analysis input.

Agreement functions implement weighted kappa from 5-by-5 counts and ordinal-alpha coincidence calculations. Whole-artifact stratified BCa resampling is specified in S1; its individual-rating inputs are not included. The technical aggregate file concerns only the explicitly labeled 12-output subset.

## ANCOVA figure

Use the separate plotting environment in figures/requirements.txt. From the package root:

    python figures/plot_ancova.py --source figures/ancova_source.csv --out figures

This rebuilds SVG, PDF, PNG, and TIFF from a single aggregate contrast and its HC3/t interval; it does not read student records. Confidence limits use unrounded values. Figure labels show three decimal places.

## PPO source appendix

The source files are copied byte-for-byte, with their environment and provenance documentation. Numerical implementation inspection and study-result reproduction are different tasks. The included environment is synthetic; neither the appendix nor its tests constitute training records for the deployed system.

Use a separate environment with ppo_controller/requirements.txt. From the package root:

    python -B -m pytest ppo_controller/tests/test_network_ppo.py ppo_controller/tests/test_config_environment.py -q -p no:cacheprovider -k "not train_logs_real_synthetic_episodes"

The selected numerical tests require no participant data or checkpoint. The original train.py entry point is preserved for inspection; its default prompt catalog is deliberately excluded with generated data, so the full training pipeline is not reproduced by this archive.

Implementation audit notes: train() collects the requested rollouts before parameter updates; logged collection returns must not be called an online learning curve. Within update(), minibatch slices currently use independently reshuffled permutations, so an epoch does not guarantee a unique visit to every transition. The selected tests do not validate these end-to-end training semantics. Original source is preserved for traceability rather than silently altered during manuscript editing.

## Verification and versioning

MANIFEST.json lists included files and hashes; SHA256SUMS.txt supports file-level verification. validation.json summarizes archive and numerical checks. The archive omits caches and raw sources. Any public release should use a fixed tag or commit and retain provenance and licensing conditions.
