# CineMAS Review Supplement

Release: **review-5-public**. PPO/API source: **code-2**. Reference collection: **reference**.

This repository contains the CineMAS supplementary code, English reference instruments, methodological documentation, and aggregate results. Repository: https://github.com/Arex6666/CineMAS-Supplement. The fixed [review-5-public version](https://github.com/Arex6666/CineMAS-Supplement/tree/review-5-public) identifies this distribution.

## Distribution scope

Row-level participant answers, individual expert-rating exports, identifiable allocation records, and reflection transcripts are not distributed. The included aggregates retain the reported numerical values. `data/README.md` and `provenance/record_origin.json` explain input availability and the provenance of previously inspected local worksheets; those worksheets were script-authored, not authenticated empirical observations, and are not included here.

Signed consent forms are held separately and are not included in this public repository. Reviewer-facing documentation is in English.

## Directory guide

| Location | Contents |
|---|---|
| `cinemas_ppo/`, `usage.py`, `.example.env`, `training_parameters.json`, `tests/` | PPO/API implementation, credential template, settings, and tests |
| `PPO_README.md`, `ALGORITHM_AND_INTERFACES.md` | Usage instructions, states, actions, rewards, optimization, and run conventions |
| `archive/reference/` | Earlier supplementary materials, English reference instruments, aggregate results, and retained source |
| `data/README.md`, `data/DATA_DICTIONARY.csv` | Data-availability statement and optional analysis input schemas; no individual records |
| `analysis/` | Statistical functions and entry points for separately supplied inputs |
| `instruments/v1_0/` | English reference questionnaire, expert rubric, scoring/administration guide, and item/scoring rationale |
| `instruments/README.md` | Instrument guide and consent-document availability statement |
| `qualitative/` | English coding manual, theme definitions, confirmed coder backgrounds and procedure, and empty segment/group-evidence templates |
| `figures/` | Workflow illustration retained for layout comparison |
| `provenance/` | Release provenance, reference mapping, and access status |
| `MANIFEST.json`, `SHA256SUMS.txt`, `VALIDATION.json`, `verify_package.py` | File inventory and integrity checks |

Document translations are reference translations for reviewer inspection. They do not establish the language or version administered during the study. Blank forms, illustrations, test fixtures, and record templates retain their stated purpose. The historical and current PPO code are separate implementations.

## What the included materials support

| Task | Included input | Scope |
|---|---|---|
| Inspect reported outcomes and agreement | `archive/reference/aggregates/` and the statistical supplement | Full-precision summaries and methods |
| Rebuild the ANCOVA contrast figure | `archive/reference/figures/ancova_source.csv` and plotting code | One reported contrast and interval, without participant rows |
| Check PPO numerical operations and API routing | Current source and tests | Numerical and interface checks without study records or paid requests |
| Inspect measurement and qualitative procedures | English instruments, rationale, manual, codebook, and templates | Item content, scoring rules, theme boundaries, and reporting conventions |
| Reanalyze student outcomes or expert agreement | Authorized individual records supplied separately | Requires verified collection, allocation, scoring, and access arrangements |
| Inspect historical PPO training/deployment | Original trajectories, reward sources, checkpoints, and deployment links supplied separately | Source code alone does not recover these records |
| Reconstruct qualitative coding | Authorized reflections and completed coding records supplied separately | Empty templates contain no participant quotations or theme counts |

## Commands

From this directory:

```powershell
python -m pip install -r requirements-dev.txt
python -B -m pytest tests -q -p no:cacheprovider
python -B usage.py check-config
python -B verify_package.py
```

API configuration and live generation/training are documented in `PPO_README.md`. `.example.env` is a functional credential-template filename and contains no real key. Runtime outputs belong outside this distribution.

Statistical routines use `analysis/requirements.txt`:

```powershell
python -B analysis/statistical_core.py
python -B analysis/rerun_student_analysis.py --help
```

The general reanalysis entry point accepts a separately authorized input CSV. `analysis/reproduce_local_records.py --help` describes the separate arithmetic-check interface for script-authored worksheets; those row-level files are not bundled.

Rebuild the aggregate-only figure with:

```powershell
python -B archive/reference/figures/plot_ancova.py --source archive/reference/figures/ancova_source.csv --out ../output/supplement_ancova_figure
```

## Version and reference mapping

`provenance/REFERENCE_MAP.csv` identifies included materials and distinguishes documentation-only entries for inputs not distributed. `provenance/archive_verification.json` retains original source hashes alongside current reference-file hashes. English translations, label changes, and added reading copies are not represented as byte-identical original files. Aggregate numeric values are preserved.

The current directory should be cited as **review-5-public**, and its API code as **code-2**. The reference instrument versions v1.0 and v1.1 retain their labels; their presence does not establish which form was administered.

## Reviewer access

The repository and its files are accessible without signing in. Access verification is recorded in `provenance/ACCESS_STATUS.json`. The source tag identifies a fixed version for citation. Journal submission and access through the peer-review system are separate from repository availability; no journal upload is asserted here.
