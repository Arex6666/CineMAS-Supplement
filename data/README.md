# Data availability and input schemas

This review release contains aggregate results and input schemas, not row-level participant answers, individual expert ratings, identity mappings, or reflection transcripts.

## Included materials

- `../archive/reference/aggregates/`: reported student outcome summaries and expert-agreement coefficients. Numeric values are preserved; dimension labels are in English.
- `DATA_DICTIONARY.csv`: field definitions for the optional analysis inputs. The named row-level tables are schemas, not files included in this release.
- `../analysis/`: reusable analysis code and numerical checks.

The previously inspected numbered answer and rating worksheets were locally authored using predefined rules. Their record origin is documented in `../provenance/record_origin.json`; the worksheet exports themselves are not shared here and are not described as authenticated study observations.

## Reanalysis

Recomputing participant-level outcomes or independent expert agreement requires the corresponding authorized records. No access permission or public availability of those records is asserted by this package. Use `analysis/rerun_student_analysis.py --help` for the general student-analysis input schema.

`analysis/reproduce_local_records.py` is retained for arithmetic checks on the separately held script-authored worksheet exports. It requires an explicit `--data` directory and preserves their declared provenance. Its results do not authenticate data collection.

Signed consent documents are held separately and are not included; see `../instruments/README.md`.
