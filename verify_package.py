"""Verify the local release inventory, reference files, and distribution scope."""

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    manifest = json.loads((ROOT / "MANIFEST.json").read_text(encoding="utf-8"))
    issues = []
    for record in manifest["files"]:
        path = (ROOT / record["file"]).resolve()
        if ROOT not in path.parents:
            issues.append("outside_root:" + record["file"])
        elif not path.is_file():
            issues.append("missing:" + record["file"])
        elif hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            issues.append("hash:" + record["file"])
    declared = {row["file"] for row in manifest["files"]} | {"MANIFEST.json", "SHA256SUMS.txt"}
    actual = {path.relative_to(ROOT).as_posix() for path in ROOT.rglob("*") if path.is_file() and ".git" not in path.relative_to(ROOT).parts}
    issues.extend("unlisted:" + name for name in sorted(actual - declared))
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        if ROOT not in path.parents or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            issues.append("checksum_list:" + name)
    historical = json.loads((ROOT / "provenance/archive_verification.json").read_text(encoding="utf-8"))
    for record in historical["files"]:
        path = (ROOT / "archive/reference" / record["file"]).resolve()
        if ROOT not in path.parents or not path.is_file():
            issues.append("reference_file:" + record["file"])
        elif hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            issues.append("reference_bytes:" + record["file"])
    row_level_exports_present = (ROOT / "data/local_records").exists() or any(ROOT.rglob("*.xlsx"))
    if (ROOT / "data/local_records").exists():
        issues.append("row_level_exports_present")
    if any(ROOT.rglob("*.xlsx")):
        issues.append("workbook_export_present")
    for name in ("qualitative/coding_log.csv", "qualitative/group_evidence.csv"):
        if read_csv(ROOT / name):
            issues.append("unreviewed_evidence_rows:" + name)
    if (ROOT / "instruments/informed_consent_redacted.pdf").exists():
        issues.append("signed_consent_in_public_distribution")
    for name in actual:
        if not name.isascii():
            issues.append("non_english_filename:" + name)
        if Path(name).suffix.lower() == ".zip":
            issues.append("compressed_archive_present:" + name)
    for row in read_csv(ROOT / "provenance/REFERENCE_MAP.csv"):
        path = (ROOT / row["included_path"]).resolve()
        if ROOT not in path.parents or not path.exists():
            issues.append("reference:" + row["mentioned_material"])
    result = {"version": manifest["version"], "files": len(actual), "reference_files": len(historical["files"]),
              "issues": issues, "row_level_exports_included": row_level_exports_present,
              "consent_document_included": (ROOT / "instruments/informed_consent_redacted.pdf").is_file(),
              "reviewer_access_verified": False}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
