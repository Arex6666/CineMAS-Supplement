"""Recalculate separately supplied local worksheet exports with declared provenance."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from rerun_student_analysis import analyze
from statistical_core import alpha_components, alpha_from_coinc, kappa_table, self_tests


ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def cronbach(matrix):
    matrix = np.asarray(matrix, dtype=float)
    k = matrix.shape[1]
    return float(k / (k - 1) * (1 - matrix.var(axis=0, ddof=1).sum() / matrix.sum(axis=1).var(ddof=1)))


def agreement(rows, dimensions):
    units = sorted({row["output_id"] for row in rows})
    raters = sorted({row["expert_id"] for row in rows})
    matrix = np.full((len(units), len(raters), len(dimensions)), np.nan)
    for row in rows:
        position = (units.index(row["output_id"]), raters.index(row["expert_id"]))
        if np.isfinite(matrix[position]).any():
            raise ValueError("Duplicate expert-output row")
        matrix[position] = [float(row[dimension]) for dimension in dimensions]
    if np.any((matrix[np.isfinite(matrix)] < 1) | (matrix[np.isfinite(matrix)] > 5)):
        raise ValueError("Ratings must lie between 1 and 5")
    alpha = alpha_from_coinc(alpha_components(matrix).sum(axis=0))
    result = {"outputs": len(units), "raters": len(raters), "alpha": dict(zip(dimensions, map(float, alpha))), "kappa": {}}
    if len(raters) == 3:
        for first, second in itertools.combinations(range(3), 2):
            for index, dimension in enumerate(dimensions):
                table = np.zeros((5, 5))
                for left, right in matrix[:, [first, second], index]:
                    if np.isfinite(left) and np.isfinite(right):
                        table[int(left) - 1, int(right) - 1] += 1
                result["kappa"][f"{dimension}:{raters[first]}-{raters[second]}"] = float(kappa_table(table))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Directory of separately supplied script-authored worksheet exports; no row-level records are distributed in this release")
    parser.add_argument("--out", type=Path, default=ROOT.parent / "output/supplement_records_recalculated")
    args = parser.parse_args()
    if ROOT == args.out.resolve() or ROOT in args.out.resolve().parents:
        raise ValueError("Write recalculated results outside the supplementary folder")
    names = ["student_summary", "knowledge_responses", "sus_responses", "expert_artifact_ratings", "expert_technical_ratings"]
    tables = {name: read_csv(args.data / (name + ".csv")) for name in names}
    origins = sorted({row["record_origin"] for table in tables.values() for row in table})
    if origins != ["script_authored"]:
        raise ValueError("This entry point validates the declared local-record export")
    students = tables["student_summary"]
    if len(students) != 30 or len({row["student_id"] for row in students}) != 30:
        raise ValueError("Expected 30 unique numbered student records")
    records, item_arrays = [], {"pre": [], "post": [], "sus": []}
    for student in students:
        sid = student["student_id"]
        record = {"group": student["group"]}
        for timepoint in ("pre", "post"):
            items = sorted((row for row in tables["knowledge_responses"] if row["student_id"] == sid and row["timepoint"] == timepoint), key=lambda row: int(row["item_id"][1:]))
            if [row["item_id"] for row in items] != [f"Q{index}" for index in range(1, 13)]:
                raise ValueError("Knowledge items must be unique and complete")
            scores = [float(row["score"]) for row in items]
            for index, row in enumerate(items):
                maximum = 2 if index < 8 else 6
                if float(row["maximum"]) != maximum or not 0 <= scores[index] <= maximum:
                    raise ValueError("Invalid knowledge item score")
                if index < 8 and scores[index] != (2 if row["answer"] == "BDACDBCA"[index] else 0):
                    raise ValueError("Multiple-choice answer and score differ")
            item_arrays[timepoint].append(scores)
            record[timepoint] = sum(scores) * 2.5
        items = sorted((row for row in tables["sus_responses"] if row["student_id"] == sid), key=lambda row: int(row["item_id"][3:]))
        if [row["item_id"] for row in items] != [f"SUS{index}" for index in range(1, 11)]:
            raise ValueError("SUS items must be unique and complete")
        responses = [int(row["response"]) for row in items]
        if any(value not in range(1, 6) for value in responses):
            raise ValueError("Invalid SUS response")
        contributions = [value - 1 if index % 2 == 0 else 5 - value for index, value in enumerate(responses)]
        if contributions != [int(row["keyed_contribution"]) for row in items]:
            raise ValueError("SUS contribution differs from reverse-keying rule")
        item_arrays["sus"].append(contributions)
        record["sus"] = sum(contributions) * 2.5
        ratings = [row for row in tables["expert_artifact_ratings"] if row["output_id"] == student["artifact_id"]]
        if {row["expert_id"] for row in ratings} != {"E01", "E02", "E03"} or len(ratings) != 3:
            raise ValueError("Each student artifact requires the three distinct expert rows")
        for dimension in ("narrative", "character", "visual", "creativity"):
            record[dimension] = float(np.mean([float(row[dimension]) for row in ratings]))
        for key in ("pre", "post", "sus", "narrative", "character", "visual", "creativity"):
            if not np.isclose(record[key], float(student[key]), atol=1e-12, rtol=0):
                raise ValueError(f"Summary differs from item records: {sid}, {key}")
        if not np.isclose(record["post"] - record["pre"], float(student["gain"]), atol=1e-12, rtol=0):
            raise ValueError("Gain does not equal the paired score difference")
        records.append(record)
    self_tests()
    result = analyze(records)
    result["record_origin"] = origins[0]
    result["empirical_raw_data"] = False
    result["interpretation"] = "Numerical reproduction of the provided local worksheets; not authentication of participant observation or expert independence."
    result["item_consistency"] = {}
    for instrument, values in item_arrays.items():
        matrix = np.array(values)
        result["item_consistency"][instrument] = {group: cronbach(matrix[[row["group"] == group for row in students]]) for group in ("A1", "B1")}
        result["item_consistency"][instrument]["pooled"] = cronbach(matrix)
    result["student_agreement"] = agreement(tables["expert_artifact_ratings"], ["narrative", "character", "visual", "creativity"])
    result["technical_agreement"] = agreement(tables["expert_technical_ratings"], ["theme", "character", "plot", "creativity"])
    historical = json.loads((ROOT / "archive/reference/aggregates/student_results.json").read_text(encoding="utf-8"))
    discrepancies = []
    for current, old in zip(result["results"], historical["results"]):
        assert current["metric"] == old["metric"]
        for key in ("U", "p_exact", "mean_difference", "delta", "mean_difference_ci95", "delta_ci95", "p_holm"):
            if current.get(key) is None and old.get(key) is None:
                continue
            if not np.allclose(current[key], old[key], rtol=0, atol=1e-12):
                discrepancies.append(f"{current['metric']}:{key}")
    for key in ("adjusted_A1_minus_B1", "se_HC3", "ci95", "p"):
        if not np.allclose(result["ancova"][key], historical["ancova"][key], atol=1e-12, rtol=0):
            discrepancies.append("ancova:" + key)
    student_names = dict(zip(["Narrative coherence", "Character consistency", "Visual quality", "Overall creativity"], ["narrative", "character", "visual", "creativity"]))
    for row in read_csv(ROOT / "archive/reference/aggregates/student_agreement.csv"):
        dimension = student_names[row["dimension"]]
        actual = result["student_agreement"]["alpha"][dimension] if row["statistic"] == "ordinal_alpha" else result["student_agreement"]["kappa"][dimension + ":" + row["pair"]]
        if not np.isclose(actual, float(row["estimate"]), atol=1e-12, rtol=0):
            discrepancies.append("student_agreement:" + dimension + ":" + row["pair"])
    technical_names = dict(zip(["Theme consistency", "Character development", "Plot coherence", "Creativity"], ["theme", "character", "plot", "creativity"]))
    for row in read_csv(ROOT / "archive/reference/aggregates/technical_subset_agreement.csv"):
        actual = result["technical_agreement"]["alpha"][technical_names[row["dimension"]]]
        if not np.isclose(actual, float(row["estimate"]), atol=1e-12, rtol=0):
            discrepancies.append("technical_agreement:" + row["dimension"])
    result["comparison_with_archived_aggregates"] = {"absolute_tolerance": 1e-12, "discrepancies": discrepancies,
        "agreement_intervals_recalculated": False}
    args.out.mkdir(parents=True, exist_ok=True)
    destination = args.out / "recalculated_local_records.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"records": len(students), "record_origin": origins[0], "discrepancies": discrepancies,
                      "bootstrap_resamples": result["bootstrap_resamples"], "output": str(destination)}, ensure_ascii=False))
    if discrepancies:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
