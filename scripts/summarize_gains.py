"""Rank recorded public-score transitions and summarize selected research phases."""

from __future__ import annotations

import csv
from decimal import Decimal
from pathlib import Path

LABELS = {
    "57970678": "Add SegFormer to the CNN ensemble",
    "57850274": "Expand EfficientNet-B2 to five folds",
    "57941328": "Add EfficientNetV2-S fold 0",
    "58284107": "Introduce 2x input models",
    "58333138": "Use expected-Dice mask decoding",
}
STAGES = [
    ("2x models, expansion and top-k masks", "58144636", "58333138"),
    ("Gen-3 joint recipe and blend selection", "58614423", "58757663"),
    ("Gen-1 students and presence decoder", "58415654", "58450948"),
    ("Mask probability calibration", "58454742", "58614423"),
]


def summarize(rows):
    eligible = [
        r
        for r in rows
        if r["is_probe"] != "true"
        and r["is_standalone_single_model"] != "true"
        and r["evidence_status"] != "INCONCLUSIVE_prose_only"
    ]
    eligible.sort(key=lambda r: int(r["seq"]))
    by_ref = {r["submission_ref"]: r for r in eligible}
    best = None
    transitions = []
    for row in eligible:
        if best is None:
            best = row
        elif Decimal(row["public_score"]) > Decimal(best["public_score"]):
            transitions.append((best, row))
            best = row
    transitions.sort(
        key=lambda pair: (
            Decimal(pair[1]["public_score"]) - Decimal(pair[0]["public_score"])
        ),
        reverse=True,
    )
    result = []
    comparisons = [
        ("adjacent_best", i + 1, LABELS.get(b["submission_ref"], b["tag"]), a, b)
        for i, (a, b) in enumerate(transitions)
    ]
    comparisons += [
        ("research_phase", i + 1, label, by_ref[a], by_ref[b])
        for i, (label, a, b) in enumerate(STAGES)
    ]
    for kind, rank, label, before, after in comparisons:
        result.append(
            dict(
                comparison_kind=kind,
                rank=rank,
                change=label,
                before_score=before["public_score"],
                after_score=after["public_score"],
                delta=f"{Decimal(after['public_score']) - Decimal(before['public_score']):.5f}",
                before_submission=before["submission_ref"],
                after_submission=after["submission_ref"],
                before_tag=before["tag"],
                after_tag=after["tag"],
                eligible_ensemble_records=len(eligible),
                source_table="evidence/public_score_progression.csv",
                limitation="Archived public subset scores; adaptive selection; no seed replication or isolated causal attribution. Phase comparisons aggregate multiple changes and overlap transition comparisons.",
            )
        )
    return result


def main():
    root = Path(__file__).resolve().parents[1]
    with (root / "evidence/public_score_progression.csv").open(newline="") as stream:
        rows = summarize(list(csv.DictReader(stream)))
    path = root / "evidence/strategy_gains.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} comparisons to {path.name}.")


if __name__ == "__main__":
    main()
