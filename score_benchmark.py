import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

SOURCE = Path("data/benchmark_outputs.csv")
GRADES = Path("data/benchmark_grading.csv")
SUMMARY = Path("data/benchmark_summary.csv")


def prepare():
    if not SOURCE.exists():
        raise SystemExit(
            f"Missing {SOURCE}. Copy the 90-response CSV "
            "from Google Drive."
        )

    if GRADES.exists():
        raise SystemExit(
            f"{GRADES} already exists. "
            "Not overwriting your ratings."
        )

    frame = pd.read_csv(SOURCE)

    expected = {
        "case_id",
        "configuration",
        "question",
        "expected_migration",
        "answer"
    }

    if not expected.issubset(frame.columns):
        raise SystemExit(
            "Benchmark CSV is missing expected columns."
        )

    frame["ground_truth_verified"] = ""
    frame["explanation_correct"] = ""
    frame["code_correct"] = ""
    frame["unsupported_claims"] = ""
    frame["review_notes"] = ""

    frame.to_csv(GRADES, index=False)

    print(
        f"Created {GRADES} with {len(frame)} answers to review."
    )
    print(
        "Fill with 1 or 0. For code_correct, "
        "enter NA when code is not applicable."
    )
    print(
        "First verify each proposed expected migration "
        "against the documentation."
    )


def report():
    if not GRADES.exists():
        raise SystemExit(
            f"Missing {GRADES}. Run --prepare first."
        )

    df = pd.read_csv(
        GRADES,
        keep_default_na=False
    )

    for column in [
        "ground_truth_verified",
        "explanation_correct",
        "code_correct",
        "unsupported_claims"
    ]:
        df[column + "_num"] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    eligible = df[
        (df["ground_truth_verified_num"] == 1)
        & (df["explanation_correct_num"].isin([0, 1]))
    ]

    complete_cases = eligible.groupby(
        "case_id"
    )["configuration"].nunique()

    complete_ids = complete_cases[
        complete_cases == 3
    ].index

    scored = eligible[
        eligible["case_id"].isin(complete_ids)
    ].copy()

    if scored.empty:
        print(
            "No fully reviewed, verified three-way cases yet. "
            "Fill the grading CSV first."
        )
        return

    rows = []

    for configuration, group in scored.groupby(
        "configuration"
    ):
        codes = group[
            group["code_correct_num"].isin([0, 1])
        ]

        claims = group[
            group["unsupported_claims_num"].isin([0, 1])
        ]

        rows.append({
            "configuration": configuration,
            "reviewed_cases": len(group),
            "explanation_accuracy_pct": (
                100 * group["explanation_correct_num"].mean()
            ),
            "graded_code_cases": len(codes),
            "code_accuracy_pct": (
                100 * codes["code_correct_num"].mean()
                if len(codes)
                else float("nan")
            ),
            "graded_claim_cases": len(claims),
            "unsupported_claim_rate_pct": (
                100 * claims["unsupported_claims_num"].mean()
                if len(claims)
                else float("nan")
            )
        })

    summary = pd.DataFrame(rows).sort_values(
        "configuration"
    )

    summary.to_csv(
        SUMMARY,
        index=False
    )

    print(
        f"\nCompared {len(complete_ids)} fully reviewed "
        "benchmark cases across all 3 systems."
    )

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.1f}"
        )
    )

    print("\nSaved:", SUMMARY)

    plots = [
        (
            "explanation_accuracy_pct",
            "Explanation accuracy (%)",
            "explanation_accuracy.png"
        ),
        (
            "code_accuracy_pct",
            "Code correctness (%)",
            "code_correctness.png"
        ),
        (
            "unsupported_claim_rate_pct",
            "Unsupported-claim rate (%)",
            "unsupported_claims.png"
        )
    ]

    for column, label, filename in plots:
        valid = summary.dropna(subset=[column])

        if valid.empty:
            continue

        plt.figure(figsize=(8, 4))

        plt.bar(
            valid["configuration"],
            valid[column]
        )

        plt.ylim(0, 100)
        plt.ylabel(label)
        plt.title(
            f"Transformers migration benchmark: {label}"
        )

        plt.xticks(rotation=12)
        plt.tight_layout()

        destination = Path("data") / filename

        plt.savefig(
            destination,
            dpi=160
        )

        plt.close()

        print("Saved:", destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prepare",
        action="store_true"
    )

    parser.add_argument(
        "--report",
        action="store_true"
    )

    args = parser.parse_args()

    if args.prepare:
        prepare()

    elif args.report:
        report()

    else:
        parser.error(
            "Choose --prepare or --report"
        )
