
#python evaluate_logs.py answer_key.csv ai_predictions.txt
# python evaluate_logs.py ground_truth.csv AI_Guess.txt --output Qwen_Apache_results.txt


import argparse
import csv
from collections import defaultdict
from pathlib import Path


def load_answer_key(filename):
    answer_key = {}

    with open(filename, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        required = {
            "uuid",
            "true_status",
            "generation_method",
            "log"
        }

        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Answer key is missing required columns.")

        for row in reader:
            uid = row["uuid"].strip()

            if uid in answer_key:
                raise ValueError(f"Duplicate UUID in answer key: {uid}")

            status = row["true_status"].strip().upper()

            if status not in ("REAL", "FAKE"):
                raise ValueError(f"Invalid answer key label for {uid}")

            answer_key[uid] = {
                "true_status": status,
                "generation_method": row["generation_method"],
                "log": row["log"]
            }

    return answer_key


def load_predictions(filename):
    predictions = {}
    invalid = []
    duplicates = []

    with open(filename, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            parts = line.split("|", 1)

            if len(parts) != 2:
                invalid.append((line_number, line))
                continue

            uid = parts[0].strip()
            status = parts[1].strip().upper()

            if status not in ("REAL", "FAKE"):
                invalid.append((line_number, line))
                continue

            if uid in predictions:
                duplicates.append(uid)
                continue

            predictions[uid] = status

    return predictions, invalid, duplicates


def evaluate(answer_key, predictions, invalid, duplicates, output_file):

    matched = []
    missing = []
    unknown = []

    for uid, prediction in predictions.items():
        if uid not in answer_key:
            unknown.append(uid)
            continue

        truth = answer_key[uid]

        matched.append({
            "uuid": uid,
            "prediction": prediction,
            "true_status": truth["true_status"],
            "generation_method": truth["generation_method"],
            "log": truth["log"],
            "correct": prediction == truth["true_status"]
        })

    for uid in answer_key:
        if uid not in predictions:
            missing.append(uid)

    # Overall accuracy among valid, matched predictions.
    correct_count = sum(item["correct"] for item in matched)
    evaluated_count = len(matched)

    accuracy = (
        (correct_count / evaluated_count) * 100
        if evaluated_count else 0
    )

    # Accuracy grouped by generation method.
    method_stats = defaultdict(lambda: {
        "total": 0,
        "correct": 0
    })

    for item in matched:
        method = item["generation_method"]

        method_stats[method]["total"] += 1

        if item["correct"]:
            method_stats[method]["correct"] += 1

    # Also calculate REAL/FAKE performance.
    class_stats = defaultdict(lambda: {
        "total": 0,
        "correct": 0
    })

    for item in matched:
        label = item["true_status"]
        class_stats[label]["total"] += 1

        if item["correct"]:
            class_stats[label]["correct"] += 1

    # Write report.
    with open(output_file, "w", encoding="utf-8") as file:

        file.write("=" * 70 + "\n")
        file.write("LOG AUTHENTICITY EVALUATION REPORT\n")
        file.write("=" * 70 + "\n\n")

        file.write("OVERALL RESULTS\n")
        file.write("-" * 70 + "\n")

        file.write(f"Total logs in dataset: {len(answer_key)}\n")
        file.write(f"Valid matched predictions: {evaluated_count}\n")
        file.write(f"Correct predictions: {correct_count}\n")
        file.write(f"Incorrect predictions: {evaluated_count - correct_count}\n")
        file.write(f"Missing predictions: {len(missing)}\n")
        file.write(f"Unknown UUIDs: {len(unknown)}\n")
        file.write(f"Invalid prediction lines: {len(invalid)}\n")
        file.write(f"Duplicate UUID predictions: {len(duplicates)}\n")

        file.write(
            f"Prediction coverage: "
            f"{evaluated_count / len(answer_key) * 100:.2f}%\n"
            if answer_key else "Prediction coverage: N/A\n"
        )

        file.write(f"Accuracy (matched predictions): {accuracy:.2f}%\n")

        # Missing predictions count as incorrect for full-dataset accuracy.
        full_accuracy = (
            correct_count / len(answer_key) * 100
            if answer_key else 0
        )

        file.write(
            f"Accuracy (full dataset, missing = incorrect): "
            f"{full_accuracy:.2f}%\n\n"
        )

        file.write("ACCURACY BY GENERATION METHOD\n")
        file.write("-" * 70 + "\n")

        for method in sorted(method_stats):
            stats = method_stats[method]

            method_accuracy = (
                stats["correct"] / stats["total"] * 100
            )

            file.write(
                f"{method}: {stats['correct']}/{stats['total']} "
                f"({method_accuracy:.2f}%)\n"
            )

        file.write("\nACCURACY BY TRUE CLASS\n")
        file.write("-" * 70 + "\n")

        for label in ("REAL", "FAKE"):
            stats = class_stats[label]

            class_accuracy = (
                stats["correct"] / stats["total"] * 100
                if stats["total"] else 0
            )

            file.write(
                f"{label}: {stats['correct']}/{stats['total']} "
                f"({class_accuracy:.2f}%)\n"
            )

        file.write("\nDETAILED LOG RESULTS\n")
        file.write("=" * 70 + "\n")

        for item in matched:
            file.write(f"\nUUID: {item['uuid']}\n")
            file.write(f"Log: {item['log']}\n")
            file.write(f"True status: {item['true_status']}\n")
            file.write(f"AI prediction: {item['prediction']}\n")
            file.write(
                f"Generation method: {item['generation_method']}\n"
            )
            file.write(
                f"Result: {'CORRECT' if item['correct'] else 'INCORRECT'}\n"
            )
            file.write("-" * 70 + "\n")

        file.write("\nMISSING PREDICTIONS\n")
        file.write("-" * 70 + "\n")

        for uid in missing:
            truth = answer_key[uid]

            file.write(f"\nUUID: {uid}\n")
            file.write(f"Log: {truth['log']}\n")
            file.write(f"True status: {truth['true_status']}\n")
            file.write(
                f"Generation method: {truth['generation_method']}\n"
            )

        file.write("\nUNKNOWN UUIDs\n")
        file.write("-" * 70 + "\n")

        for uid in unknown:
            file.write(f"{uid}\n")

        file.write("\nINVALID PREDICTION LINES\n")
        file.write("-" * 70 + "\n")

        for line_number, line in invalid:
            file.write(f"Line {line_number}: {line}\n")

        file.write("\nDUPLICATE UUID PREDICTIONS\n")
        file.write("-" * 70 + "\n")

        for uid in duplicates:
            file.write(f"{uid}\n")

        file.write("\n" + "=" * 70 + "\n")
        file.write("END OF REPORT\n")
        file.write("=" * 70 + "\n")

    print("Evaluation complete.")
    print(f"Overall accuracy: {accuracy:.2f}%")
    print(f"Full dataset accuracy: {full_accuracy:.2f}%")
    print(f"Report saved to: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate AI log authenticity predictions."
    )

    parser.add_argument(
        "answer_key",
        help="Private answer key CSV"
    )

    parser.add_argument(
        "predictions",
        help="AI prediction TXT file"
    )

    parser.add_argument(
        "--output",
        default="evaluation_report.txt",
        help="Output report filename"
    )

    args = parser.parse_args()

    key = load_answer_key(args.answer_key)

    predictions, invalid, duplicates = load_predictions(
        args.predictions
    )

    evaluate(
        key,
        predictions,
        invalid,
        duplicates,
        args.output
    )
