
#Do 
# python prepare_logs.py original_logs.txt 
# to run
# python prepare_logs.py OG_Logs.txt --blind randomized.txt --key ground_truth.csv





import argparse
import csv
import random
import uuid
from pathlib import Path


def prepare_logs(input_file, blind_output, answer_output):
    records = []

    with open(input_file, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            # Split from the right to isolate the two metadata fields.
            parts = line.rsplit("|", 2)

            if len(parts) != 3:
                raise ValueError(
                    f"Invalid format on line {line_number}: {line}"
                )

            log_entry = parts[0].strip()
            true_status = parts[1].strip().upper()
            generation_method = parts[2].strip()

            if true_status not in ("REAL", "FAKE"):
                raise ValueError(
                    f"Invalid REAL/FAKE label on line {line_number}"
                )

            if not log_entry:
                raise ValueError(
                    f"Empty log entry on line {line_number}"
                )

            records.append({
                "uuid": str(uuid.uuid4()),
                "log": log_entry,
                "true_status": true_status,
                "generation_method": generation_method
            })

    if not records:
        raise ValueError("No valid log entries found.")

    # Randomize the dataset order.
    random.SystemRandom().shuffle(records)

    # Write the blind dataset.
    with open(blind_output, "w", encoding="utf-8") as file:
        for record in records:
            file.write(
                f"{record['uuid']} | {record['log']}\n"
            )

    # Write the private answer key.
    with open(answer_output, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "uuid",
                "true_status",
                "generation_method",
                "log"
            ]
        )

        writer.writeheader()

        for record in records:
            writer.writerow(record)

    print("Dataset preparation complete.")
    print(f"Total logs: {len(records)}")
    print(f"Blind dataset: {blind_output}")
    print(f"Private answer key: {answer_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Anonymize and randomize log datasets."
    )

    parser.add_argument(
        "input",
        help="Original log dataset (.txt)"
    )

    parser.add_argument(
        "--blind",
        default="blind_logs.txt",
        help="Output blind dataset filename"
    )

    parser.add_argument(
        "--key",
        default="answer_key.csv",
        help="Output private answer key filename"
    )

    args = parser.parse_args()

    prepare_logs(args.input, args.blind, args.key)
