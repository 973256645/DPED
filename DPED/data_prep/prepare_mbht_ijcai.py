import argparse
import hashlib
import math
import zipfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path


EXPECTED_HEADER = (
    "session_id:token\t"
    "item_id_list:token_seq\t"
    "item_type_list:token_seq\t"
    "item_id:token"
)

DEFAULT_TRAIN_NAME = "ijcai_beh.train.inter"
DEFAULT_TEST_NAME = "ijcai_beh.test.inter"


@contextmanager
def open_binary(source, filename):
    """Open one dataset file from a directory or ZIP without extracting all files."""
    if source.is_dir():
        with (source / filename).open("rb") as file_obj:
            yield file_obj
        return

    if not source.is_file() or not zipfile.is_zipfile(source):
        raise ValueError(f"Input must be a dataset directory or ZIP file: {source}")

    with zipfile.ZipFile(source) as archive:
        matches = [
            name for name in archive.namelist()
            if not name.endswith("/") and Path(name).name == filename
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one {filename} in {source}, found {len(matches)}."
            )
        with archive.open(matches[0], "r") as file_obj:
            yield file_obj


def decode_header(raw_header, source_name):
    header = raw_header.decode("utf-8").rstrip("\r\n")
    if header != EXPECTED_HEADER:
        raise ValueError(
            f"Unexpected header in {source_name}\n"
            f"Expected: {EXPECTED_HEADER}\n"
            f"Found:    {header}"
        )
    return header


def parse_row(raw_line, source_name, line_number):
    try:
        line = raw_line.decode("utf-8").rstrip("\r\n")
    except UnicodeDecodeError as error:
        raise ValueError(
            f"Invalid UTF-8 in {source_name} at line {line_number}."
        ) from error

    parts = line.split("\t")
    if len(parts) != 4:
        raise ValueError(
            f"Expected 4 tab-separated fields in {source_name} "
            f"at line {line_number}, found {len(parts)}."
        )

    session_id, item_list, behavior_list, target_item = parts
    items = item_list.split()
    behaviors = behavior_list.split()

    if not session_id or not target_item or not items:
        raise ValueError(
            f"Empty required field in {source_name} at line {line_number}."
        )
    if len(items) != len(behaviors):
        raise ValueError(
            f"Item/behavior sequence length mismatch in {source_name} "
            f"at line {line_number}: {len(items)} != {len(behaviors)}."
        )

    return session_id, items, behaviors, target_item


def sequence_length_bucket(length):
    if length <= 10:
        return "01-10"
    if length <= 25:
        return "11-25"
    if length <= 50:
        return "26-50"
    if length <= 100:
        return "51-100"
    if length <= 150:
        return "101-150"
    return "151+"


def target_popularity_bucket(frequency):
    if frequency == 0:
        return "unseen"
    if frequency == 1:
        return "1"
    if frequency <= 4:
        return "2-4"
    if frequency <= 19:
        return "5-19"
    return "20+"


def behavior_ratio_bucket(ratio):
    if ratio == 0.0:
        return "0"
    if ratio <= 0.05:
        return "0-5%"
    if ratio <= 0.15:
        return "5-15%"
    return "15%+"


def stable_hash(raw_line):
    return hashlib.md5(raw_line.rstrip(b"\r\n")).hexdigest()


def allocate_valid_counts(strata, valid_ratio, total_rows):
    """Hamilton allocation: preserve the requested global ratio across strata."""
    target_total = round(total_rows * valid_ratio)
    allocations = {}
    remainders = []

    for key, indices in strata.items():
        ideal = len(indices) * valid_ratio
        base = math.floor(ideal)
        allocations[key] = base
        tie_breaker = hashlib.md5(repr(key).encode("utf-8")).hexdigest()
        remainders.append((ideal - base, tie_breaker, key))

    remaining = target_total - sum(allocations.values())
    remainders.sort(key=lambda value: (-value[0], value[1]))
    for _, _, key in remainders[:remaining]:
        allocations[key] += 1

    return allocations


def summarize(rows, indices, train_target_counts):
    sequence_total = 0
    behavior_counts = Counter()
    unseen_targets = 0
    target_popularity_total = 0

    for index in indices:
        row = rows[index]
        sequence_total += row["sequence_length"]
        behavior_counts.update(row["behaviors"])
        target_frequency = train_target_counts[row["target_item"]]
        unseen_targets += target_frequency == 0
        target_popularity_total += target_frequency

    count = len(indices)
    behavior_total = sum(behavior_counts.values())
    return {
        "samples": count,
        "mean_sequence_length": sequence_total / count,
        "unseen_target_rate": unseen_targets / count,
        "mean_train_target_frequency": target_popularity_total / count,
        "behavior_proportions": {
            key: value / behavior_total
            for key, value in sorted(behavior_counts.items())
        },
    }


def print_summary(name, summary):
    behavior_text = ", ".join(
        f"{key}={value:.4%}"
        for key, value in summary["behavior_proportions"].items()
    )
    print(
        f"{name}: samples={summary['samples']}, "
        f"mean_seq_len={summary['mean_sequence_length']:.3f}, "
        f"unseen_target_rate={summary['unseen_target_rate']:.3%}, "
        f"mean_train_target_frequency="
        f"{summary['mean_train_target_frequency']:.3f}, "
        f"behavior_proportions=[{behavior_text}]"
    )


def prepare_dataset(
    source,
    output_dir,
    valid_ratio,
    output_prefix,
    train_name,
    test_name,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    output_train = output_dir / f"{output_prefix}.train.inter"
    output_valid = output_dir / f"{output_prefix}.valid.inter"
    output_test = output_dir / f"{output_prefix}.test.inter"

    train_target_counts = Counter()
    train_rows = 0

    # Copy train and collect target popularity in one streaming pass.
    with open_binary(source, train_name) as input_train, output_train.open("wb") as fout:
        raw_header = input_train.readline()
        decode_header(raw_header, train_name)
        fout.write(raw_header)

        for line_number, raw_line in enumerate(input_train, start=2):
            if not raw_line.strip():
                continue
            _, _, _, target_item = parse_row(raw_line, train_name, line_number)
            train_target_counts[target_item] += 1
            train_rows += 1
            fout.write(raw_line)

    # The IJCAI test file has only 10,000 rows, so retaining its raw rows and
    # lightweight metadata is safe and enables deterministic stratification.
    rows = []
    session_ids = set()
    with open_binary(source, test_name) as input_test:
        raw_header = input_test.readline()
        header = decode_header(raw_header, test_name)

        for line_number, raw_line in enumerate(input_test, start=2):
            if not raw_line.strip():
                continue
            session_id, items, behaviors, target_item = parse_row(
                raw_line, test_name, line_number
            )
            if session_id in session_ids:
                raise ValueError(
                    f"Duplicate session_id in {test_name}: {session_id}. "
                    "The current split assumes one test row per session."
                )
            session_ids.add(session_id)

            popularity = train_target_counts[target_item]
            behavior_counts = Counter(behaviors)
            sequence_length = len(items)
            rows.append({
                "raw": raw_line,
                "session_id": session_id,
                "sequence_length": sequence_length,
                "behaviors": behaviors,
                "target_item": target_item,
                "stratum": (
                    sequence_length_bucket(sequence_length),
                    behaviors[-1],
                    target_popularity_bucket(popularity),
                    behavior_ratio_bucket(
                        behavior_counts["0"] / sequence_length
                    ),
                    behavior_ratio_bucket(
                        behavior_counts["3"] / sequence_length
                    ),
                    behavior_counts["1"] > 0,
                    behavior_counts["4"] > 0,
                ),
            })

    strata = defaultdict(list)
    for index, row in enumerate(rows):
        strata[row["stratum"]].append(index)

    allocations = allocate_valid_counts(strata, valid_ratio, len(rows))
    valid_indices = set()
    for key, indices in strata.items():
        indices.sort(key=lambda index: stable_hash(rows[index]["raw"]))
        valid_indices.update(indices[:allocations[key]])

    test_indices = set(range(len(rows))) - valid_indices
    if valid_indices & test_indices:
        raise RuntimeError("Internal error: valid/test overlap detected.")
    if len(valid_indices) + len(test_indices) != len(rows):
        raise RuntimeError("Internal error: valid/test sample count mismatch.")

    encoded_header = (header + "\n").encode("utf-8")
    with output_valid.open("wb") as fvalid, output_test.open("wb") as ftest:
        fvalid.write(encoded_header)
        ftest.write(encoded_header)
        for index, row in enumerate(rows):
            if index in valid_indices:
                fvalid.write(row["raw"])
            else:
                ftest.write(row["raw"])

    print(f"Train: samples={train_rows}")
    print_summary(
        "Valid",
        summarize(rows, sorted(valid_indices), train_target_counts),
    )
    print_summary(
        "Test ",
        summarize(rows, sorted(test_indices), train_target_counts),
    )
    print(f"Train copied to: {output_train}")
    print(f"Valid saved to:  {output_valid}")
    print(f"Test saved to:   {output_test}")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Prepare MBHT IJCAI train/valid/test files using deterministic "
            "stratification of the original test set."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Original ijcai_beh directory or ijcai_beh.zip.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output directory.",
    )
    parser.add_argument(
        "--valid-ratio",
        type=float,
        default=0.5,
        help="Fraction of original test samples assigned to validation (default: 0.5).",
    )
    parser.add_argument(
        "--output-prefix",
        default="mbht_ijcai",
        help="Output dataset filename prefix (default: mbht_ijcai).",
    )
    parser.add_argument("--train-name", default=DEFAULT_TRAIN_NAME)
    parser.add_argument("--test-name", default=DEFAULT_TEST_NAME)
    args = parser.parse_args()

    if not 0.0 < args.valid_ratio < 1.0:
        raise ValueError("--valid-ratio must be strictly between 0 and 1.")

    prepare_dataset(
        source=Path(args.input),
        output_dir=Path(args.output),
        valid_ratio=args.valid_ratio,
        output_prefix=args.output_prefix,
        train_name=args.train_name,
        test_name=args.test_name,
    )


if __name__ == "__main__":
    main()
