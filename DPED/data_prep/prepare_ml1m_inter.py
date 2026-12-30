#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert the official MovieLens-1M files into three RecBole benchmark files.

The input directory must contain the original GroupLens files:

* movies.dat: MovieID::Title::Genres
* ratings.dat: UserID::MovieID::Rating::Timestamp
* users.dat:   UserID::Gender::Age::Occupation::Zip-code

For every user, interactions are sorted chronologically.  The final interaction
is used as the test target, the penultimate interaction as the validation
target, and the earlier interactions generate next-item training examples.
Histories are left-truncated to ``--max_seq_length`` most recent items.

The generated files use the pre-split sequential format expected by RecBole
when ``benchmark_filename: [train, valid, test]`` is enabled:

    session_id:token  item_id_list:token_seq  item_id:token

The synthetic session_id is unique across all three files.  This is important
for the teacher-artifact lookup protocol used by the RCE-KD/DPED experiments.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple


Interaction = Tuple[int, int, float, int]
HEADER = "session_id:token\titem_id_list:token_seq\titem_id:token\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare chronological train/valid/test .inter files from the "
            "official MovieLens-1M movies.dat, ratings.dat and users.dat."
        )
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        required=True,
        help="Directory containing movies.dat, ratings.dat and users.dat.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Directory in which the three .inter files will be written.",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="ml-1m_org",
        help="Output filename prefix (default: ml-1m_org).",
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=200,
        help="Maximum retained history length (default: 200).",
    )
    parser.add_argument(
        "--min_user_interactions",
        type=int,
        default=4,
        help=(
            "Minimum retained interactions per user. Four are required to "
            "produce at least one train, one valid and one test sample."
        ),
    )
    parser.add_argument(
        "--min_rating",
        type=float,
        default=0.0,
        help=(
            "Optional rating threshold. The default 0 keeps every rating and "
            "treats it as implicit feedback."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow existing output files to be replaced.",
    )
    return parser.parse_args()


def require_input_files(input_dir: Path) -> Dict[str, Path]:
    paths = {
        name: input_dir / name
        for name in ("movies.dat", "ratings.dat", "users.dat")
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required MovieLens-1M files: {}".format(
                ", ".join(missing)
            )
        )
    return paths


def load_movie_ids(path: Path) -> Set[int]:
    movie_ids: Set[int] = set()
    with path.open("r", encoding="latin-1", newline="") as source:
        for line_number, raw_line in enumerate(source, start=1):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("::", 2)
            if len(parts) != 3:
                raise ValueError(
                    f"Invalid movies.dat row at line {line_number}: {line!r}"
                )
            try:
                movie_id = int(parts[0])
            except ValueError as error:
                raise ValueError(
                    f"Invalid MovieID at movies.dat line {line_number}."
                ) from error
            if movie_id in movie_ids:
                raise ValueError(f"Duplicate MovieID in movies.dat: {movie_id}")
            movie_ids.add(movie_id)
    if not movie_ids:
        raise ValueError("movies.dat contains no movies.")
    return movie_ids


def load_user_ids(path: Path) -> Set[int]:
    user_ids: Set[int] = set()
    with path.open("r", encoding="latin-1", newline="") as source:
        for line_number, raw_line in enumerate(source, start=1):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("::", 4)
            if len(parts) != 5:
                raise ValueError(
                    f"Invalid users.dat row at line {line_number}: {line!r}"
                )
            try:
                user_id = int(parts[0])
            except ValueError as error:
                raise ValueError(
                    f"Invalid UserID at users.dat line {line_number}."
                ) from error
            if user_id in user_ids:
                raise ValueError(f"Duplicate UserID in users.dat: {user_id}")
            user_ids.add(user_id)
    if not user_ids:
        raise ValueError("users.dat contains no users.")
    return user_ids


def load_ratings(
    path: Path,
    known_users: Set[int],
    known_movies: Set[int],
    min_rating: float,
) -> Tuple[Dict[int, List[Interaction]], int, int]:
    interactions: Dict[int, List[Interaction]] = defaultdict(list)
    raw_count = 0
    retained_count = 0

    with path.open("r", encoding="latin-1", newline="") as source:
        for line_number, raw_line in enumerate(source, start=1):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("::")
            if len(parts) != 4:
                raise ValueError(
                    f"Invalid ratings.dat row at line {line_number}: {line!r}"
                )
            try:
                user_id = int(parts[0])
                movie_id = int(parts[1])
                rating = float(parts[2])
                timestamp = int(parts[3])
            except ValueError as error:
                raise ValueError(
                    f"Invalid numeric value at ratings.dat line {line_number}."
                ) from error

            raw_count += 1
            if user_id not in known_users:
                raise ValueError(
                    f"ratings.dat references unknown UserID {user_id}."
                )
            if movie_id not in known_movies:
                raise ValueError(
                    f"ratings.dat references unknown MovieID {movie_id}."
                )
            if not math.isfinite(rating):
                raise ValueError(
                    f"Non-finite rating at ratings.dat line {line_number}."
                )
            if rating < min_rating:
                continue

            # line_number provides a deterministic tie-break for equal timestamps.
            interactions[user_id].append(
                (timestamp, line_number, rating, movie_id)
            )
            retained_count += 1

    if retained_count == 0:
        raise ValueError("No ratings remain after applying --min_rating.")
    for user_id in interactions:
        interactions[user_id].sort(key=lambda row: (row[0], row[1]))
    return interactions, raw_count, retained_count


def truncate_history(items: Sequence[int], max_seq_length: int) -> Sequence[int]:
    return items[-max_seq_length:]


def format_row(session_id: str, history: Sequence[int], target: int) -> str:
    if not history:
        raise ValueError(f"Empty history for session {session_id}.")
    return "{}\t{}\t{}\n".format(
        session_id,
        " ".join(str(item) for item in history),
        target,
    )


def write_splits(
    interactions: Dict[int, List[Interaction]],
    output_paths: Dict[str, Path],
    max_seq_length: int,
    min_user_interactions: int,
) -> Dict[str, object]:
    temp_paths = {
        split: path.with_name(path.name + ".tmp")
        for split, path in output_paths.items()
    }
    handles = {}
    sample_counts = {"train": 0, "valid": 0, "test": 0}
    retained_users = 0
    dropped_users = 0
    train_seen_items: Set[int] = set()
    valid_targets: List[int] = []
    test_targets: List[int] = []

    try:
        for split, path in temp_paths.items():
            handles[split] = path.open("w", encoding="utf-8", newline="")
            handles[split].write(HEADER)

        for user_id in sorted(interactions):
            rows = interactions[user_id]
            if len(rows) < min_user_interactions:
                dropped_users += 1
                continue

            retained_users += 1
            items = [row[3] for row in rows]
            item_count = len(items)

            # Training targets end before the two leave-one-out targets.
            for target_index in range(1, item_count - 2):
                history = truncate_history(
                    items[:target_index], max_seq_length
                )
                target = items[target_index]
                session_id = f"u{user_id}_tr{target_index}"
                handles["train"].write(
                    format_row(session_id, history, target)
                )
                train_seen_items.update(history)
                train_seen_items.add(target)
                sample_counts["train"] += 1

            valid_target_index = item_count - 2
            valid_history = truncate_history(
                items[:valid_target_index], max_seq_length
            )
            valid_target = items[valid_target_index]
            handles["valid"].write(
                format_row(f"u{user_id}_valid", valid_history, valid_target)
            )
            valid_targets.append(valid_target)
            sample_counts["valid"] += 1

            test_target_index = item_count - 1
            test_history = truncate_history(
                items[:test_target_index], max_seq_length
            )
            test_target = items[test_target_index]
            handles["test"].write(
                format_row(f"u{user_id}_test", test_history, test_target)
            )
            test_targets.append(test_target)
            sample_counts["test"] += 1
    except Exception:
        for handle in handles.values():
            handle.close()
        for path in temp_paths.values():
            path.unlink(missing_ok=True)
        raise
    else:
        for handle in handles.values():
            handle.close()
        if sample_counts["train"] == 0:
            for path in temp_paths.values():
                path.unlink(missing_ok=True)
            raise ValueError("The split produced no training samples.")
        if sample_counts["valid"] == 0 or sample_counts["test"] == 0:
            for path in temp_paths.values():
                path.unlink(missing_ok=True)
            raise ValueError(
                "The split produced an empty validation/test file."
            )
        for split in ("train", "valid", "test"):
            temp_paths[split].replace(output_paths[split])

    valid_cold = sum(target not in train_seen_items for target in valid_targets)
    test_cold = sum(target not in train_seen_items for target in test_targets)
    return {
        "sample_counts": sample_counts,
        "retained_users": retained_users,
        "dropped_users": dropped_users,
        "train_seen_items": len(train_seen_items),
        "valid_cold_targets": valid_cold,
        "test_cold_targets": test_cold,
    }


def validate_options(args: argparse.Namespace) -> None:
    if not args.dataset_name or any(
        char.isspace() for char in args.dataset_name
    ):
        raise ValueError("--dataset_name must be a non-empty token.")
    if args.max_seq_length <= 0:
        raise ValueError("--max_seq_length must be positive.")
    if args.min_user_interactions < 4:
        raise ValueError("--min_user_interactions must be at least 4.")
    if not math.isfinite(args.min_rating):
        raise ValueError("--min_rating must be finite.")


def main() -> None:
    args = parse_args()
    validate_options(args)
    input_paths = require_input_files(args.input_dir)

    output_paths = {
        split: args.output_dir / f"{args.dataset_name}.{split}.inter"
        for split in ("train", "valid", "test")
    }
    existing = [str(path) for path in output_paths.values() if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Output files already exist; pass --overwrite to replace them: {}"
            .format(", ".join(existing))
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    movie_ids = load_movie_ids(input_paths["movies.dat"])
    user_ids = load_user_ids(input_paths["users.dat"])
    interactions, raw_count, retained_count = load_ratings(
        path=input_paths["ratings.dat"],
        known_users=user_ids,
        known_movies=movie_ids,
        min_rating=args.min_rating,
    )
    statistics = write_splits(
        interactions=interactions,
        output_paths=output_paths,
        max_seq_length=args.max_seq_length,
        min_user_interactions=args.min_user_interactions,
    )

    counts = statistics["sample_counts"]
    print("MovieLens-1M conversion completed.")
    print(f"Input users: {len(user_ids):,}")
    print(f"Input movies: {len(movie_ids):,}")
    print(f"Raw ratings: {raw_count:,}")
    print(f"Ratings retained by threshold: {retained_count:,}")
    print(f"Users retained: {statistics['retained_users']:,}")
    print(f"Users dropped: {statistics['dropped_users']:,}")
    print(
        "Output samples: train={:,}, valid={:,}, test={:,}".format(
            counts["train"], counts["valid"], counts["test"]
        )
    )
    print(f"Items observed in training: {statistics['train_seen_items']:,}")
    print(
        "Cold validation/test targets relative to train: {}/{}".format(
            statistics["valid_cold_targets"],
            statistics["test_cold_targets"],
        )
    )
    for split in ("train", "valid", "test"):
        print(f"{split}: {output_paths[split]}")


if __name__ == "__main__":
    main()
