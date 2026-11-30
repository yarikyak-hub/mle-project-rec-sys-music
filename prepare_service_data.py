"""Prepare a compact SQLite recommendation store from project Parquet files."""

import argparse
import json
import os
import sqlite3
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


BATCH_ROWS = 100_000


def copy_lists(connection, source, table, key_column, item_column, list_size,
               score_column=None):
    parquet = pq.ParquetFile(source)
    columns = [key_column, item_column, "rank"]
    if score_column:
        columns.append(score_column)

    rows_written = 0
    lists_written = 0
    previous_key = None
    started = time.perf_counter()
    placeholders = "?, ?, ?" if score_column else "?, ?"
    insert_sql = f"INSERT INTO {table} VALUES ({placeholders})"

    try:
        total_rows = parquet.metadata.num_rows
        if total_rows == 0 or total_rows % list_size:
            raise ValueError(f"Unexpected number of rows in {source.name}")

        for batch in parquet.iter_batches(
            batch_size=BATCH_ROWS, columns=columns, use_threads=False
        ):
            keys = batch.column(0).to_numpy(zero_copy_only=False)
            items = batch.column(1).to_numpy(zero_copy_only=False)
            ranks = batch.column(2).to_numpy(zero_copy_only=False)

            if len(keys) % list_size:
                raise ValueError(f"Incomplete recommendation list: {source.name}")
            if np.any(keys[1:] < keys[:-1]):
                raise ValueError(f"Rows must be grouped by ascending ID: {source.name}")
            if previous_key is not None and int(keys[0]) <= previous_key:
                raise ValueError(f"An ID is split between batches: {source.name}")

            order = np.lexsort((ranks, keys))
            grouped_keys = keys[order].reshape(-1, list_size)
            grouped_ranks = ranks[order].reshape(-1, list_size)
            if not np.all(grouped_keys == grouped_keys[:, :1]):
                raise ValueError(f"Unexpected list length: {source.name}")
            if not np.all(grouped_ranks == np.arange(1, list_size + 1)):
                raise ValueError(f"Invalid ranks: {source.name}")
            unique_keys = grouped_keys[:, 0]
            if np.any(unique_keys[1:] <= unique_keys[:-1]):
                raise ValueError(f"Duplicate IDs: {source.name}")

            grouped_items = np.asarray(items[order], dtype="<i8").reshape(
                -1, list_size
            )

            if score_column:
                scores = batch.column(3).to_numpy(zero_copy_only=False)
                grouped_scores = np.asarray(scores[order], dtype="<f4").reshape(
                    -1, list_size
                )
                if not np.isfinite(grouped_scores).all():
                    raise ValueError(f"Non-finite scores: {source.name}")
                if np.any(grouped_items == unique_keys[:, None]):
                    raise ValueError("A track occurs among its own neighbors")
                records = (
                    (int(key), item_row.tobytes(), score_row.tobytes())
                    for key, item_row, score_row in zip(
                        unique_keys, grouped_items, grouped_scores
                    )
                )
            else:
                records = (
                    (int(key), item_row.tobytes())
                    for key, item_row in zip(unique_keys, grouped_items)
                )

            with connection:
                connection.executemany(insert_sql, records)

            previous_key = int(keys[-1])
            rows_written += len(keys)
            lists_written += len(unique_keys)
            print(
                f"\r{source.name}: {rows_written:,}/{total_rows:,} rows; "
                f"{lists_written:,} lists",
                end="", flush=True
            )

        if rows_written != total_rows:
            raise ValueError(f"Not all rows were written: {source.name}")
    finally:
        parquet.close()

    print(f"\nCompleted in {(time.perf_counter() - started) / 60:.2f} min")
    return lists_written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path,
                        default=Path("data/service/recommendations.sqlite"))
    parser.add_argument("--force", action="store_true",
                        help="Replace an existing store after a successful build")
    args = parser.parse_args()

    sources = {
        "offline": args.artifacts_dir / "recommendations.parquet",
        "similar": args.artifacts_dir / "similar.parquet",
        "popular": args.artifacts_dir / "top_popular.parquet",
    }
    for path in sources.values():
        if not path.is_file():
            raise FileNotFoundError(path.resolve())

    output = args.output.resolve()
    if output.exists() and not args.force:
        print(f"Store already exists: {output}")
        print("Use --force only if a rebuild is required.")
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".part")
    if temporary.exists():
        temporary.unlink()
    journal = Path(str(temporary) + "-journal")
    if journal.exists():
        journal.unlink()

    started = time.perf_counter()
    connection = sqlite3.connect(temporary)
    try:
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute("PRAGMA cache_size=-16384")
        connection.executescript("""
            CREATE TABLE offline (
                user_id INTEGER PRIMARY KEY,
                track_ids BLOB NOT NULL
            );
            CREATE TABLE similar (
                track_id INTEGER PRIMARY KEY,
                track_ids BLOB NOT NULL,
                scores BLOB NOT NULL
            );
            CREATE TABLE popular (
                rank INTEGER PRIMARY KEY,
                track_id INTEGER NOT NULL UNIQUE
            );
            CREATE TABLE metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
        """)

        user_count = copy_lists(
            connection, sources["offline"], "offline",
            "user_id", "track_id", 100
        )
        item_count = copy_lists(
            connection, sources["similar"], "similar",
            "track_id", "similar_track_id", 10, "score"
        )

        popular = pq.read_table(
            sources["popular"], columns=["rank", "track_id"]
        ).to_pydict()
        popular_rows = sorted(zip(popular["rank"], popular["track_id"]))
        if [r for r, _ in popular_rows] != list(range(1, 101)):
            raise ValueError("Expected popular recommendations with ranks 1..100")

        metadata = {
            "format_version": "1",
            "track_ids_dtype": "<i8",
            "similar_scores_dtype": "<f4",
            "offline_k": "100",
            "similar_k": "10",
            "offline_users": str(user_count),
            "similar_tracks": str(item_count),
            "sources": json.dumps({
                key: {"name": path.name, "bytes": path.stat().st_size}
                for key, path in sources.items()
            }),
        }
        with connection:
            connection.executemany("INSERT INTO popular VALUES (?, ?)", popular_rows)
            connection.executemany("INSERT INTO metadata VALUES (?, ?)", metadata.items())
    finally:
        connection.close()

    os.replace(temporary, output)
    print(f"\nStore: {output}")
    print(f"Offline users: {user_count:,}")
    print(f"Tracks with neighbors: {item_count:,}")
    print(f"Popular tracks: {len(popular_rows)}")
    print(f"Store size: {output.stat().st_size / 1024**3:.2f} GiB")
    print(f"Total time: {(time.perf_counter() - started) / 60:.2f} min")


if __name__ == "__main__":
    main()
