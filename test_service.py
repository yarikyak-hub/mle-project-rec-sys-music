"""Local HTTP integration tests for the recommendation service."""

import argparse
import logging
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent


def ids_from_blob(value):
    return np.frombuffer(value, dtype="<i8").tolist()


def check_response(data, user_id, k):
    assert data["user_id"] == user_id, "Unexpected user_id"
    assert len(data["recs"]) == k, "Unexpected number of recommendations"
    assert len(data["sources"]) == k, "Sources and recommendations differ in length"
    assert len(set(data["recs"])) == k, "Duplicate recommendations"
    assert all(isinstance(item, int) for item in data["recs"])
    assert set(data["sources"]) <= {"online", "offline", "popular"}


def choose_personal_user(store, events):
    # Use only a user with no pre-existing online history.
    for user_id, blob in store.execute(
        "SELECT user_id, track_ids FROM offline ORDER BY user_id LIMIT 10000"
    ):
        if events.execute(
            "SELECT 1 FROM events WHERE user_id = ? LIMIT 1", (user_id,)
        ).fetchone():
            continue
        offline = ids_from_blob(blob)
        event_tracks = []
        for track_id in offline[:20]:
            if store.execute(
                "SELECT 1 FROM similar WHERE track_id = ?", (track_id,)
            ).fetchone():
                event_tracks.append(track_id)
            if len(event_tracks) == 4:
                break
        if len(event_tracks) != 4:
            continue

        seen = set(event_tracks)
        scores = {}
        for track_id in event_tracks[-3:]:
            row = store.execute(
                "SELECT track_ids, scores FROM similar WHERE track_id = ?",
                (track_id,)
            ).fetchone()
            for neighbor, score in zip(
                ids_from_blob(row[0]), np.frombuffer(row[1], dtype="<f4")
            ):
                if neighbor in seen or neighbor == track_id:
                    continue
                scores[neighbor] = max(scores.get(neighbor, float("-inf")), float(score))
        online = sorted(scores, key=lambda item: (-scores[item], item))
        if online and len([item for item in offline if item not in seen]) >= 10:
            return user_id, offline, event_tracks, online
    raise RuntimeError("No suitable test user among the first 10000 users")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--recommendations-db", type=Path, default=Path(os.getenv(
        "RECOMMENDATIONS_DB", str(ROOT / "data/service/recommendations.sqlite")
    )))
    parser.add_argument("--events-db", type=Path, default=Path(os.getenv(
        "EVENTS_DB", str(ROOT / "data/service/events.sqlite")
    )))
    parser.add_argument("--log-file", type=Path, default=ROOT / "test_service.log")
    args = parser.parse_args()

    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("service_tests")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in [logging.StreamHandler(sys.stdout),
                    logging.FileHandler(args.log_file, mode="w", encoding="utf-8")]:
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    created_events = []
    exit_code = 0
    base_url = args.base_url.rstrip("/")

    try:
        if not args.recommendations_db.is_file() or not args.events_db.is_file():
            raise FileNotFoundError("Prepare the recommendation store and start the service first")

        with requests.Session() as session, closing(sqlite3.connect(
            args.recommendations_db.resolve().as_uri() + "?mode=ro", uri=True
        )) as store, closing(sqlite3.connect(
            args.events_db.resolve().as_uri() + "?mode=ro", uri=True, timeout=30
        )) as events:
            response = session.get(base_url + "/health", timeout=30)
            response.raise_for_status()
            assert response.json()["status"] == "ok"
            logger.info("Health check: PASS")

            popular = [row[0] for row in store.execute(
                "SELECT track_id FROM popular ORDER BY rank LIMIT 10"
            )]
            unknown_user = store.execute(
                "SELECT MAX(user_id) FROM offline"
            ).fetchone()[0] + 1_000_000
            while events.execute(
                "SELECT 1 FROM events WHERE user_id = ? LIMIT 1", (unknown_user,)
            ).fetchone():
                unknown_user += 1

            def get_recommendations(user_id):
                result = session.get(
                    base_url + "/recommendations",
                    params={"user_id": user_id, "k": 10}, timeout=30
                )
                result.raise_for_status()
                data = result.json()
                check_response(data, user_id, 10)
                return data

            data = get_recommendations(unknown_user)
            assert data["personal_available"] is False
            assert data["recent_events"] == []
            assert data["recs"] == popular, "Popular fallback differs from stored top-10"
            assert data["sources"] == ["popular"] * 10
            logger.info("TEST 1: no personal recommendations -- PASS; response=%s", data)

            user_id, offline, event_tracks, online = choose_personal_user(store, events)
            data = get_recommendations(user_id)
            assert data["personal_available"] is True
            assert data["recent_events"] == []
            assert data["recs"] == offline[:10], "Offline order was not preserved"
            assert data["sources"] == ["offline"] * 10
            logger.info("TEST 2: personal recommendations, no online history -- PASS; response=%s", data)

            for track_id in event_tracks:
                result = session.post(
                    base_url + "/events",
                    json={"user_id": user_id, "track_id": track_id}, timeout=30
                )
                result.raise_for_status()
                event = result.json()
                created_events.append((event["event_id"], user_id, track_id))
                assert result.status_code == 201
                assert event["user_id"] == user_id and event["track_id"] == track_id
                # Confirm that cleanup targets the same local database as the server.
                assert events.execute(
                    "SELECT 1 FROM events WHERE event_id = ? AND user_id = ? AND track_id = ?",
                    created_events[-1]
                ).fetchone(), "Test and server must use the same events database"

            data = get_recommendations(user_id)
            assert data["personal_available"] is True
            assert data["recent_events"] == list(reversed(event_tracks[-3:]))
            assert not set(event_tracks).intersection(data["recs"]), "History tracks were recommended"
            assert data["sources"][0] == "online" and data["sources"][1] == "offline"
            assert data["recs"][0] == online[0], "Incorrect highest-scoring online candidate"

            seen = set(event_tracks)
            expected_ids, expected_sources, selected = [], [], set(seen)
            online_iter = iter(online)
            offline_iter = iter(offline)
            while len(expected_ids) < 10:
                made_progress = False
                for iterator, source in [(online_iter, "online"), (offline_iter, "offline")]:
                    candidate = next((item for item in iterator if item not in selected), None)
                    if candidate is not None:
                        expected_ids.append(candidate)
                        expected_sources.append(source)
                        selected.add(candidate)
                        made_progress = True
                    if len(expected_ids) == 10:
                        break
                if not made_progress:
                    break
            assert data["recs"] == expected_ids, "Mixing order differs from the documented strategy"
            assert data["sources"] == expected_sources
            assert get_recommendations(user_id) == data, "Repeated request changed the result"
            logger.info("TEST 3: personal recommendations and online history -- PASS; events=%s; response=%s",
                        event_tracks, data)

    except Exception:
        logger.exception("TEST RUN FAILED")
        exit_code = 1
    finally:
        if created_events:
            try:
                with closing(sqlite3.connect(args.events_db, timeout=30)) as connection:
                    with connection:
                        connection.executemany(
                            "DELETE FROM events WHERE event_id = ? AND user_id = ? AND track_id = ?",
                            created_events
                        )
                logger.info("Cleanup: removed only events created by this test run")
            except Exception:
                logger.exception("Test event cleanup failed")
                exit_code = 1

    if exit_code == 0:
        logger.info("ALL 3 SCENARIOS PASSED")
    logger.info("Log file: %s", args.log_file.resolve())
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
