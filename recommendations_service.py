"""FastAPI recommendation service backed by local SQLite stores."""

import os
import sqlite3
from contextlib import asynccontextmanager, closing
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
RECOMMENDATIONS_DB = Path(os.getenv(
    "RECOMMENDATIONS_DB", str(ROOT / "data/service/recommendations.sqlite")
)).resolve()
EVENTS_DB = Path(os.getenv(
    "EVENTS_DB", str(ROOT / "data/service/events.sqlite")
)).resolve()
MAX_ID = 2**63 - 1


def recommendations_connection():
    connection = sqlite3.connect(
        RECOMMENDATIONS_DB.as_uri() + "?mode=ro", uri=True, timeout=30
    )
    connection.execute("PRAGMA query_only=ON")
    connection.execute("PRAGMA cache_size=-4096")
    return connection


def events_connection():
    return sqlite3.connect(EVENTS_DB, timeout=30)


def decode_ids(value):
    return np.frombuffer(value, dtype="<i8").tolist()


@asynccontextmanager
async def lifespan(app):
    if not RECOMMENDATIONS_DB.is_file():
        raise RuntimeError("Run prepare_service_data.py before starting the service")
    if EVENTS_DB == RECOMMENDATIONS_DB:
        raise RuntimeError("Events and recommendations must use separate database files")

    with closing(recommendations_connection()) as connection:
        metadata = dict(connection.execute("SELECT key, value FROM metadata"))
        if metadata.get("format_version") != "1":
            raise RuntimeError("Unsupported recommendation store format")
        for table in ("offline", "similar", "popular"):
            if connection.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() is None:
                raise RuntimeError(f"Empty recommendation table: {table}")

    EVENTS_DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(events_connection()) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                track_id INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT
                    (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            );
            CREATE INDEX IF NOT EXISTS events_user_event
                ON events(user_id, event_id DESC);
            CREATE INDEX IF NOT EXISTS events_user_track
                ON events(user_id, track_id);
        """)
        connection.commit()
    yield


app = FastAPI(title="Music recommendations", version="1.0.0", lifespan=lifespan)


class EventInput(BaseModel):
    user_id: int = Field(ge=0, le=MAX_ID)
    track_id: int = Field(ge=0, le=MAX_ID)


class EventOutput(BaseModel):
    event_id: int
    user_id: int
    track_id: int


class RecommendationOutput(BaseModel):
    user_id: int
    recs: list[int]
    sources: list[str]
    personal_available: bool
    recent_events: list[int]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/events", response_model=EventOutput, status_code=201)
def add_event(event: EventInput):
    # Unknown track IDs are accepted; they may have no ALS neighbors.
    with closing(events_connection()) as connection:
        with connection:
            cursor = connection.execute(
                "INSERT INTO events(user_id, track_id) VALUES (?, ?)",
                (event.user_id, event.track_id)
            )
            event_id = cursor.lastrowid
    return EventOutput(event_id=event_id, user_id=event.user_id, track_id=event.track_id)


@app.get("/recommendations", response_model=RecommendationOutput)
def recommend(
    user_id: int = Query(..., ge=0, le=MAX_ID),
    k: int = Query(10, ge=1, le=100),
):
    with closing(events_connection()) as connection:
        with connection:
            # Both reads use the same snapshot of the user's event history.
            connection.execute("BEGIN")
            recent = [row[0] for row in connection.execute(
                "SELECT track_id FROM events WHERE user_id = ? "
                "ORDER BY event_id DESC LIMIT 3", (user_id,)
            )]
            seen = {row[0] for row in connection.execute(
                "SELECT DISTINCT track_id FROM events WHERE user_id = ?", (user_id,)
            )}

    with closing(recommendations_connection()) as connection:
        row = connection.execute(
            "SELECT track_ids FROM offline WHERE user_id = ?", (user_id,)
        ).fetchone()
        personal_available = row is not None
        offline = decode_ids(row[0]) if row else []
        popular = [row[0] for row in connection.execute(
            "SELECT track_id FROM popular ORDER BY rank"
        )]

        neighbor_scores = {}
        for track_id in recent:
            row = connection.execute(
                "SELECT track_ids, scores FROM similar WHERE track_id = ?",
                (track_id,)
            ).fetchone()
            if row is None:
                continue
            ids = decode_ids(row[0])
            scores = np.frombuffer(row[1], dtype="<f4")
            for candidate, score in zip(ids, scores):
                if candidate == track_id or candidate in seen:
                    continue
                score = float(score)
                neighbor_scores[candidate] = max(
                    neighbor_scores.get(candidate, float("-inf")), score
                )

    online = sorted(neighbor_scores, key=lambda item: (-neighbor_scores[item], item))
    offline = [item for item in offline if item not in seen]
    recs, sources = [], []
    selected = set(seen)
    positions = [0, 0]
    lists = [online, offline]
    names = ["online", "offline"]

    # Alternate successful additions, skipping duplicates within each source.
    while len(recs) < k:
        added = False
        for source in (0, 1):
            while (positions[source] < len(lists[source])
                   and lists[source][positions[source]] in selected):
                positions[source] += 1
            if positions[source] < len(lists[source]):
                item = lists[source][positions[source]]
                positions[source] += 1
                recs.append(item)
                sources.append(names[source])
                selected.add(item)
                added = True
                if len(recs) == k:
                    break
        if not added:
            break

    for item in popular:
        if len(recs) == k:
            break
        if item not in selected:
            recs.append(item)
            sources.append("popular")
            selected.add(item)

    return RecommendationOutput(
        user_id=user_id, recs=recs, sources=sources,
        personal_available=personal_available, recent_events=recent
    )
