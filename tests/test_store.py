from __future__ import annotations

import sqlite3
import threading
from typing import TYPE_CHECKING

import numpy as np
import pytest

from lazyrate.embeddings import StoredEmbedding
from lazyrate.store import RatingStore

if TYPE_CHECKING:
    from pathlib import Path

ITERATION_COUNT = 200
EMBEDDING_BATCH_SIZE = 32
MODEL_NAME = "test-model"


def use_rollback_journal(store: RatingStore) -> None:
    """What SQLite does on a network share (SMB, NFS): WAL is refused, the journal stays in "delete" mode."""
    store._connection.execute("PRAGMA journal_mode=DELETE")


@pytest.fixture
def network_share_like_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(RatingStore, "_switch_to_write_ahead_log", use_rollback_journal)
    monkeypatch.setattr(RatingStore, "_BUSY_TIMEOUT_SECONDS", 0)
    return tmp_path / RatingStore.DEFAULT_FILE_NAME


def build_embeddings(batch_index: int) -> list[StoredEmbedding]:
    return [
        StoredEmbedding(
            relative_path=f"{batch_index}/{photo_index}.jpg",
            size_bytes=1,
            modified_timestamp_utc=0.0,
            model_name=MODEL_NAME,
            vector=np.ones(512, dtype=np.float32),
        )
        for photo_index in range(EMBEDDING_BATCH_SIZE)
    ]


def save_embedding_batches(database_path: Path, errors: list[sqlite3.OperationalError]) -> None:
    store = RatingStore(database_path)
    try:
        for batch_index in range(ITERATION_COUNT):
            store.save_embeddings(build_embeddings(batch_index))
    except sqlite3.OperationalError as error:
        errors.append(error)
    finally:
        store.close()


def rate_and_read(database_path: Path, errors: list[sqlite3.OperationalError]) -> None:
    store = RatingStore(database_path)
    try:
        for iteration in range(ITERATION_COUNT):
            store.set_rating(relative_path=f"{iteration}.jpg", rating=3)
            store.load_embeddings(MODEL_NAME)
    except sqlite3.OperationalError as error:
        errors.append(error)
    finally:
        store.close()


def test_connections_of_one_process_do_not_lock_each_other_out(network_share_like_database: Path) -> None:
    """Regression: on a NAS the embedding indexer crashed with "database is locked" while the UI rated photos."""
    RatingStore(network_share_like_database).close()
    errors: list[sqlite3.OperationalError] = []
    threads = [
        threading.Thread(target=save_embedding_batches, args=(network_share_like_database, errors)),
        threading.Thread(target=rate_and_read, args=(network_share_like_database, errors)),
    ]

    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    store = RatingStore(network_share_like_database)
    assert len(store.load_ratings()) == ITERATION_COUNT
    assert len(store.load_embeddings(MODEL_NAME)) == ITERATION_COUNT * EMBEDDING_BATCH_SIZE
    store.close()
