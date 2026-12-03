"""Delta Lake source table (delta-rs, copy-on-write deletes) with change data feed on."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import pyarrow as pa
from deltalake import DeltaTable, write_deltalake

from ragdel.data import Record

COLUMNS = ["doc_id", "user_email", "kind", "body"]


class DeltaSource:
    """
    The system of record. Rows are keyed by ``doc_id`` and deleted by person (``user_email``),
    the way a request to delete someone's records arrives.
    """

    def __init__(self, root: Path) -> None:
        self.root = root

    def seed(self, records: Sequence[Record]) -> None:
        table = pa.table(
            {
                "doc_id": [r.rid for r in records],
                "user_email": [r.email for r in records],
                "kind": [r.kind for r in records],
                "body": [r.text for r in records],
            }
        )
        write_deltalake(str(self.root), table, configuration={"delta.enableChangeDataFeed": "true"})

    def table(self, version: int | None = None) -> DeltaTable:
        return DeltaTable(str(self.root), version=version)

    def version(self) -> int:
        return self.table().version()

    def delete_subjects(self, emails: Sequence[str]) -> str:
        predicate = "user_email IN (" + ", ".join(f"'{e}'" for e in emails) + ")"
        self.table().delete(predicate)
        return "DeltaTable.delete(\"user_email IN (...)\")"

    def rows(self, version: int | None = None) -> list[dict[str, Any]]:
        return self.table(version).to_pyarrow_table(columns=COLUMNS).to_pylist()

    def changes(self, start: int, end: int) -> list[dict[str, Any]]:
        reader = self.table().load_cdf(starting_version=start, ending_version=end)
        return pa.table(reader.read_all()).to_pylist()

    def time_travel_ids(self, version: int = 0) -> set[str]:
        """Rows readable through time travel. Empty when the old files are gone."""
        try:
            return {row["doc_id"] for row in self.rows(version)}
        except Exception:
            return set()

    def live_files(self) -> set[str]:
        out = set()
        for uri in self.table().file_uris():
            path = Path(unquote(urlparse(uri).path)) if "://" in uri else Path(uri)
            out.add(str(path.resolve().relative_to(self.root.resolve())))
        return out

    def info(self) -> dict[str, Any]:
        protocol = self.table().protocol()
        return {
            "engine": "delta-rs (copy-on-write deletes, no deletion vectors)",
            "min_reader_version": protocol.min_reader_version,
            "min_writer_version": protocol.min_writer_version,
            "writer_features": protocol.writer_features,
        }

    def _vacuum(self) -> None:
        self.table().vacuum(retention_hours=0, dry_run=False, enforce_retention_duration=False, full=True)

    def _expire_log(self) -> None:
        self.table().alter.set_table_properties({"delta.logRetentionDuration": "interval 0 seconds"})
        self.table().create_checkpoint()
        self.table().cleanup_metadata()

    def maintenance_steps(self) -> list[tuple[str, Callable[[], None]]]:
        return [
            ("delta_vacuum_0h", self._vacuum),
            ("delta_checkpoint_and_log_cleanup", self._expire_log),
        ]

    def classify(self, rel: str, live: set[str]) -> str:
        if rel.startswith("_delta_log/"):
            if rel.endswith(".json"):
                return "delta_log_json"
            if "checkpoint" in rel and rel.endswith(".parquet"):
                return "delta_checkpoint"
            return "delta_log_other"
        if rel.rsplit("/", 1)[-1].startswith("."):
            return "delta_other"  # Hadoop checksum (.crc) side files
        if rel.startswith("deletion_vector_") and rel.endswith(".bin"):
            return "delta_deletion_vector"
        if rel.startswith("_change_data/"):
            return "delta_change_data"
        if rel.endswith(".parquet"):
            return "delta_live_data" if rel in live else "delta_removed_data"
        return "delta_other"
