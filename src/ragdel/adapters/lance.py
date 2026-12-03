from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import timedelta

import lancedb

from ragdel.adapters.base import Adapter
from ragdel.data import Record

_TBL = "ragdel"


def _in_list(rids: Sequence[str]) -> str:
    return ", ".join("'" + r.replace("'", "''") + "'" for r in rids)


class LanceDB(Adapter):
    name = "lancedb"
    store = "lancedb"

    def open(self) -> None:
        self.db = lancedb.connect(str(self.workdir))
        self.tbl = self.db.open_table(_TBL) if _TBL in self.db.table_names() else None

    def close(self) -> None:
        self.tbl = None
        self.db = None

    def insert(self, records: Sequence[Record], vectors: Sequence[list[float]]) -> None:
        rows = [{"rid": r.rid, "text": r.text, "vector": v} for r, v in zip(records, vectors, strict=True)]
        if self.tbl is None:
            self.tbl = self.db.create_table(_TBL, data=rows)
        else:
            self.tbl.add(rows)

    def delete(self, rids: Sequence[str]) -> str:
        self.tbl.delete(f"rid IN ({_in_list(rids)})")
        return "table.delete(\"rid IN (...)\")"

    def get_by_id(self, rids: Sequence[str]) -> set[str]:
        return set(self.tbl.to_arrow().column("rid").to_pylist()) & set(rids)

    def search(self, vector: list[float], k: int) -> list[str]:
        return [row["rid"] for row in self.tbl.search(vector).limit(k).to_list()]

    def history_get(self, rids: Sequence[str]) -> set[str] | None:
        found: set[str] = set()
        for version in self.tbl.list_versions():
            old = self.db.open_table(_TBL)
            old.checkout(version["version"])
            found |= set(old.to_arrow().column("rid").to_pylist()) & set(rids)
        return found

    def maintenance_steps(self) -> list[tuple[str, Callable[[], None]]]:
        def optimize_now() -> None:
            self.tbl.optimize(cleanup_older_than=timedelta(seconds=0), delete_unverified=True)

        return [("optimize_defaults", lambda: self.tbl.optimize()), ("optimize_cleanup_now", optimize_now)]
