from __future__ import annotations

import subprocess
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path

import psycopg

from ragdel.adapters.base import Adapter
from ragdel.adapters.dockerutil import docker, host_port, remove, snapshot
from ragdel.data import Record

_IMAGE = "pgvector/pgvector:pg17"
_DATA = "/var/lib/postgresql/data"


def _vec(v: Sequence[float]) -> str:
    return "[" + ",".join(f"{x:.9g}" for x in v) + "]"


class PgVectorDocker(Adapter):
    name = "pgvector"
    store = "postgres 17 + pgvector (docker, defaults)"

    def setup(self) -> None:
        self.container = f"ragdel-pg-{uuid.uuid4().hex[:8]}"
        docker("run", "-d", "--name", self.container, "-e", "POSTGRES_PASSWORD=ragdel", "-p", "127.0.0.1::5432", _IMAGE)
        self._wait_ready()

    def _wait_ready(self) -> None:
        self.port = host_port(self.container, 5432)
        for _ in range(60):
            ok = subprocess.run(
                ["docker", "exec", self.container, "pg_isready", "-U", "postgres"], capture_output=True
            ).returncode
            if ok == 0:
                try:
                    psycopg.connect(self._dsn(), connect_timeout=2).close()
                    return
                except psycopg.OperationalError:
                    pass
            time.sleep(1)
        raise RuntimeError("postgres did not become ready")

    def _dsn(self) -> str:
        return f"host=127.0.0.1 port={self.port} user=postgres password=ragdel dbname=postgres"

    def teardown(self) -> None:
        remove(self.container)

    def open(self) -> None:
        self.conn = psycopg.connect(self._dsn(), autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        self.conn.execute(
            f"CREATE TABLE IF NOT EXISTS items (rid text PRIMARY KEY, body text, embedding vector({self.dim}))"
        )

    def close(self) -> None:
        self.conn.close()
        docker("restart", self.container)
        self._wait_ready()

    def insert(self, records: Sequence[Record], vectors: Sequence[list[float]]) -> None:
        with self.conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO items (rid, body, embedding) VALUES (%s, %s, %s::vector)",
                [(r.rid, r.text, _vec(v)) for r, v in zip(records, vectors, strict=True)],
            )

    def delete(self, rids: Sequence[str]) -> str:
        self.conn.execute("DELETE FROM items WHERE rid = ANY(%s)", (list(rids),))
        return "DELETE FROM items WHERE rid = ANY(...)"

    def get_by_id(self, rids: Sequence[str]) -> set[str]:
        return {row[0] for row in self.conn.execute("SELECT rid FROM items WHERE rid = ANY(%s)", (list(rids),))}

    def search(self, vector: list[float], k: int) -> list[str]:
        rows = self.conn.execute(
            "SELECT rid FROM items ORDER BY embedding <-> %s::vector LIMIT %s", (_vec(vector), k)
        )
        return [row[0] for row in rows]

    def flush(self) -> None:
        self.conn.execute("CHECKPOINT")

    def maintenance_steps(self) -> list[tuple[str, Callable[[], None]]]:
        return [
            ("vacuum", lambda: self.conn.execute("VACUUM items")),
            ("vacuum_full", lambda: self.conn.execute("VACUUM FULL items")),
        ]

    def raw_root(self) -> Path:
        return snapshot(self.container, _DATA, self.workdir / "pgdata_snapshot")


class PgVectorUncompressed(PgVectorDocker):
    """Probe-visibility variant: TOAST compression off so long values are byte-scannable."""

    name = "pgvector-uncompressed"
    store = "postgres 17 + pgvector (docker, body STORAGE EXTERNAL)"

    def open(self) -> None:
        super().open()
        self.conn.execute("ALTER TABLE items ALTER COLUMN body SET STORAGE EXTERNAL")
