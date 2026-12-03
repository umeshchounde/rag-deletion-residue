"""Delta Lake source driven by Spark with deletion vectors on (merge-on-read deletes). Needs the `spark` extra and a JDK."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from ragdel.data import Record
from ragdel.lineage.source import COLUMNS, DeltaSource

_SPARK = None


def spark_session():
    """One local SparkSession per process with Delta, change data feed and deletion vectors on by default."""
    global _SPARK
    if _SPARK is None:
        brew_jdk = Path("/opt/homebrew/opt/openjdk@17")
        if "JAVA_HOME" not in os.environ and brew_jdk.exists():
            os.environ["JAVA_HOME"] = str(brew_jdk)  # keg-only Homebrew JDK on macOS; otherwise use JAVA_HOME or PATH
        from delta import configure_spark_with_delta_pip
        from pyspark.sql import SparkSession

        builder = (
            SparkSession.builder.master("local[1]")
            .appName("ragdel-lineage")
            .config("spark.ui.enabled", "false")
            .config("spark.ui.showConsoleProgress", "false")
            .config("spark.sql.shuffle.partitions", "1")
            .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
            .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
            .config("spark.databricks.delta.properties.defaults.enableChangeDataFeed", "true")
            .config("spark.databricks.delta.properties.defaults.enableDeletionVectors", "true")
            .config("spark.databricks.delta.retentionDurationCheck.enabled", "false")
        )
        _SPARK = configure_spark_with_delta_pip(builder).getOrCreate()
        _SPARK.sparkContext.setLogLevel("ERROR")
    return _SPARK


class SparkDeltaSource(DeltaSource):
    """
    Same table and delete request as DeltaSource, written and deleted through Spark SQL.

    With deletion vectors a DELETE writes a small bitmap file and leaves the original data file live,
    so deleted rows stay on disk until REORG TABLE ... APPLY (PURGE) rewrites the file and VACUUM removes it.
    """

    def __init__(self, root: Path) -> None:
        super().__init__(root.resolve())  # delta.`path` in Spark SQL must be absolute
        self.spark = spark_session()

    @property
    def _ref(self) -> str:
        return f"delta.`{self.root}`"

    def seed(self, records: Sequence[Record]) -> None:
        rows = [(r.rid, r.email, r.kind, r.text) for r in records]
        df = self.spark.createDataFrame(rows, "doc_id string, user_email string, kind string, body string")
        df.coalesce(1).write.format("delta").save(str(self.root))  # one file, so the delete hits a shared file

    def version(self) -> int:
        from delta.tables import DeltaTable

        return DeltaTable.forPath(self.spark, str(self.root)).history(1).collect()[0]["version"]

    def delete_subjects(self, emails: Sequence[str]) -> str:
        self.spark.sql(f"DELETE FROM {self._ref} WHERE user_email IN (" + ", ".join(f"'{e}'" for e in emails) + ")")
        return "spark.sql(\"DELETE FROM delta.`...` WHERE user_email IN (...)\")"

    def rows(self, version: int | None = None) -> list[dict[str, Any]]:
        reader = self.spark.read.format("delta")
        if version is not None:
            reader = reader.option("versionAsOf", version)
        return [r.asDict() for r in reader.load(str(self.root)).select(*COLUMNS).collect()]

    def changes(self, start: int, end: int) -> list[dict[str, Any]]:
        df = (
            self.spark.read.format("delta").option("readChangeFeed", "true")
            .option("startingVersion", start).option("endingVersion", end).load(str(self.root))
        )
        return [r.asDict() for r in df.collect()]

    def live_files(self) -> set[str]:
        out = set()
        for uri in self.spark.read.format("delta").load(str(self.root)).inputFiles():
            path = Path(unquote(urlparse(uri).path))
            out.add(str(path.resolve().relative_to(self.root.resolve())))
        return out

    def info(self) -> dict[str, Any]:
        d = self.spark.sql(f"DESCRIBE DETAIL {self._ref}").collect()[0]
        return {
            "engine": f"Spark {self.spark.version} + Delta (deletion vectors on)",
            "min_reader_version": d["minReaderVersion"],
            "min_writer_version": d["minWriterVersion"],
            "table_features": list(d["tableFeatures"]),
        }

    def _vacuum(self) -> None:
        self.spark.sql(f"VACUUM {self._ref} RETAIN 0 HOURS")

    def _purge(self) -> None:
        self.spark.sql(f"REORG TABLE {self._ref} APPLY (PURGE)")

    def _expire_log(self) -> None:
        # Log cleanup runs when a checkpoint is written; interval 1 checkpoints on the next commit.
        # Delta rejects a log retention shorter than deletedFileRetentionDuration (7 days), so both are lowered.
        self.spark.sql(
            f"ALTER TABLE {self._ref} SET TBLPROPERTIES "
            "('delta.logRetentionDuration' = 'interval 0 seconds', "
            "'delta.deletedFileRetentionDuration' = 'interval 0 seconds', 'delta.checkpointInterval' = '1')"
        )
        self.spark.sql(f"ALTER TABLE {self._ref} SET TBLPROPERTIES ('ragdel.trigger' = 'checkpoint')")

    def maintenance_steps(self) -> list[tuple[str, Callable[[], None]]]:
        return [
            ("spark_vacuum_0h", self._vacuum),
            ("spark_reorg_purge", self._purge),
            ("spark_vacuum_0h_after_purge", self._vacuum),
            ("spark_checkpoint_and_log_cleanup", self._expire_log),
        ]
