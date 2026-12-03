"""Do deleted values stay in pg_statistic after DELETE and VACUUM FULL, until ANALYZE? Synthetic ids only. Needs Docker."""
import tempfile, time
from pathlib import Path
import psycopg
from ragdel.adapters.pgvector_docker import PgVectorDocker
from ragdel.embed import get_embedder

pg = PgVectorDocker(Path(tempfile.mkdtemp()), get_embedder("hash")); pg.setup()
try:
    c = psycopg.connect(pg._dsn(), autocommit=True)
    c.execute("CREATE TABLE docs (key text PRIMARY KEY, value text)")
    ids = [f"target-{i:02d}" for i in range(32)] + [f"keep-{i:02d}" for i in range(32)]
    with c.cursor() as cur:
        cur.executemany("INSERT INTO docs VALUES (%s, %s)", [(k, f"body of {k}") for k in ids])
    c.execute("ANALYZE docs")

    def in_stats():
        rows = c.execute("SELECT attname, histogram_bounds::text, most_common_vals::text FROM pg_stats WHERE tablename='docs'").fetchall()
        blob = " ".join(str(x) for r in rows for x in r)
        return sum(f"target-{i:02d}" in blob for i in range(32)), sum(f"keep-{i:02d}" in blob for i in range(32))

    def on_disk():
        path = c.execute("SELECT pg_relation_filepath('pg_statistic')").fetchone()[0]
        c.execute("CHECKPOINT")
        data = pg.raw_root().joinpath(path).read_bytes()
        return sum(f"target-{i:02d}".encode() in data for i in range(32)), path

    print("after ANALYZE        stats(target,keep)=", in_stats(), "file targets", on_disk())
    c.execute("DELETE FROM docs WHERE key LIKE 'target-%'")
    print("after DELETE         ", in_stats(), on_disk())
    c.execute("VACUUM FULL docs")
    print("after VACUUM FULL    ", in_stats(), on_disk())
    time.sleep(70)  # give autovacuum (default naptime 60s) a chance to run; in our runs it re-analyzed the table here
    print("after 70s autovacuum ", in_stats(), on_disk())
    c.execute("ANALYZE docs")
    print("after ANALYZE        ", in_stats(), on_disk())
    c.execute("VACUUM FULL pg_statistic")
    print("after VACUUM FULL pg_statistic", in_stats(), on_disk())
finally:
    pg.teardown()
