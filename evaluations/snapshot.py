"""Read-only fixture fingerprints; never seed, rebuild, or modify a database."""
import hashlib
import json
from pathlib import Path

from database import connect
from guide import CATALOG, published_passages
from player_progress import seed_rows
from vector_search import edition_hash, has_provider_column


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    default=str).encode("utf-8")).hexdigest()


def fixture_snapshot(retrieval, embedding):
    root = Path(__file__).resolve().parents[1]
    expected = sorted(seed_rows())
    revisions = {edition: edition_hash(published_passages(edition)) for edition in CATALOG.editions}
    meta = {"catalog_sha256": hashlib.sha256((root / "events.json").read_bytes()).hexdigest(),
            "seed_sha256": digest(expected), "public_revisions": revisions}
    try:
        with connect() as db:
            db.read_only = True
            actual = []
            for edition, player, *_ in expected:
                row = db.execute("""SELECT edition, player, recorded_on, coins, rounds, joined
                    FROM player_event_progress WHERE edition = %s AND player = %s""",
                    (edition, player)).fetchone()
                if row is not None:
                    actual.append(tuple(row))
            if actual != expected:
                raise ValueError("測試玩家紀錄與固定 seed 不一致；請使用未修改的測試庫，勿重設 demo 資料。")
            meta["database"] = {"name": db.info.dbname, "server_version": db.info.server_version,
                                "seeded_rows": len(actual), "seeded_rows_sha256": digest(actual)}
            if retrieval == "hybrid":
                if db.execute("SELECT to_regclass('event_support_agent_embeddings')").fetchone()[0] is None:
                    raise ValueError("測試庫缺少向量索引，請依 Quickstart 建立。")
                scoped = has_provider_column(db)
                if not scoped and embedding["provider"] != "ollama":
                    raise ValueError("向量索引缺少 provider，請依 Quickstart 重建。")
                indexes = {}
                for edition, revision in revisions.items():
                    ids = {p["段落ID"] for p in published_passages(edition)}
                    where = ("provider = %s AND " if scoped else "") + "model = %s AND edition = %s AND revision = %s"
                    args = ((embedding["provider"],) if scoped else ()) + (embedding["model"], edition, revision)
                    rows = db.execute("SELECT passage_id, vector_dims(embedding), md5(embedding::text) "
                                      "FROM event_support_agent_embeddings WHERE " + where + " ORDER BY passage_id", args).fetchall()
                    dimensions = {row[1] for row in rows}
                    if len(rows) != len(ids) or {row[0] for row in rows} != ids or len(dimensions) != 1:
                        raise ValueError("向量索引不完整或已過期，請依 Quickstart 重建對應模型的索引。")
                    indexes[edition] = {"count": len(rows), "dimension": next(iter(dimensions)),
                                        "vectors_sha256": digest(rows)}
                meta["vector_indexes"] = indexes
    except ValueError:
        raise
    except Exception as error:
        # Keep credentials, raw rows and DB exception messages out of reports.
        raise ValueError("無法驗證測試資料庫或索引：" + type(error).__name__) from None
    return meta
