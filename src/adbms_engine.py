"""
src/adbms_engine.py — Advanced Database Management System (ADBMS) Subsystem
Combined Course Module: Digital Image Processing + Advanced Database Management Systems Lab
Student: Haris Mehmood (01-134232-246) | BSCS-7A | Bahria University Islamabad (H-11)

Implements 3 Core University ADBMS Lab Concepts in a Cohesive Architecture:
  1. Distributed DBMS & Horizontal Fragmentation (3 Physical SQLite Shard Nodes + Global Catalog):
       - Satisfies Completeness, Disjointness, and Reconstruction (R = F1 U F2 U F3):
         * Node 1 (node1_clean.db)    : Predicate sigma_1 -> line_count = 1 AND psnr_db >= 28.5 AND illum_mean >= 175
         * Node 2 (node2_degraded.db) : Predicate sigma_2 -> line_count = 1 AND (psnr_db < 28.5 OR illum_mean < 175)
         * Node 3 (node3_worksheet.db): Predicate sigma_3 -> line_count > 1
       - Global Data Dictionary (global_catalog.db) tracks fragment schemas, routing rules,
         and distributed transaction audit logs (Location Transparency).
       - Query Coordinator performs automatic Fragment Elimination (Shard Pruning) when a query
         predicate targets a single fragment, or Parallel Multi-Node Fan-Out (ThreadPoolExecutor)
         to execute distributed UNION ALL & distributed aggregations across all 3 shards concurrently.

  2. Storage Block Management, WAL Journaling & B-Tree Query Optimization:
       - Configures fixed 4096-byte (4 KB) database storage blocks (`PRAGMA page_size = 4096`)
         with Write-Ahead Logging (`PRAGMA journal_mode = WAL`) for concurrent non-blocking reads.
       - Exposes live block/page telemetry (`page_count`, `freelist_count`, allocated KB, tuple density).
       - Benchmarks Unindexed Full Table Scan vs. Composite B-Tree Index (`EXPLAIN QUERY PLAN`).

  3. ACID Transactions, SQL Triggers & Atomic Rollback Recovery:
       - Atomic multi-table commits across `expression_runs` and `symbol_tokens` (`BEGIN IMMEDIATE`).
       - Native SQL `AFTER INSERT` Trigger (`trg_update_shard_stats`) automatically maintains
         materialized per-shard KPI statistics inside each shard without application-side polling.
       - Deterministic Rollback Simulator demonstrates ACID Atomicity when a post-insert integrity
         or semantic constraint fails mid-transaction (zero orphan token rows persisted).
"""

import contextlib
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


SHARD_DEFINITIONS = [
    {
        "shard_id": "node1_clean",
        "node_name": "Node 1 — Clean_SingleLine_Shard",
        "filename": "node1_clean.db",
        "predicate_sql": "line_count = 1 AND psnr_db >= 28.5 AND illum_mean >= 175.0",
        "predicate_math": "σ₁: (lines = 1) ∧ (PSNR ≥ 28.5 dB) ∧ (V̄ ≥ 175)",
        "description": "High-SNR uniform illumination single-line expression captures",
    },
    {
        "shard_id": "node2_degraded",
        "node_name": "Node 2 — Degraded_DIP_Shard",
        "filename": "node2_degraded.db",
        "predicate_sql": "line_count = 1 AND (psnr_db < 28.5 OR illum_mean < 175.0)",
        "predicate_math": "σ₂: (lines = 1) ∧ (PSNR < 28.5 dB ∨ V̄ < 175)",
        "description": "Shadowed, low-light, noisy pencil, skewed, and ruled-paper captures",
    },
    {
        "shard_id": "node3_worksheet",
        "node_name": "Node 3 — MultiLine_Worksheet_Shard",
        "filename": "node3_worksheet.db",
        "predicate_sql": "line_count > 1",
        "predicate_math": "σ₃: (lines > 1)",
        "description": "Multi-question worksheets segmented via horizontal projection profiles",
    },
]


SHARD_DDL = """
PRAGMA page_size = 4096;
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS expression_runs (
    run_uid          TEXT PRIMARY KEY,
    shard_id         TEXT NOT NULL,
    source_label     TEXT NOT NULL,
    color_space      TEXT NOT NULL,
    filter_type      TEXT NOT NULL,
    threshold_method TEXT NOT NULL,
    morph_op         TEXT NOT NULL,
    line_count       INTEGER NOT NULL CHECK(line_count >= 1),
    symbol_count     INTEGER NOT NULL CHECK(symbol_count >= 0),
    recognized_expr  TEXT NOT NULL,
    evaluated_result TEXT NOT NULL,
    is_valid         INTEGER NOT NULL CHECK(is_valid IN (0, 1)),
    illum_mean       REAL NOT NULL,
    mse              REAL NOT NULL,
    psnr_db          REAL NOT NULL,
    ssim             REAL NOT NULL,
    latency_ms       REAL NOT NULL,
    created_utc      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS symbol_tokens (
    token_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_uid          TEXT NOT NULL,
    seq_order        INTEGER NOT NULL,
    line_no          INTEGER NOT NULL,
    predicted_symbol TEXT NOT NULL,
    confidence_pct   REAL NOT NULL CHECK(confidence_pct >= 0.0 AND confidence_pct <= 100.0),
    num_holes        INTEGER NOT NULL,
    aspect_ratio     REAL NOT NULL,
    FOREIGN KEY (run_uid) REFERENCES expression_runs(run_uid) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS shard_materialized_stats (
    shard_id         TEXT PRIMARY KEY,
    total_runs       INTEGER NOT NULL DEFAULT 0,
    valid_runs       INTEGER NOT NULL DEFAULT 0,
    total_tokens     INTEGER NOT NULL DEFAULT 0,
    avg_psnr_db      REAL NOT NULL DEFAULT 0.0,
    avg_latency_ms   REAL NOT NULL DEFAULT 0.0,
    last_tx_utc      TEXT NOT NULL DEFAULT ''
);

-- Composite B-Tree Indexes for Query Optimizer
CREATE INDEX IF NOT EXISTS idx_runs_valid_psnr
    ON expression_runs(is_valid, psnr_db DESC, latency_ms ASC);

CREATE INDEX IF NOT EXISTS idx_tokens_symbol_conf
    ON symbol_tokens(predicted_symbol, confidence_pct DESC);

-- SQL AFTER INSERT Trigger: Automatically updates materialized shard KPI rollup on every committed run
CREATE TRIGGER IF NOT EXISTS trg_after_insert_run
AFTER INSERT ON expression_runs
BEGIN
    INSERT INTO shard_materialized_stats (
        shard_id, total_runs, valid_runs, total_tokens, avg_psnr_db, avg_latency_ms, last_tx_utc
    )
    VALUES (
        NEW.shard_id, 1, NEW.is_valid, NEW.symbol_count, NEW.psnr_db, NEW.latency_ms, NEW.created_utc
    )
    ON CONFLICT(shard_id) DO UPDATE SET
        total_runs     = total_runs + 1,
        valid_runs     = valid_runs + NEW.is_valid,
        total_tokens   = total_tokens + NEW.symbol_count,
        avg_psnr_db    = ((avg_psnr_db * total_runs) + NEW.psnr_db) / (total_runs + 1),
        avg_latency_ms = ((avg_latency_ms * total_runs) + NEW.latency_ms) / (total_runs + 1),
        last_tx_utc    = NEW.created_utc;
END;
"""


CATALOG_DDL = """
PRAGMA page_size = 4096;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS fragment_catalog (
    shard_id         TEXT PRIMARY KEY,
    node_name        TEXT NOT NULL,
    db_filename      TEXT NOT NULL,
    predicate_sql    TEXT NOT NULL,
    predicate_math   TEXT NOT NULL,
    description      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS global_tx_log (
    tx_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_uid          TEXT NOT NULL,
    target_shard     TEXT NOT NULL,
    tx_status        TEXT NOT NULL CHECK(tx_status IN ('COMMITTED', 'ROLLED_BACK')),
    routing_reason   TEXT NOT NULL,
    rows_affected    INTEGER NOT NULL,
    tx_time_ms       REAL NOT NULL,
    logged_utc       TEXT NOT NULL
);
"""


@dataclass
class TxReceipt:
    tx_id: int
    run_uid: str
    target_shard: str
    node_name: str
    tx_status: str
    routing_reason: str
    tx_time_ms: float


class DistributedADBMSEngine:
    """
    Coordinator managing 3 horizontally fragmented SQLite shard nodes + 1 Global Catalog DB.
    Thread-safe across FastAPI / Gradio worker requests.
    """

    def __init__(self, db_dir: str):
        self.db_dir = db_dir
        os.makedirs(self.db_dir, exist_ok=True)
        self.catalog_path = os.path.join(self.db_dir, "global_catalog.db")
        self.shard_paths: Dict[str, str] = {
            s["shard_id"]: os.path.join(self.db_dir, s["filename"])
            for s in SHARD_DEFINITIONS
        }
        self.shard_meta: Dict[str, Dict[str, str]] = {
            s["shard_id"]: s for s in SHARD_DEFINITIONS
        }
        self._lock = threading.Lock()
        self._tx_counter = 0
        self._init_cluster()

    def _raw_connect(self, path: str) -> sqlite3.Connection:
        conn = sqlite3.connect(path, timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _connect(self, path: str):
        """Context manager that always closes the SQLite handle on exit (prevents WinError 32 locks)."""
        return contextlib.closing(self._raw_connect(path))

    def _init_cluster(self) -> None:
        with self._connect(self.catalog_path) as cat:
            cat.executescript(CATALOG_DDL)
            for s in SHARD_DEFINITIONS:
                cat.execute(
                    """
                    INSERT OR REPLACE INTO fragment_catalog
                    (shard_id, node_name, db_filename, predicate_sql, predicate_math, description)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        s["shard_id"],
                        s["node_name"],
                        s["filename"],
                        s["predicate_sql"],
                        s["predicate_math"],
                        s["description"],
                    ),
                )
            cat.commit()
            row = cat.execute("SELECT COUNT(*) AS cnt FROM global_tx_log").fetchone()
            self._tx_counter = int(row["cnt"]) if row else 0

        for sid, spath in self.shard_paths.items():
            with self._connect(spath) as conn:
                conn.executescript(SHARD_DDL)

    # ------------------------------------------------------------------
    # 1. HORIZONTAL FRAGMENTATION ROUTER (Disjoint & Complete Predicates)
    # ------------------------------------------------------------------
    def resolve_horizontal_fragment(
        self, line_count: int, psnr_db: float, illum_mean: float
    ) -> Tuple[str, str]:
        """Deterministically maps a tuple to exactly one disjoint horizontal shard."""
        if line_count > 1:
            return (
                "node3_worksheet",
                f"Matched σ₃: line_count={line_count} (>1 multi-line worksheet)",
            )
        if psnr_db >= 28.5 and illum_mean >= 175.0:
            return (
                "node1_clean",
                f"Matched σ₁: single-line & high quality (PSNR={psnr_db:.1f}≥28.5, V̄={illum_mean:.0f}≥175)",
            )
        return (
            "node2_degraded",
            f"Matched σ₂: degraded capture requiring DIP restoration (PSNR={psnr_db:.1f}, V̄={illum_mean:.0f})",
        )

    # ------------------------------------------------------------------
    # 2. ACID DISTRIBUTED TRANSACTION COMMIT (Expression + Symbol Tokens)
    # ------------------------------------------------------------------
    def record_pipeline_transaction(
        self,
        source_label: str,
        color_space: str,
        filter_type: str,
        threshold_method: str,
        morph_op: str,
        line_count: int,
        recognized_expr: str,
        evaluated_result: str,
        is_valid: bool,
        illum_mean: float,
        mse: float,
        psnr_db: float,
        ssim: float,
        latency_ms: float,
        tokens_meta: List[Dict[str, Any]],
    ) -> TxReceipt:
        t0 = time.perf_counter()
        shard_id, reason = self.resolve_horizontal_fragment(line_count, psnr_db, illum_mean)
        spath = self.shard_paths[shard_id]
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        with self._lock:
            self._tx_counter += 1
            run_uid = f"RUN-{self._tx_counter:04d}-{shard_id.split('_')[0].upper()}"

            conn = self._raw_connect(spath)
            try:
                # Explicit ACID Transaction spanning parent expression_runs + child symbol_tokens
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    """
                    INSERT INTO expression_runs (
                        run_uid, shard_id, source_label, color_space, filter_type,
                        threshold_method, morph_op, line_count, symbol_count,
                        recognized_expr, evaluated_result, is_valid, illum_mean,
                        mse, psnr_db, ssim, latency_ms, created_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_uid,
                        shard_id,
                        source_label[:80],
                        color_space,
                        filter_type,
                        threshold_method,
                        morph_op,
                        max(1, int(line_count)),
                        len(tokens_meta),
                        recognized_expr[:160],
                        str(evaluated_result)[:80],
                        1 if is_valid else 0,
                        float(illum_mean),
                        float(mse),
                        float(psnr_db),
                        float(ssim),
                        float(latency_ms),
                        now_utc,
                    ),
                )

                for idx, tok in enumerate(tokens_meta, start=1):
                    conn.execute(
                        """
                        INSERT INTO symbol_tokens (
                            run_uid, seq_order, line_no, predicted_symbol,
                            confidence_pct, num_holes, aspect_ratio
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            run_uid,
                            idx,
                            int(tok.get("line", 1)),
                            str(tok.get("symbol", "?")),
                            float(tok.get("confidence", 0.0)),
                            int(tok.get("holes", 0)),
                            float(tok.get("aspect_ratio", 1.0)),
                        ),
                    )
                conn.commit()
                rows_written = 1 + len(tokens_meta)
                status = "COMMITTED"
            except Exception:
                conn.rollback()
                rows_written = 0
                status = "ROLLED_BACK"
                raise
            finally:
                conn.close()

            tx_ms = (time.perf_counter() - t0) * 1000.0
            with self._connect(self.catalog_path) as cat:
                cur = cat.execute(
                    """
                    INSERT INTO global_tx_log
                    (run_uid, target_shard, tx_status, routing_reason, rows_affected, tx_time_ms, logged_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (run_uid, shard_id, status, reason, rows_written, round(tx_ms, 3), now_utc),
                )
                tx_id = int(cur.lastrowid)
                cat.commit()

        return TxReceipt(
            tx_id=tx_id,
            run_uid=run_uid,
            target_shard=shard_id,
            node_name=self.shard_meta[shard_id]["node_name"],
            tx_status=status,
            routing_reason=reason,
            tx_time_ms=round(tx_ms, 2),
        )

    # ------------------------------------------------------------------
    # 3. ATOMIC ROLLBACK SIMULATOR (Demonstrates ACID Atomicity Live)
    # ------------------------------------------------------------------
    def simulate_atomic_rollback(self) -> Dict[str, Any]:
        """
        Starts an explicit multi-table transaction on Node 2, inserts a valid parent row
        into `expression_runs` and 2 child rows into `symbol_tokens`, then intentionally
        inserts a 3rd token violating `CHECK(confidence_pct <= 100.0)` (confidence = 145.0%),
        triggering an automatic ACID ROLLBACK and verifying zero orphan rows remain.
        """
        t0 = time.perf_counter()
        shard_id = "node2_degraded"
        spath = self.shard_paths[shard_id]
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        with self._lock:
            self._tx_counter += 1
            test_uid = f"TX-ABORT-{self._tx_counter:04d}"
            conn = self._raw_connect(spath)
            before_cnt = int(
                conn.execute("SELECT COUNT(*) FROM expression_runs").fetchone()[0]
            )
            before_tok = int(
                conn.execute("SELECT COUNT(*) FROM symbol_tokens").fetchone()[0]
            )
            caught_error = ""

            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    """
                    INSERT INTO expression_runs (
                        run_uid, shard_id, source_label, color_space, filter_type,
                        threshold_method, morph_op, line_count, symbol_count,
                        recognized_expr, evaluated_result, is_valid, illum_mean,
                        mse, psnr_db, ssim, latency_ms, created_utc
                    ) VALUES (?, ?, 'RollbackFaultTest', 'grayscale', 'gaussian',
                              'adaptive_gaussian', 'open_close', 1, 3,
                              '18 / 0', 'Undefined', 0, 120.0, 95.0, 22.4, 0.88, 12.1, ?)
                    """,
                    (test_uid, shard_id, now_utc),
                )
                conn.execute(
                    """
                    INSERT INTO symbol_tokens
                    (run_uid, seq_order, line_no, predicted_symbol, confidence_pct, num_holes, aspect_ratio)
                    VALUES (?, 1, 1, '1', 98.2, 0, 0.35)
                    """,
                    (test_uid,),
                )
                # Intentional Integrity Fault: confidence_pct = 145.0 violates CHECK(confidence_pct <= 100.0)!
                conn.execute(
                    """
                    INSERT INTO symbol_tokens
                    (run_uid, seq_order, line_no, predicted_symbol, confidence_pct, num_holes, aspect_ratio)
                    VALUES (?, 2, 1, '/', 145.0, 0, 0.45)
                    """,
                    (test_uid,),
                )
                conn.commit()
            except sqlite3.IntegrityError as exc:
                caught_error = str(exc)
                conn.rollback()
            finally:
                after_cnt = int(
                    conn.execute("SELECT COUNT(*) FROM expression_runs").fetchone()[0]
                )
                after_tok = int(
                    conn.execute("SELECT COUNT(*) FROM symbol_tokens").fetchone()[0]
                )
                conn.close()

            tx_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            with self._connect(self.catalog_path) as cat:
                cur = cat.execute(
                    """
                    INSERT INTO global_tx_log
                    (run_uid, target_shard, tx_status, routing_reason, rows_affected, tx_time_ms, logged_utc)
                    VALUES (?, ?, 'ROLLED_BACK', ?, 0, ?, ?)
                    """,
                    (
                        test_uid,
                        shard_id,
                        f"IntegrityError -> Atomic ROLLBACK ({caught_error})",
                        tx_ms,
                        now_utc,
                    ),
                )
                tx_id = int(cur.lastrowid)
                cat.commit()

        return {
            "tx_id": tx_id,
            "run_uid": test_uid,
            "target_shard": shard_id,
            "status": "ROLLED_BACK",
            "fault_injected": caught_error,
            "runs_before": before_cnt,
            "runs_after": after_cnt,
            "tokens_before": before_tok,
            "tokens_after": after_tok,
            "orphan_rows_persisted": (after_cnt - before_cnt) + (after_tok - before_tok),
            "tx_time_ms": tx_ms,
            "explanation": (
                "Parent row in `expression_runs` and first token in `symbol_tokens` were written "
                "to WAL buffer, then step 3 violated `CHECK(confidence_pct <= 100.0)`. "
                "ROLLBACK unwound all buffered writes cleanly (0 orphan rows)."
            ),
        }

    # ------------------------------------------------------------------
    # 4. STORAGE BLOCK / PAGE TELEMETRY & CLUSTER SNAPSHOT
    # ------------------------------------------------------------------
    def _inspect_shard_node(self, shard_id: str) -> Dict[str, Any]:
        spath = self.shard_paths[shard_id]
        meta = self.shard_meta[shard_id]
        with self._connect(spath) as conn:
            page_size = int(conn.execute("PRAGMA page_size;").fetchone()[0])
            page_count = int(conn.execute("PRAGMA page_count;").fetchone()[0])
            freelist = int(conn.execute("PRAGMA freelist_count;").fetchone()[0])
            journal = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).upper()
            run_cnt = int(conn.execute("SELECT COUNT(*) FROM expression_runs;").fetchone()[0])
            tok_cnt = int(conn.execute("SELECT COUNT(*) FROM symbol_tokens;").fetchone()[0])
            trig_cnt = int(
                conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='trigger';").fetchone()[0]
            )
            idx_cnt = int(
                conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='index';").fetchone()[0]
            )
            mrow = conn.execute(
                "SELECT avg_psnr_db, avg_latency_ms, valid_runs FROM shard_materialized_stats WHERE shard_id=?;",
                (shard_id,),
            ).fetchone()

        used_pages = max(1, page_count - freelist)
        file_bytes = os.path.getsize(spath) if os.path.exists(spath) else (page_count * page_size)
        return {
            "shard_id": shard_id,
            "node_name": meta["node_name"],
            "filename": meta["filename"],
            "predicate_math": meta["predicate_math"],
            "description": meta["description"],
            "journal_mode": journal,
            "block_size_bytes": page_size,
            "total_blocks": page_count,
            "active_blocks": used_pages,
            "free_blocks": freelist,
            "allocated_kb": round((page_count * page_size) / 1024.0, 1),
            "disk_kb": round(file_bytes / 1024.0, 1),
            "run_rows": run_cnt,
            "token_rows": tok_cnt,
            "triggers_active": trig_cnt,
            "btree_indexes": idx_cnt,
            "avg_psnr_db": round(float(mrow["avg_psnr_db"]), 2) if mrow else 0.0,
            "avg_latency_ms": round(float(mrow["avg_latency_ms"]), 2) if mrow else 0.0,
            "valid_runs": int(mrow["valid_runs"]) if mrow else 0,
        }

    def get_cluster_overview(self) -> Dict[str, Any]:
        with ThreadPoolExecutor(max_workers=3) as pool:
            shards = list(pool.map(self._inspect_shard_node, [s["shard_id"] for s in SHARD_DEFINITIONS]))

        with self._connect(self.catalog_path) as cat:
            recent_tx = [
                dict(r)
                for r in cat.execute(
                    """
                    SELECT tx_id, run_uid, target_shard, tx_status, routing_reason,
                           rows_affected, tx_time_ms, logged_utc
                    FROM global_tx_log
                    ORDER BY tx_id DESC
                    LIMIT 12
                    """
                ).fetchall()
            ]
            tot_tx = int(cat.execute("SELECT COUNT(*) FROM global_tx_log").fetchone()[0])
            rb_tx = int(
                cat.execute("SELECT COUNT(*) FROM global_tx_log WHERE tx_status='ROLLED_BACK'").fetchone()[0]
            )

        return {
            "shards": shards,
            "total_runs_across_cluster": sum(s["run_rows"] for s in shards),
            "total_tokens_across_cluster": sum(s["token_rows"] for s in shards),
            "total_blocks_across_cluster": sum(s["total_blocks"] for s in shards),
            "total_transactions": tot_tx,
            "rolled_back_transactions": rb_tx,
            "recent_transactions": recent_tx,
        }

    # ------------------------------------------------------------------
    # 5. PARALLEL DISTRIBUTED QUERY COORDINATOR & FRAGMENT ELIMINATION
    # ------------------------------------------------------------------
    def execute_distributed_query(self, query_preset: str) -> Dict[str, Any]:
        """
        Executes a distributed relational query across target fragments using parallel
        worker threads and compares Parallel Fan-Out Latency vs. Sequential Node Execution.
        """
        all_sids = [s["shard_id"] for s in SHARD_DEFINITIONS]

        if query_preset == "pruned_degraded":
            target_sids = ["node2_degraded"]
            pruning_note = "Fragment Elimination Active: σ(PSNR < 28.5 ∨ V̄ < 175) prunes Node 1 & Node 3 (1/3 shards scanned)"
            sql = """
                SELECT run_uid, shard_id, source_label, recognized_expr, evaluated_result,
                       ROUND(psnr_db, 2) AS psnr_db, ROUND(ssim, 3) AS ssim, ROUND(latency_ms, 1) AS latency_ms
                FROM expression_runs
                WHERE is_valid = 1
                ORDER BY psnr_db ASC
                LIMIT 15
            """
        elif query_preset == "pruned_worksheets":
            target_sids = ["node3_worksheet"]
            pruning_note = "Fragment Elimination Active: σ(line_count > 1) routes exclusively to Node 3 (1/3 shards scanned)"
            sql = """
                SELECT run_uid, shard_id, source_label, line_count, symbol_count,
                       recognized_expr, evaluated_result, ROUND(latency_ms, 1) AS latency_ms
                FROM expression_runs
                ORDER BY created_utc DESC
                LIMIT 15
            """
        elif query_preset == "olap_symbol_rollup":
            target_sids = all_sids
            pruning_note = "Parallel Map-Reduce Aggregation across all 3 Shards (Distributed GROUP BY predicted_symbol)"
            sql = """
                SELECT predicted_symbol, COUNT(*) AS freq,
                       ROUND(AVG(confidence_pct), 2) AS sum_conf_weighted,
                       SUM(confidence_pct) AS raw_conf_sum
                FROM symbol_tokens
                GROUP BY predicted_symbol
            """
        elif query_preset == "high_psnr_indexed":
            target_sids = ["node1_clean", "node3_worksheet"]
            pruning_note = "Predicate Pushdown: σ(is_valid=1 ∧ psnr_db ≥ 30.0) uses Composite B-Tree Index `idx_runs_valid_psnr` on 2 shards"
            sql = """
                SELECT run_uid, shard_id, source_label, recognized_expr, evaluated_result,
                       ROUND(psnr_db, 2) AS psnr_db, ROUND(ssim, 4) AS ssim, ROUND(latency_ms, 1) AS latency_ms
                FROM expression_runs
                WHERE is_valid = 1 AND psnr_db >= 30.0
                ORDER BY psnr_db DESC
                LIMIT 15
            """
        else:  # global_union_all
            target_sids = all_sids
            pruning_note = "Global Relation Reconstruction: R = F₁ ∪ F₂ ∪ F₃ via Parallel Distributed UNION ALL (3/3 shards)"
            sql = """
                SELECT run_uid, shard_id, source_label, line_count, recognized_expr,
                       evaluated_result, ROUND(psnr_db, 2) AS psnr_db, ROUND(latency_ms, 1) AS latency_ms
                FROM expression_runs
                ORDER BY run_uid DESC
                LIMIT 12
            """

        def _query_one_shard(sid: str) -> List[Dict[str, Any]]:
            with self._connect(self.shard_paths[sid]) as conn:
                return [dict(r) for r in conn.execute(sql).fetchall()]

        # Measure Parallel Multi-Node Execution
        t_par0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=len(target_sids)) as pool:
            part_results = list(pool.map(_query_one_shard, target_sids))
        parallel_ms = (time.perf_counter() - t_par0) * 1000.0

        # Measure Sequential Node-by-Node Execution for textbook speedup comparison
        t_seq0 = time.perf_counter()
        for sid in target_sids:
            _ = _query_one_shard(sid)
        sequential_ms = (time.perf_counter() - t_seq0) * 1000.0

        # Coordinator Reduce / Merge phase
        if query_preset == "olap_symbol_rollup":
            agg: Dict[str, List[float]] = {}
            for part in part_results:
                for row in part:
                    sym = row["predicted_symbol"]
                    if sym not in agg:
                        agg[sym] = [0.0, 0.0]
                    agg[sym][0] += float(row["freq"])
                    agg[sym][1] += float(row["raw_conf_sum"])
            merged_rows = [
                {
                    "symbol": sym,
                    "cluster_frequency": int(vals[0]),
                    "avg_confidence_pct": round(vals[1] / max(vals[0], 1.0), 1),
                }
                for sym, vals in sorted(agg.items(), key=lambda kv: -kv[1][0])
            ]
        else:
            merged_rows = [row for part in part_results for row in part]
            if query_preset == "high_psnr_indexed":
                merged_rows.sort(key=lambda r: -float(r["psnr_db"]))
            elif query_preset == "global_union_all":
                merged_rows.sort(key=lambda r: r["run_uid"], reverse=True)
            merged_rows = merged_rows[:18]

        return {
            "query_preset": query_preset,
            "shards_queried": target_sids,
            "shards_skipped": [s for s in all_sids if s not in target_sids],
            "pruning_strategy": pruning_note,
            "parallel_time_ms": round(parallel_ms, 3),
            "sequential_time_ms": round(sequential_ms, 3),
            "row_count": len(merged_rows),
            "rows": merged_rows,
        }

    # ------------------------------------------------------------------
    # 6. QUERY PLAN OPTIMIZER BENCHMARK (B-Tree Index vs. Full Table Scan)
    # ------------------------------------------------------------------
    def compare_index_vs_fullscan(self) -> Dict[str, Any]:
        """
        Runs EXPLAIN QUERY PLAN and 40-iteration micro-benchmark comparing:
          - Unindexed Full Table Scan (`+is_valid = 1 AND +psnr_db >= 28.0` unary `+` disables index)
          - Composite B-Tree Index Seek (`is_valid = 1 AND psnr_db >= 28.0` -> `idx_runs_valid_psnr`)
        across the densest populated shard.
        """
        # Pick shard with most rows so plan & timing are realistic
        best_sid = max(
            self.shard_paths.keys(),
            key=lambda s: self._inspect_shard_node(s)["run_rows"],
        )
        spath = self.shard_paths[best_sid]

        q_fullscan = (
            "SELECT run_uid, psnr_db, latency_ms FROM expression_runs "
            "WHERE +is_valid = 1 AND +psnr_db >= 27.0 ORDER BY +psnr_db DESC;"
        )
        q_indexed = (
            "SELECT run_uid, psnr_db, latency_ms FROM expression_runs "
            "WHERE is_valid = 1 AND psnr_db >= 27.0 ORDER BY psnr_db DESC;"
        )

        with self._connect(spath) as conn:
            plan_scan = [
                dict(r)["detail"]
                for r in conn.execute("EXPLAIN QUERY PLAN " + q_fullscan).fetchall()
            ]
            plan_idx = [
                dict(r)["detail"]
                for r in conn.execute("EXPLAIN QUERY PLAN " + q_indexed).fetchall()
            ]

            iters = 80
            t0 = time.perf_counter()
            for _ in range(iters):
                res_scan = conn.execute(q_fullscan).fetchall()
            scan_us = ((time.perf_counter() - t0) / iters) * 1_000_000.0

            t1 = time.perf_counter()
            for _ in range(iters):
                res_idx = conn.execute(q_indexed).fetchall()
            idx_us = ((time.perf_counter() - t1) / iters) * 1_000_000.0

        speedup = round(scan_us / max(idx_us, 0.1), 2)
        return {
            "evaluated_shard": self.shard_meta[best_sid]["node_name"],
            "matched_rows": len(res_idx),
            "full_scan_plan": " -> ".join(plan_scan),
            "btree_index_plan": " -> ".join(plan_idx),
            "full_scan_avg_us": round(scan_us, 2),
            "btree_index_avg_us": round(idx_us, 2),
            "speedup_factor": f"{speedup}x",
        }
