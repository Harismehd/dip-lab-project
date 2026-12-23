"""
tests/test_adbms.py — Automated Verification for Distributed ADBMS Subsystem
Verifies:
  1. Disjoint & Complete Horizontal Fragmentation across all 3 Physical Shard Nodes
  2. WAL Journaling & 4KB Storage Block Telemetry (`page_size = 4096`)
  3. Native SQL `AFTER INSERT` Trigger Materialized KPI Maintenance
  4. Fragment Elimination (Shard Pruning) vs. Parallel Distributed `UNION ALL` & Map-Reduce
  5. B-Tree Index vs. Full Table Scan Query Plan Optimizer (`EXPLAIN QUERY PLAN`)
  6. Fault-Injected Atomic `ROLLBACK` Recovery (0 orphan rows persisted)
  7. FastAPI Web Endpoints (`/api/adbms/overview`, `/api/adbms/query`, `/api/adbms/rollback`)
"""

import os
import sys
import tempfile

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from fastapi.testclient import TestClient
import web_app
from src.adbms_engine import DistributedADBMSEngine


def test_distributed_sharding_and_triggers():
    with tempfile.TemporaryDirectory() as tmp_dir:
        db = DistributedADBMSEngine(tmp_dir)

        # 1. Clean single-line -> Node 1
        r1 = db.record_pipeline_transaction(
            source_label="CleanTest", color_space="grayscale", filter_type="gaussian",
            threshold_method="adaptive_gaussian", morph_op="open_close",
            line_count=1, recognized_expr="24 + 6", evaluated_result="30",
            is_valid=True, illum_mean=210.0, mse=40.0, psnr_db=31.2, ssim=0.99, latency_ms=13.5,
            tokens_meta=[{"symbol": "2", "line": 1, "confidence": 99.0, "holes": 0, "aspect_ratio": 0.7}],
        )
        assert r1.target_shard == "node1_clean"

        # 2. Degraded shadow single-line -> Node 2
        r2 = db.record_pipeline_transaction(
            source_label="ShadowTest", color_space="lab_l", filter_type="median",
            threshold_method="adaptive_gaussian", morph_op="open_close",
            line_count=1, recognized_expr="15 - 7", evaluated_result="8",
            is_valid=True, illum_mean=132.0, mse=110.0, psnr_db=25.4, ssim=0.92, latency_ms=16.0,
            tokens_meta=[{"symbol": "1", "line": 1, "confidence": 97.5, "holes": 0, "aspect_ratio": 0.3}],
        )
        assert r2.target_shard == "node2_degraded"

        # 3. Multi-line worksheet -> Node 3
        r3 = db.record_pipeline_transaction(
            source_label="WorksheetTest", color_space="grayscale", filter_type="gaussian",
            threshold_method="adaptive_gaussian", morph_op="open_close",
            line_count=3, recognized_expr="Q1: 12 / 3 | Q2: 4 * 5", evaluated_result="Q1=4 | Q2=20",
            is_valid=True, illum_mean=195.0, mse=55.0, psnr_db=30.1, ssim=0.98, latency_ms=22.0,
            tokens_meta=[{"symbol": "÷", "line": 1, "confidence": 99.0, "holes": 0, "aspect_ratio": 1.1}],
        )
        assert r3.target_shard == "node3_worksheet"

        # Verify 4KB blocks, WAL mode, and SQL Trigger materialized stats
        ov = db.get_cluster_overview()
        assert ov["total_runs_across_cluster"] == 3
        for s in ov["shards"]:
            assert s["block_size_bytes"] == 4096
            assert s["journal_mode"] == "WAL"
            assert s["triggers_active"] >= 1
            assert s["run_rows"] == 1

        # Verify Fragment Elimination (Shard Pruning) vs Global UNION ALL
        q_pruned = db.execute_distributed_query("pruned_degraded")
        assert q_pruned["shards_queried"] == ["node2_degraded"]
        assert len(q_pruned["shards_skipped"]) == 2
        assert q_pruned["row_count"] == 1

        q_global = db.execute_distributed_query("global_union_all")
        assert len(q_global["shards_queried"]) == 3
        assert q_global["row_count"] == 3

        # Verify Atomic ROLLBACK leaves 0 orphan rows
        rb = db.simulate_atomic_rollback()
        assert rb["status"] == "ROLLED_BACK"
        assert rb["orphan_rows_persisted"] == 0

        # Verify Query Optimizer EXPLAIN QUERY PLAN uses B-Tree index
        opt = db.compare_index_vs_fullscan()
        assert "idx_runs_valid_psnr" in opt["btree_index_plan"]
        print("[PASS] Horizontal sharding, 4KB WAL blocks, SQL trigger, pruning, rollback & B-Tree verified.")


def test_fastapi_adbms_endpoints():
    c = TestClient(web_app.app)
    r_ov = c.get("/api/adbms/overview")
    assert r_ov.status_code == 200
    ov = r_ov.json()
    assert ov["total_runs_across_cluster"] >= 15
    assert "optimizer_benchmark" in ov

    for preset in ["global_union_all", "pruned_degraded", "pruned_worksheets", "high_psnr_indexed", "olap_symbol_rollup"]:
        rq = c.post("/api/adbms/query", json={"preset": preset})
        assert rq.status_code == 200 and rq.json()["row_count"] >= 1, f"Failed preset {preset}"

    r_rb = c.post("/api/adbms/rollback")
    assert r_rb.status_code == 200 and r_rb.json()["orphan_rows_persisted"] == 0
    print("[PASS] All FastAPI ADBMS endpoints verified with seeded cluster data.")


if __name__ == "__main__":
    test_distributed_sharding_and_triggers()
    test_fastapi_adbms_endpoints()
    print("[ALL ADBMS TESTS PASSED]")
