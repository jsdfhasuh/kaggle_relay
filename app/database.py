import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional


def now_ts() -> float:
    return time.time()


class RelayDb:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_logs_per_job = 2000
        self.init()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def init(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    dataset_ref TEXT NOT NULL,
                    kernel_ref TEXT NOT NULL,
                    display_name TEXT,
                    dataset_archive_sha256 TEXT NOT NULL,
                    kernel_archive_sha256 TEXT NOT NULL,
                    dataset_size INTEGER NOT NULL,
                    kernel_size INTEGER NOT NULL,
                    chunk_size INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    progress REAL NOT NULL DEFAULT 0,
                    dataset_status TEXT NOT NULL DEFAULT '',
                    kernel_status TEXT NOT NULL DEFAULT '',
                    kaggle_output TEXT NOT NULL DEFAULT '',
                    error TEXT NOT NULL DEFAULT '',
                    payload_hash TEXT NOT NULL DEFAULT '',
                    dataset_id TEXT NOT NULL DEFAULT '',
                    identity_sha256 TEXT NOT NULL DEFAULT '',
                    run_id TEXT NOT NULL DEFAULT '',
                    run_identity_sha256 TEXT NOT NULL DEFAULT '',
                    artifact_contract TEXT NOT NULL DEFAULT 'yolo',
                    callback_token_sha256 TEXT NOT NULL DEFAULT '',
                    relay_token_id TEXT NOT NULL DEFAULT '',
                    kaggle_key_id TEXT NOT NULL DEFAULT '',
                    artifact_path TEXT NOT NULL DEFAULT '',
                    cancel_requested_at REAL,
                    cancel_reason TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    completed_at REAL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    job_id TEXT NOT NULL,
                    archive_type TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    size INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (job_id, archive_type, chunk_index)
                );
                CREATE TABLE IF NOT EXISTS logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    message TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS kaggle_dataset_cache (
                    kaggle_key_id TEXT NOT NULL DEFAULT '',
                    dataset_ref TEXT NOT NULL,
                    payload_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    dataset_status TEXT NOT NULL DEFAULT '',
                    source_job_id TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (kaggle_key_id, dataset_ref, payload_hash)
                );
                CREATE TABLE IF NOT EXISTS kaggle_last_job (
                    kaggle_key_id TEXT NOT NULL DEFAULT '',
                    dataset_ref TEXT NOT NULL,
                    payload_hash TEXT NOT NULL,
                    dataset_status TEXT NOT NULL DEFAULT '',
                    job_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (kaggle_key_id, dataset_ref, payload_hash)
                );
                """
            )
            self._ensure_column(conn, "jobs", "display_name", "TEXT")
            self._ensure_column(conn, "jobs", "callback_token_sha256", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "jobs", "stop_details", "TEXT NOT NULL DEFAULT '{}'")
            self._ensure_column(conn, "jobs", "dataset_recheck_state", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "jobs", "dataset_recheck_at", "REAL")
            self._ensure_column(conn, "jobs", "dataset_recheck_started_at", "REAL")
            self._ensure_column(conn, "jobs", "dataset_recheck_count", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(conn, "jobs", "dataset_recheck_failures", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(conn, "jobs", "dataset_id", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "jobs", "identity_sha256", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "jobs", "run_id", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "jobs", "run_identity_sha256", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "jobs", "artifact_contract", "TEXT NOT NULL DEFAULT ''")
            conn.execute(
                """
                UPDATE jobs
                SET artifact_contract = CASE
                    WHEN dataset_id <> ''
                     AND identity_sha256 <> ''
                     AND run_id <> ''
                     AND run_identity_sha256 <> ''
                    THEN 'patchcore'
                    ELSE 'yolo'
                END
                WHERE artifact_contract NOT IN ('yolo', 'patchcore', 'patchcore_dinov2_v3', 'patchcore_dinov2_251_onnx_v1', 'patchcore_dinov2_251_onnx_v2')
                """
            )
            self._ensure_column(conn, "jobs", "relay_token_id", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "jobs", "kaggle_key_id", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "jobs", "cancel_requested_at", "REAL")
            self._ensure_column(conn, "jobs", "cancel_reason", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "jobs", "upload_activity_at", "REAL")
            self._ensure_column(conn, "jobs", "cleaned_at", "REAL")
            self._ensure_column(conn, "jobs", "cleanup_due_at", "REAL")
            self._ensure_column(conn, "jobs", "reserved_bytes", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(conn, "jobs", "queue_reason", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "jobs", "scheduling_mode", "TEXT NOT NULL DEFAULT 'fixed'")
            self._ensure_column(conn, "jobs", "assignment_state", "TEXT NOT NULL DEFAULT 'bound'")
            self._ensure_column(conn, "jobs", "eligible_accounts", "TEXT NOT NULL DEFAULT '{}'")
            self._ensure_column(conn, "jobs", "callback_kernel_ref", "TEXT NOT NULL DEFAULT ''")
            # Existing paused uploads receive a full lease when this schema is first installed.
            conn.execute("UPDATE jobs SET upload_activity_at = ? WHERE upload_activity_at IS NULL", (now_ts(),))
            conn.execute("""UPDATE jobs SET reserved_bytes=MAX(0, 3*(dataset_size+kernel_size)-
                         COALESCE((SELECT SUM(size) FROM chunks WHERE chunks.job_id=jobs.job_id), 0))
                         WHERE status='receiving' AND reserved_bytes=0""")
            conn.execute("CREATE INDEX IF NOT EXISTS logs_job_id_id ON logs(job_id, id)")
            conn.execute("CREATE INDEX IF NOT EXISTS jobs_status_created ON jobs(status, created_at)")
            conn.execute("CREATE INDEX IF NOT EXISTS jobs_retention ON jobs(cleaned_at, completed_at)")
            self._ensure_cache_key_dimension(conn, "kaggle_dataset_cache")
            self._ensure_cache_key_dimension(conn, "kaggle_last_job")

    def _ensure_column(self, conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
        columns = {
            row["name"]
            for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in columns:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def _ensure_cache_key_dimension(self, conn: sqlite3.Connection, table: str) -> None:
        columns = conn.execute(f"PRAGMA table_info({table})").fetchall()
        column_names = {row["name"] for row in columns}
        pk_columns = [row["name"] for row in sorted(columns, key=lambda row: row["pk"]) if row["pk"]]
        desired_pk = ["kaggle_key_id", "dataset_ref", "payload_hash"]
        if "kaggle_key_id" in column_names and pk_columns == desired_pk:
            return

        backup = f"{table}_legacy"
        key_expr = "COALESCE(kaggle_key_id, '')" if "kaggle_key_id" in column_names else "''"
        conn.execute(f"ALTER TABLE {table} RENAME TO {backup}")
        if table == "kaggle_dataset_cache":
            conn.execute(
                """
                CREATE TABLE kaggle_dataset_cache (
                    kaggle_key_id TEXT NOT NULL DEFAULT '',
                    dataset_ref TEXT NOT NULL,
                    payload_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    dataset_status TEXT NOT NULL DEFAULT '',
                    source_job_id TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (kaggle_key_id, dataset_ref, payload_hash)
                )
                """
            )
            conn.execute(
                f"""
                INSERT OR REPLACE INTO kaggle_dataset_cache (
                    kaggle_key_id, dataset_ref, payload_hash, status, dataset_status,
                    source_job_id, created_at, updated_at
                )
                SELECT
                    {key_expr}, dataset_ref, payload_hash, status,
                    dataset_status, source_job_id, created_at, updated_at
                FROM {backup}
                """
            )
        else:
            conn.execute(
                """
                CREATE TABLE kaggle_last_job (
                    kaggle_key_id TEXT NOT NULL DEFAULT '',
                    dataset_ref TEXT NOT NULL,
                    payload_hash TEXT NOT NULL,
                    dataset_status TEXT NOT NULL DEFAULT '',
                    job_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (kaggle_key_id, dataset_ref, payload_hash)
                )
                """
            )
            conn.execute(
                f"""
                INSERT OR REPLACE INTO kaggle_last_job (
                    kaggle_key_id, dataset_ref, payload_hash, dataset_status,
                    job_id, created_at, updated_at
                )
                SELECT
                    {key_expr}, dataset_ref, payload_hash,
                    dataset_status, job_id, created_at, updated_at
                FROM {backup}
                """
            )
        conn.execute(f"DROP TABLE {backup}")

    def create_job(self, values: dict[str, Any]) -> None:
        stamp = now_ts()
        payload = {
            **values,
            "display_name": values.get("display_name"),
            "status": "receiving",
            "progress": 0,
            "dataset_status": "",
            "kernel_status": "",
            "kaggle_output": "",
            "error": "",
            "payload_hash": values.get("payload_hash", ""),
            "dataset_id": values.get("dataset_id", ""),
            "identity_sha256": values.get("identity_sha256", ""),
            "run_id": values.get("run_id", ""),
            "run_identity_sha256": values.get("run_identity_sha256", ""),
            "artifact_contract": values.get("artifact_contract")
            or (
                "patchcore"
                if all(
                    values.get(field)
                    for field in (
                        "dataset_id",
                        "identity_sha256",
                        "run_id",
                        "run_identity_sha256",
                    )
                )
                else "yolo"
            ),
            "callback_token_sha256": values.get("callback_token_sha256", ""),
            "relay_token_id": values.get("relay_token_id", ""),
            "kaggle_key_id": values.get("kaggle_key_id", ""),
            "artifact_path": "",
            "cancel_requested_at": None,
            "cancel_reason": "",
            "created_at": stamp,
            "updated_at": stamp,
            "completed_at": None,
            "upload_activity_at": stamp,
            "reserved_bytes": values.get("reserved_bytes", 0),
            "scheduling_mode": values.get("scheduling_mode", "fixed"),
            "assignment_state": values.get("assignment_state", "bound"),
            "eligible_accounts": values.get("eligible_accounts", "{}"),
            "callback_kernel_ref": values.get("callback_kernel_ref", ""),
        }
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, dataset_ref, kernel_ref, display_name,
                    dataset_archive_sha256, kernel_archive_sha256,
                    dataset_size, kernel_size, chunk_size,
                    status, progress, dataset_status, kernel_status,
                    kaggle_output, error, payload_hash,
                    dataset_id, identity_sha256, run_id, run_identity_sha256,
                    artifact_contract,
                    callback_token_sha256,
                    relay_token_id, kaggle_key_id, artifact_path,
                    cancel_requested_at, cancel_reason,
                    created_at, updated_at, completed_at, upload_activity_at, reserved_bytes,
                    scheduling_mode, assignment_state, eligible_accounts, callback_kernel_ref
                ) VALUES (
                    :job_id, :dataset_ref, :kernel_ref, :display_name,
                    :dataset_archive_sha256, :kernel_archive_sha256,
                    :dataset_size, :kernel_size, :chunk_size,
                    :status, :progress, :dataset_status, :kernel_status,
                    :kaggle_output, :error, :payload_hash,
                    :dataset_id, :identity_sha256, :run_id, :run_identity_sha256,
                    :artifact_contract,
                    :callback_token_sha256,
                    :relay_token_id, :kaggle_key_id, :artifact_path,
                    :cancel_requested_at, :cancel_reason,
                    :created_at, :updated_at, :completed_at, :upload_activity_at, :reserved_bytes,
                    :scheduling_mode, :assignment_state, :eligible_accounts, :callback_kernel_ref
                )
                """,
                payload,
            )

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row) if row else None

    @staticmethod
    def _job_visibility_conditions(
        kaggle_key_ids: Optional[set[str]],
        relay_token_id: Optional[str],
        include_unowned: bool = False,
    ) -> tuple[list[str], list[Any]]:
        conditions: list[str] = []
        params: list[Any] = []
        if kaggle_key_ids is not None:
            if not kaggle_key_ids:
                conditions.append("0")
            else:
                placeholders = ", ".join("?" for _ in kaggle_key_ids)
                conditions.append(
                    f"(kaggle_key_id IN ({placeholders}) OR "
                    f"(scheduling_mode='dynamic' AND assignment_state='pending' AND "
                    f"EXISTS (SELECT 1 FROM json_each(jobs.eligible_accounts) AS account "
                    f"WHERE account.key IN ({placeholders}))))"
                )
                params.extend(sorted(kaggle_key_ids))
                params.extend(sorted(kaggle_key_ids))
        if relay_token_id is not None:
            conditions.append(
                "(relay_token_id = ? OR relay_token_id = '')" if include_unowned else "relay_token_id = ?"
            )
            params.append(relay_token_id)
        return conditions, params

    def job_status_counts(
        self,
        kaggle_key_ids: Optional[set[str]] = None,
        relay_token_id: Optional[str] = None,
    ) -> dict[str, int]:
        conditions, params = self._job_visibility_conditions(kaggle_key_ids, relay_token_id)
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT status, COUNT(*) AS count FROM jobs {where} GROUP BY status", params,
            ).fetchall()
        return {row["status"]: row["count"] for row in rows}

    def list_jobs(
        self,
        kaggle_key_ids: Optional[set[str]] = None,
        relay_token_id: Optional[str] = None,
        statuses: Optional[set[str]] = None,
        include_unowned: bool = False,
        limit: int = 50,
        search: str = "",
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 200))
        with self.connect() as conn:
            conditions, params = self._job_visibility_conditions(
                kaggle_key_ids, relay_token_id, include_unowned,
            )
            query = search.strip()
            if query:
                fields = ("job_id", "dataset_ref", "kernel_ref", "display_name", "kaggle_key_id", "error")
                conditions.append("(" + " OR ".join(
                    f"instr(lower({field}), lower(?)) > 0" for field in fields
                ) + ")")
                params.extend([query] * len(fields))
            if statuses is not None:
                if not statuses:
                    return []
                placeholders = ", ".join("?" for _ in statuses)
                conditions.append(f"status IN ({placeholders})")
                params.extend(sorted(statuses))

            where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
            rows = conn.execute(
                f"""
                SELECT * FROM jobs
                {where}
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (*params, safe_limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_job_record(self, job_id: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM chunks WHERE job_id = ?", (job_id,))
            conn.execute("DELETE FROM logs WHERE job_id = ?", (job_id,))
            conn.execute("DELETE FROM kaggle_last_job WHERE job_id = ?", (job_id,))
            # The remote dataset is still reusable; only detach its provenance.
            conn.execute("UPDATE kaggle_dataset_cache SET source_job_id = '' WHERE source_job_id = ?", (job_id,))
            conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))

    def get_latest_job_by_kernel_ref(
        self,
        kernel_ref: str,
        kaggle_key_ids: Optional[set[str]] = None,
        relay_token_id: Optional[str] = None,
        include_unowned: bool = False,
    ) -> Optional[dict[str, Any]]:
        jobs = self.get_jobs_by_kernel_ref(
            kernel_ref,
            kaggle_key_ids=kaggle_key_ids,
            relay_token_id=relay_token_id,
            include_unowned=include_unowned,
            limit=1,
        )
        return jobs[0] if jobs else None

    def get_jobs_by_kernel_ref(
        self,
        kernel_ref: str,
        kaggle_key_ids: Optional[set[str]] = None,
        relay_token_id: Optional[str] = None,
        include_unowned: bool = False,
        limit: int = 30,
        include_callback_alias: bool = False,
    ) -> list[dict[str, Any]]:
        with self.connect() as conn:
            conditions = ["(kernel_ref = ? OR (scheduling_mode='dynamic' AND callback_kernel_ref = ?))"
                          if include_callback_alias else "kernel_ref = ?"]
            params: list[Any] = [kernel_ref, kernel_ref] if include_callback_alias else [kernel_ref]
            if kaggle_key_ids is not None:
                if not kaggle_key_ids:
                    return []
                placeholders = ", ".join("?" for _ in kaggle_key_ids)
                conditions.append(f"kaggle_key_id IN ({placeholders})")
                params.extend(sorted(kaggle_key_ids))
            if relay_token_id is not None:
                if include_unowned:
                    conditions.append("(relay_token_id = ? OR relay_token_id = '')")
                else:
                    conditions.append("relay_token_id = ?")
                params.append(relay_token_id)

            rows = conn.execute(
                f"""
                SELECT * FROM jobs
                WHERE {' AND '.join(conditions)}
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (*params, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_jobs_by_status(self, statuses: set[str] | list[str] | tuple[str, ...]) -> list[dict[str, Any]]:
        if not statuses:
            return []
        ordered_statuses = sorted(set(statuses))
        placeholders = ", ".join("?" for _ in ordered_statuses)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM jobs
                WHERE status IN ({placeholders})
                ORDER BY created_at ASC
                """,
                ordered_statuses,
            ).fetchall()
        return [dict(row) for row in rows]

    def update_job(self, job_id: str, **values: Any) -> None:
        if not values:
            return
        values["updated_at"] = now_ts()
        if values.get("status") in {"complete", "failed", "canceled"}:
            values.setdefault("completed_at", now_ts())
            values.update(reserved_bytes=0, queue_reason="")
        assignments = ", ".join(f"{key} = :{key}" for key in values)
        payload = {"job_id": job_id, **values}
        with self.connect() as conn:
            conn.execute(f"UPDATE jobs SET {assignments} WHERE job_id = :job_id", payload)

    def update_job_if_status(
        self,
        job_id: str,
        expected_statuses: set[str] | list[str] | tuple[str, ...],
        *,
        require_not_canceled: bool = False,
        expected_kernel_status: str | None = None,
        **values: Any,
    ) -> bool:
        ordered_statuses = sorted(set(expected_statuses))
        if not ordered_statuses or not values:
            return False
        values["updated_at"] = now_ts()
        if values.get("status") in {"complete", "failed", "canceled"}:
            values.setdefault("completed_at", now_ts())
            values.update(reserved_bytes=0, queue_reason="")
        assignments = ", ".join(f"{key} = :{key}" for key in values)
        status_placeholders = ", ".join(
            f":expected_status_{index}"
            for index in range(len(ordered_statuses))
        )
        payload = {
            "job_id": job_id,
            "expected_kernel_status": expected_kernel_status,
            **values,
            **{
                f"expected_status_{index}": status
                for index, status in enumerate(ordered_statuses)
            },
        }
        with self.connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE jobs
                SET {assignments}
                WHERE job_id = :job_id
                  AND status IN ({status_placeholders})
                  {"AND kernel_status = :expected_kernel_status" if expected_kernel_status is not None else ""}
                  {"AND cancel_requested_at IS NULL" if require_not_canceled else ""}
                """,
                payload,
            )
        return cursor.rowcount == 1

    def finalize_job(
        self,
        job_id: str,
        preferred_status: str,
        **values: Any,
    ) -> Optional[str]:
        if preferred_status not in {"complete", "failed", "canceled"}:
            raise ValueError(f"invalid terminal job status: {preferred_status}")
        if "status" in values:
            raise ValueError("finalize_job sets status atomically")

        stamp = now_ts()
        values["updated_at"] = stamp
        values["completed_at"] = stamp
        values.update(reserved_bytes=0, queue_reason="")
        assignments = ", ".join(f"{key} = :{key}" for key in values)
        payload = {
            "job_id": job_id,
            "preferred_status": preferred_status,
            **values,
        }
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT stop_details, status, cancel_requested_at FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row and row["status"] not in {"complete", "failed", "canceled"} and row["stop_details"] in {"", "{}"}:
                canceled = row["cancel_requested_at"] is not None or row["status"] == "cancel_requested"
                outcome = "canceled" if canceled else preferred_status
                reason = {"complete": "completed_unknown", "failed": "relay_failed", "canceled": "user_canceled"}[outcome]
                details = {"reason": reason, "source": "relay", "confidence": "unknown",
                           "message": "Relay processing ended; a specific training stop reason was not observed."}
                conn.execute("UPDATE jobs SET stop_details = ? WHERE job_id = ?",
                             (json.dumps(details), job_id))
                conn.execute("INSERT INTO logs (job_id, created_at, message) VALUES (?, ?, ?)",
                             (job_id, stamp, "STOP_DETAILS " + json.dumps(details)))
            conn.execute(
                f"""
                UPDATE jobs
                SET status = CASE
                        WHEN cancel_requested_at IS NOT NULL
                          OR status = 'cancel_requested'
                        THEN 'canceled'
                        ELSE :preferred_status
                    END,
                    {assignments}
                WHERE job_id = :job_id
                  AND status NOT IN ('complete', 'failed', 'canceled')
                """,
                payload,
            )
            row = conn.execute(
                "SELECT status FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        return str(row["status"]) if row else None

    def record_stop_details(self, job_id: str, details: dict, *, expected_statuses=None) -> None:
        """Persist the observation separately from progress and artifact processing."""
        from app.security import redact_secrets

        stamp = now_ts()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT stop_details FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return
            try:
                previous = json.loads(row["stop_details"] or "{}")
            except (TypeError, ValueError):
                previous = {}
            if not isinstance(previous, dict):
                previous = {}
            details = dict(details)
            training_reasons = {"early_stopping", "epochs_completed", "time_budget"}
            if (details.get("reason") == "training_stopped" and previous
                    and previous.get("reason") not in {"training_stopped", "unknown", "monitoring_timeout", "status_unavailable"}):
                # Late runtime evidence can enrich, but never replace, an outcome.
                incoming = details
                details = dict(previous)
                if incoming.get("training_reason") in training_reasons:
                    details.setdefault("training_reason", incoming["training_reason"])
                    for field in ("epoch", "epochs", "best_epoch", "patience", "elapsed_seconds"):
                        if field in incoming:
                            details.setdefault(field, incoming[field])
            training = previous.get("training_reason") or previous.get("reason")
            incoming_training = details.get("training_reason") or details.get("reason")
            if training in training_reasons and incoming_training == training:
                for field in ("epoch", "epochs", "best_epoch", "patience", "elapsed_seconds"):
                    if field in previous:
                        details.setdefault(field, previous[field])
            if training in training_reasons and not details.get("training_reason") and details.get("reason") not in training_reasons:
                # A later log-fetch failure must not erase a received runtime stop.
                details["training_reason"] = training
                for field in ("epoch", "epochs", "best_epoch", "patience", "elapsed_seconds"):
                    if field in previous:
                        details.setdefault(field, previous[field])
                if (details.get("reason") == "completed_unknown" and previous.get("confidence") == "confirmed"
                        and previous.get("source") in {"runtime", "logs"}):
                    details.update(reason=training, source=previous["source"], confidence="confirmed",
                                   message="Kaggle completed; the previously recorded training stop reason is retained.")
            encoded = redact_secrets(json.dumps(details, ensure_ascii=False, sort_keys=True))
            if row["stop_details"] == encoded:
                return
            query = "UPDATE jobs SET stop_details = ?, updated_at = ? WHERE job_id = ?"
            params = [encoded, stamp, job_id]
            if expected_statuses is not None:
                if not expected_statuses:
                    return
                query += " AND status IN (" + ",".join("?" for _ in expected_statuses) + ")"
                params.extend(sorted(expected_statuses))
            if not conn.execute(query, params).rowcount:
                return
            conn.execute("INSERT INTO logs (job_id, created_at, message) VALUES (?, ?, ?)",
                         (job_id, stamp, "STOP_DETAILS " + encoded))

    def add_chunk(
        self,
        job_id: str,
        archive_type: str,
        chunk_index: int,
        size: int,
        sha256: str,
    ) -> None:
        with self.connect() as conn:
            previous = conn.execute(
                "SELECT size FROM chunks WHERE job_id=? AND archive_type=? AND chunk_index=?",
                (job_id, archive_type, chunk_index),
            ).fetchone()
            conn.execute(
                """
                INSERT OR REPLACE INTO chunks (
                    job_id, archive_type, chunk_index, size, sha256, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (job_id, archive_type, chunk_index, size, sha256, now_ts()),
            )
            conn.execute(
                """UPDATE jobs SET upload_activity_at=?, updated_at=?,
                   reserved_bytes=MAX(0, reserved_bytes-?) WHERE job_id=?""",
                (now_ts(), now_ts(), max(0, size - (previous["size"] if previous else 0)), job_id),
            )

    def touch_upload(self, job_id: str) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE jobs SET upload_activity_at=? WHERE job_id=? AND status='receiving'",
                         (now_ts(), job_id))

    def total_reserved_bytes(self, excluding_job_id: str = "") -> int:
        with self.connect() as conn:
            row = conn.execute("SELECT COALESCE(SUM(reserved_bytes), 0) FROM jobs WHERE job_id<>?",
                               (excluding_job_id,)).fetchone()
        return int(row[0])

    def stale_receiving(self, cutoff: float, created_cutoff: float = 0) -> list[str]:
        with self.connect() as conn:
            rows = conn.execute("SELECT job_id FROM jobs WHERE status='receiving' "
                                "AND (upload_activity_at<? OR created_at<=?)",
                                (cutoff, created_cutoff)).fetchall()
        return [row[0] for row in rows]

    def get_chunk(
        self,
        job_id: str,
        archive_type: str,
        chunk_index: int,
    ) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM chunks
                WHERE job_id = ? AND archive_type = ? AND chunk_index = ?
                """,
                (job_id, archive_type, chunk_index),
            ).fetchone()
        return dict(row) if row else None

    def chunks_for(self, job_id: str, archive_type: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chunks
                WHERE job_id = ? AND archive_type = ?
                ORDER BY chunk_index
                """,
                (job_id, archive_type),
            ).fetchall()
        return [dict(row) for row in rows]

    def accepted_chunks(self, job_id: str) -> dict[str, list[int]]:
        return {
            "dataset": [row["chunk_index"] for row in self.chunks_for(job_id, "dataset")],
            "kernel": [row["chunk_index"] for row in self.chunks_for(job_id, "kernel")],
        }

    def append_log(self, job_id: str, message: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO logs (job_id, created_at, message) VALUES (?, ?, ?)",
                (job_id, now_ts(), message),
            )
            self._trim_job_logs(conn, job_id)

    def _trim_job_logs(self, conn: sqlite3.Connection, job_id: str) -> None:
        conn.execute(
            """DELETE FROM logs WHERE job_id=? AND id < (
               SELECT id FROM logs WHERE job_id=? ORDER BY id DESC LIMIT 1 OFFSET ?)""",
            (job_id, job_id, self.max_logs_per_job - 1),
        )

    def trim_logs(self) -> None:
        with self.connect() as conn:
            for row in conn.execute("SELECT DISTINCT job_id FROM logs").fetchall():
                self._trim_job_logs(conn, row[0])

    def recent_logs(self, job_id: str, limit: int = 30) -> list[str]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT message FROM logs
                WHERE job_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (job_id, limit),
            ).fetchall()
        return [row["message"] for row in reversed(rows)]

    def get_dataset_cache(
        self,
        dataset_ref: str,
        payload_hash: str,
        kaggle_key_id: str = "",
    ) -> Optional[dict[str, Any]]:
        if not payload_hash:
            return None
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM kaggle_dataset_cache
                WHERE kaggle_key_id = ? AND dataset_ref = ? AND payload_hash = ?
                """,
                (kaggle_key_id, dataset_ref, payload_hash),
            ).fetchone()
        return dict(row) if row else None

    def get_current_dataset_cache(
        self,
        dataset_ref: str,
        kaggle_key_id: str = "",
    ) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM kaggle_dataset_cache
                WHERE kaggle_key_id = ? AND dataset_ref = ?
                ORDER BY updated_at DESC, rowid DESC
                LIMIT 1
                """,
                (kaggle_key_id, dataset_ref),
            ).fetchone()
        return dict(row) if row else None

    def upsert_dataset_cache(
        self,
        dataset_ref: str,
        payload_hash: str,
        status: str,
        dataset_status: str,
        source_job_id: str,
        kaggle_key_id: str = "",
    ) -> None:
        if not payload_hash:
            return
        stamp = now_ts()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO kaggle_dataset_cache (
                    kaggle_key_id, dataset_ref, payload_hash, status, dataset_status,
                    source_job_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(kaggle_key_id, dataset_ref, payload_hash) DO UPDATE SET
                    status = excluded.status,
                    dataset_status = excluded.dataset_status,
                    source_job_id = excluded.source_job_id,
                    updated_at = excluded.updated_at
                """,
                (
                    kaggle_key_id,
                    dataset_ref,
                    payload_hash,
                    status,
                    dataset_status,
                    source_job_id,
                    stamp,
                    stamp,
                ),
            )

    def get_last_dataset_job(
        self,
        dataset_ref: str,
        payload_hash: str,
        kaggle_key_id: str = "",
    ) -> Optional[dict[str, Any]]:
        if not payload_hash:
            return None
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM kaggle_last_job
                WHERE kaggle_key_id = ? AND dataset_ref = ? AND payload_hash = ?
                """,
                (kaggle_key_id, dataset_ref, payload_hash),
            ).fetchone()
        return dict(row) if row else None

    def get_current_last_dataset_job(
        self,
        dataset_ref: str,
        kaggle_key_id: str = "",
    ) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM kaggle_last_job
                WHERE kaggle_key_id = ? AND dataset_ref = ?
                ORDER BY updated_at DESC, rowid DESC
                LIMIT 1
                """,
                (kaggle_key_id, dataset_ref),
            ).fetchone()
        return dict(row) if row else None

    def upsert_last_dataset_job(
        self,
        dataset_ref: str,
        payload_hash: str,
        dataset_status: str,
        job_id: str,
        kaggle_key_id: str = "",
    ) -> None:
        if not payload_hash:
            return
        stamp = now_ts()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO kaggle_last_job (
                    kaggle_key_id, dataset_ref, payload_hash, dataset_status,
                    job_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(kaggle_key_id, dataset_ref, payload_hash) DO UPDATE SET
                    dataset_status = excluded.dataset_status,
                    job_id = excluded.job_id,
                    updated_at = excluded.updated_at
                """,
                (kaggle_key_id, dataset_ref, payload_hash, dataset_status, job_id, stamp, stamp),
            )

    def completed_before(self, cutoff: float) -> list[str]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT job_id FROM jobs
                WHERE completed_at IS NOT NULL AND (completed_at < ? OR cleanup_due_at IS NOT NULL)
                  AND cleaned_at IS NULL
                """,
                (cutoff,),
            ).fetchall()
        return [row["job_id"] for row in rows]

    @staticmethod
    def to_response(job: dict[str, Any], accepted_chunks: dict[str, list[int]], logs: list[str]) -> dict[str, Any]:
        response = dict(job)
        try:
            details = json.loads(response.get("stop_details") or "{}")
        except (TypeError, ValueError):
            details = {}
        response["stop_details"] = details if isinstance(details, dict) else {}
        response["accepted_chunks"] = accepted_chunks
        response["recent_logs"] = logs
        return response
