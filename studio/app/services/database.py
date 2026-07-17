"""
Database Service - SQLite backend for jobs, images, prompts, and ratings.

Replaces JobManager (JSONL) and RatingsStore (JSON) with indexed SQLite.
Uses WAL mode for concurrent reads/writes, FTS5 for prompt search.
"""

import hashlib
import json
import logging
import os
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import aiosqlite

from .job_manager import Job, JobStatus, GeneratorType, CreateJobRequest

logger = logging.getLogger(__name__)

DB_PATH = Path("/data/zimage.db")
# Use relative path for local dev to avoid macOS sandbox locking issues with absolute paths
DB_PATH_LOCAL = Path("data/zimage.db")

SCHEMA_VERSION = 1

SCHEMA_SQL = """
-- Schema version tracking
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Jobs table: mirrors the Job dataclass with promoted metadata fields
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    original_prompt TEXT NOT NULL DEFAULT '',
    enhanced_prompt TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    generator TEXT NOT NULL DEFAULT 'local',
    width INTEGER NOT NULL DEFAULT 1024,
    height INTEGER NOT NULL DEFAULT 1024,
    seed INTEGER,
    num_outputs INTEGER NOT NULL DEFAULT 1,
    aspect_ratio TEXT,
    enhance_enabled INTEGER NOT NULL DEFAULT 0,
    enhance_provider TEXT,
    progress REAL NOT NULL DEFAULT 0.0,
    result_paths TEXT NOT NULL DEFAULT '[]',  -- JSON array
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT,
    external_job_id TEXT,
    batch_id TEXT,
    source_image_path TEXT,
    img2img_strength REAL,
    -- Promoted metadata fields (frequently queried)
    model TEXT,
    job_type TEXT,           -- txt2img, img2img, inpaint, outpaint, enhance
    steps INTEGER,
    guidance_scale REAL,
    negative_prompt TEXT,
    direction TEXT,          -- outpaint direction
    extend_pixels INTEGER,   -- outpaint pixels
    remote_device_id TEXT,
    -- Remaining metadata as JSON
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

-- Prompts table: deduplicated prompt store
CREATE TABLE IF NOT EXISTS prompts (
    hash TEXT PRIMARY KEY,     -- SHA-1 of prompt text
    text TEXT NOT NULL,
    use_count INTEGER NOT NULL DEFAULT 1,
    rating INTEGER,
    first_used_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Images table: one row per generated image file
CREATE TABLE IF NOT EXISTS images (
    path TEXT PRIMARY KEY,          -- web-servable path like /outputs/web_jobs/xxx/yyy.png
    filename TEXT NOT NULL,
    job_id TEXT,                     -- FK to jobs(id), nullable for orphan images
    prompt_hash TEXT,                -- FK to prompts(hash)
    -- Denormalized fields for fast gallery queries
    model TEXT,
    seed TEXT,
    width INTEGER,
    height INTEGER,
    created_at TEXT NOT NULL,
    prompt_text TEXT,
    prompt_preview TEXT,
    job_type TEXT,
    generator TEXT,
    strength REAL,
    guidance_scale REAL,
    direction TEXT,
    extend_pixels INTEGER,
    original_image TEXT,
    enhancement_stage TEXT,
    enhancement_level TEXT,
    refinement_strength REAL,
    external_job_id TEXT,
    remote_job_id TEXT,
    local_job_id TEXT
);

-- Image ratings table
CREATE TABLE IF NOT EXISTS image_ratings (
    image_path TEXT PRIMARY KEY,
    image_rating INTEGER,
    favorite INTEGER NOT NULL DEFAULT 0,
    retry INTEGER NOT NULL DEFAULT 0,
    tags TEXT NOT NULL DEFAULT '[]',   -- JSON array
    notes TEXT,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Tags table for normalized tag system
CREATE TABLE IF NOT EXISTS tags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL
);

-- Image-tags junction table
CREATE TABLE IF NOT EXISTS image_tags (
    image_path TEXT NOT NULL,
    tag_id INTEGER NOT NULL,
    PRIMARY KEY (image_path, tag_id),
    FOREIGN KEY (image_path) REFERENCES images(path),
    FOREIGN KEY (tag_id) REFERENCES tags(id)
);

-- FTS5 virtual table for full-text prompt search
CREATE VIRTUAL TABLE IF NOT EXISTS prompts_fts USING fts5(
    text,
    content='prompts',
    content_rowid='rowid'
);

-- Triggers to keep FTS in sync
CREATE TRIGGER IF NOT EXISTS prompts_ai AFTER INSERT ON prompts BEGIN
    INSERT INTO prompts_fts(rowid, text) VALUES (new.rowid, new.text);
END;
CREATE TRIGGER IF NOT EXISTS prompts_ad AFTER DELETE ON prompts BEGIN
    INSERT INTO prompts_fts(prompts_fts, rowid, text) VALUES('delete', old.rowid, old.text);
END;
CREATE TRIGGER IF NOT EXISTS prompts_au AFTER UPDATE ON prompts BEGIN
    INSERT INTO prompts_fts(prompts_fts, rowid, text) VALUES('delete', old.rowid, old.text);
    INSERT INTO prompts_fts(rowid, text) VALUES (new.rowid, new.text);
END;

-- Indexes
CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs(status, created_at);
CREATE INDEX IF NOT EXISTS idx_jobs_model ON jobs(model);
CREATE INDEX IF NOT EXISTS idx_jobs_batch ON jobs(batch_id);
CREATE INDEX IF NOT EXISTS idx_jobs_external ON jobs(external_job_id);
CREATE INDEX IF NOT EXISTS idx_images_created ON images(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_images_model_created ON images(model, created_at);
CREATE INDEX IF NOT EXISTS idx_images_prompt ON images(prompt_hash);
CREATE INDEX IF NOT EXISTS idx_images_job ON images(job_id);
CREATE INDEX IF NOT EXISTS idx_image_ratings_favorite ON image_ratings(favorite);
CREATE INDEX IF NOT EXISTS idx_image_ratings_rating ON image_ratings(image_rating);
"""


def _split_schema_sql(sql: str) -> list[str]:
    """Split schema SQL into individual statements, handling trigger bodies."""
    statements = []
    current = []
    in_trigger = False
    for line in sql.split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith("--"):
            continue
        current.append(line)
        upper = stripped.upper()
        if upper.startswith("CREATE TRIGGER"):
            in_trigger = True
        if in_trigger:
            if stripped.rstrip(";").upper() == "END":
                statements.append("\n".join(current))
                current = []
                in_trigger = False
        elif stripped.endswith(";"):
            statements.append("\n".join(current))
            current = []
    if current:
        stmt = "\n".join(current).strip()
        if stmt:
            statements.append(stmt)
    return statements


def _get_db_path() -> Path:
    if DB_PATH.parent.exists():
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        return DB_PATH
    DB_PATH_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    return DB_PATH_LOCAL


def hash_prompt(prompt: str) -> str:
    """Create a stable SHA-1 hash for a prompt string."""
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()


class DatabaseService:
    """
    Async SQLite database service for Z-Image Web.

    Provides all CRUD operations for jobs, images, prompts, and ratings.
    Uses WAL mode and connection pooling via aiosqlite.
    """

    def __init__(self):
        self._db: Optional[aiosqlite.Connection] = None
        self._db_path = _get_db_path()

    async def initialize(self) -> None:
        """Open connection, set pragmas, create schema."""
        logger.info(f"Initializing database at {self._db_path}")
        self._db = await aiosqlite.connect(str(self._db_path))
        self._db.row_factory = aiosqlite.Row

        # Performance pragmas
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.execute("PRAGMA synchronous=NORMAL")
        await self._db.execute("PRAGMA cache_size=-64000")  # 64MB cache
        await self._db.execute("PRAGMA foreign_keys=ON")
        await self._db.execute("PRAGMA busy_timeout=5000")

        # Create schema using individual execute() calls
        # (executescript corrupts the aiosqlite connection state)
        for stmt in _split_schema_sql(SCHEMA_SQL):
            await self._db.execute(stmt)
        await self._db.commit()

        # Record schema version
        async with self._db.execute(
            "SELECT MAX(version) FROM schema_version"
        ) as cursor:
            row = await cursor.fetchone()
            current = row[0] if row and row[0] else 0

        if current < SCHEMA_VERSION:
            await self._db.execute(
                "INSERT OR REPLACE INTO schema_version (version, applied_at) VALUES (?, ?)",
                (SCHEMA_VERSION, datetime.now().isoformat()),
            )

        await self._db.commit()
        logger.info(f"Database initialized (schema v{SCHEMA_VERSION})")

    async def close(self) -> None:
        """Close the database connection."""
        if self._db:
            await self._db.close()
            self._db = None
            logger.info("Database connection closed")

    # ═══════════════════════════════════════════════════════════════════════
    # JOB OPERATIONS
    # ═══════════════════════════════════════════════════════════════════════

    def _job_id(self) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique = uuid.uuid4().hex[:8]
        return f"job_{timestamp}_{unique}"

    def _promote_metadata(self, metadata: dict) -> tuple[dict, dict]:
        """Split metadata into promoted columns and remaining JSON."""
        promoted_keys = {
            "model", "type", "steps", "guidance_scale", "negative_prompt",
            "direction", "extend_pixels", "remote_device_id",
        }
        promoted = {}
        remaining = {}
        for k, v in metadata.items():
            if k in promoted_keys:
                promoted[k] = v
            else:
                remaining[k] = v
        return promoted, remaining

    async def create_job(self, request: CreateJobRequest | dict[str, Any]) -> Job:
        """Create a new job and persist to database."""
        if isinstance(request, dict):
            request = CreateJobRequest(
                prompt=request["prompt"],
                width=request.get("width", 1024),
                height=request.get("height", 1024),
                seed=request.get("seed"),
                num_outputs=request.get("num_outputs", 1),
                aspect_ratio=request.get("aspect_ratio"),
                generator=GeneratorType(request.get("generator", "local")),
                enhance_enabled=request.get("enhance_enabled", False),
                enhance_provider=request.get("enhance_provider"),
                batch_id=request.get("batch_id"),
                source_image_path=request.get("source_image_path"),
                img2img_strength=request.get("img2img_strength"),
                metadata=request.get("metadata", {}),
            )

        job_id = self._job_id()
        now = datetime.now()
        promoted, remaining = self._promote_metadata(request.metadata)

        job = Job(
            id=job_id,
            original_prompt=request.prompt,
            status=JobStatus.PENDING,
            generator=request.generator,
            width=request.width,
            height=request.height,
            seed=request.seed,
            num_outputs=request.num_outputs,
            aspect_ratio=request.aspect_ratio,
            enhance_enabled=request.enhance_enabled,
            enhance_provider=request.enhance_provider,
            batch_id=request.batch_id,
            source_image_path=request.source_image_path,
            img2img_strength=request.img2img_strength,
            metadata=request.metadata,
            created_at=now,
            updated_at=now,
        )

        await self._db.execute(
            """INSERT INTO jobs (
                id, original_prompt, enhanced_prompt, status, generator,
                width, height, seed, num_outputs, aspect_ratio,
                enhance_enabled, enhance_provider, progress,
                result_paths, error, created_at, updated_at, completed_at,
                external_job_id, batch_id, source_image_path, img2img_strength,
                model, job_type, steps, guidance_scale, negative_prompt,
                direction, extend_pixels, remote_device_id, metadata_json
            ) VALUES (
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?
            )""",
            (
                job_id, request.prompt, None, JobStatus.PENDING.value, request.generator.value,
                request.width, request.height, request.seed, request.num_outputs, request.aspect_ratio,
                int(request.enhance_enabled), request.enhance_provider, 0.0,
                "[]", None, now.isoformat(), now.isoformat(), None,
                None, request.batch_id, request.source_image_path, request.img2img_strength,
                promoted.get("model"), promoted.get("type"), promoted.get("steps"),
                promoted.get("guidance_scale"), promoted.get("negative_prompt"),
                promoted.get("direction"), promoted.get("extend_pixels"),
                promoted.get("remote_device_id"), json.dumps(remaining),
            ),
        )
        await self._db.commit()
        return job

    async def get_job(self, job_id: str) -> Optional[Job]:
        """Get a job by ID."""
        async with self._db.execute(
            "SELECT * FROM jobs WHERE id = ?", (job_id,)
        ) as cursor:
            row = await cursor.fetchone()
            if row is None:
                return None
            return self._row_to_job(row)

    def _row_to_job(self, row: aiosqlite.Row) -> Job:
        """Convert a database row to a Job dataclass."""
        # Reconstruct full metadata from promoted columns + remaining JSON
        remaining = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
        metadata = dict(remaining)
        if row["model"]:
            metadata["model"] = row["model"]
        if row["job_type"]:
            metadata["type"] = row["job_type"]
        if row["steps"] is not None:
            metadata["steps"] = row["steps"]
        if row["guidance_scale"] is not None:
            metadata["guidance_scale"] = row["guidance_scale"]
        if row["negative_prompt"]:
            metadata["negative_prompt"] = row["negative_prompt"]
        if row["direction"]:
            metadata["direction"] = row["direction"]
        if row["extend_pixels"] is not None:
            metadata["extend_pixels"] = row["extend_pixels"]
        if row["remote_device_id"]:
            metadata["remote_device_id"] = row["remote_device_id"]

        created_at = datetime.fromisoformat(row["created_at"]) if row["created_at"] else datetime.now()
        updated_at = datetime.fromisoformat(row["updated_at"]) if row["updated_at"] else datetime.now()
        completed_at = datetime.fromisoformat(row["completed_at"]) if row["completed_at"] else None

        return Job(
            id=row["id"],
            original_prompt=row["original_prompt"] or "",
            enhanced_prompt=row["enhanced_prompt"],
            status=JobStatus(row["status"]),
            generator=GeneratorType(row["generator"]),
            width=row["width"],
            height=row["height"],
            seed=row["seed"],
            num_outputs=row["num_outputs"],
            aspect_ratio=row["aspect_ratio"],
            enhance_enabled=bool(row["enhance_enabled"]),
            enhance_provider=row["enhance_provider"],
            progress=row["progress"],
            result_paths=json.loads(row["result_paths"]) if row["result_paths"] else [],
            error=row["error"],
            created_at=created_at,
            updated_at=updated_at,
            completed_at=completed_at,
            external_job_id=row["external_job_id"],
            batch_id=row["batch_id"],
            source_image_path=row["source_image_path"],
            img2img_strength=row["img2img_strength"],
            metadata=metadata,
        )

    async def update_job(
        self,
        job_id: str,
        status: Optional[JobStatus] = None,
        result_paths: Optional[list[str]] = None,
        error: Optional[str] = None,
        enhanced_prompt: Optional[str] = None,
        progress: Optional[float] = None,
        external_job_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Optional[Job]:
        """Update a job's fields. Returns the updated Job or None if not found."""
        sets = []
        params = []
        now = datetime.now().isoformat()

        if status is not None:
            sets.append("status = ?")
            params.append(status.value)
            if status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
                sets.append("completed_at = ?")
                params.append(now)

        if result_paths is not None:
            sets.append("result_paths = ?")
            params.append(json.dumps(result_paths))

        if error is not None:
            sets.append("error = ?")
            params.append(error)

        if enhanced_prompt is not None:
            sets.append("enhanced_prompt = ?")
            params.append(enhanced_prompt)

        if progress is not None:
            sets.append("progress = ?")
            params.append(progress)

        if external_job_id is not None:
            sets.append("external_job_id = ?")
            params.append(external_job_id)

        if metadata is not None:
            # Merge metadata: update promoted columns + merge JSON
            promoted, remaining = self._promote_metadata(metadata)
            if promoted.get("model") is not None:
                sets.append("model = ?")
                params.append(promoted["model"])
            if promoted.get("type") is not None:
                sets.append("job_type = ?")
                params.append(promoted["type"])
            if promoted.get("steps") is not None:
                sets.append("steps = ?")
                params.append(promoted["steps"])
            if promoted.get("guidance_scale") is not None:
                sets.append("guidance_scale = ?")
                params.append(promoted["guidance_scale"])
            if promoted.get("negative_prompt") is not None:
                sets.append("negative_prompt = ?")
                params.append(promoted["negative_prompt"])
            if promoted.get("direction") is not None:
                sets.append("direction = ?")
                params.append(promoted["direction"])
            if promoted.get("extend_pixels") is not None:
                sets.append("extend_pixels = ?")
                params.append(promoted["extend_pixels"])
            if promoted.get("remote_device_id") is not None:
                sets.append("remote_device_id = ?")
                params.append(promoted["remote_device_id"])
            if remaining:
                # Merge with existing metadata_json using json_patch
                sets.append(
                    "metadata_json = json_patch(metadata_json, ?)"
                )
                params.append(json.dumps(remaining))

        if not sets:
            return await self.get_job(job_id)

        sets.append("updated_at = ?")
        params.append(now)
        params.append(job_id)

        await self._db.execute(
            f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?",
            params,
        )
        await self._db.commit()
        return await self.get_job(job_id)

    async def delete_job(self, job_id: str) -> bool:
        """Delete a job from the database."""
        cursor = await self._db.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
        await self._db.commit()
        return cursor.rowcount > 0

    async def list_jobs(
        self,
        status: Optional[JobStatus] = None,
        generator: Optional[GeneratorType] = None,
        limit: Optional[int] = None,
        offset: int = 0,
        search: Optional[str] = None,
        job_type: Optional[str] = None,
        model: Optional[str] = None,
        size_filter: Optional[str] = None,
        date_filter: Optional[str] = None,
    ) -> list[Job]:
        """List jobs with filtering, sorted by created_at DESC."""
        where, params = self._build_job_filters(
            status, generator, job_type, search, model, size_filter, date_filter
        )

        sql = f"SELECT * FROM jobs {where} ORDER BY created_at DESC"
        if limit is not None:
            sql += f" LIMIT {limit}"
        if offset:
            sql += f" OFFSET {offset}"

        async with self._db.execute(sql, params) as cursor:
            rows = await cursor.fetchall()
            return [self._row_to_job(r) for r in rows]

    async def count_jobs(
        self,
        status: Optional[JobStatus] = None,
        generator: Optional[GeneratorType] = None,
        job_type: Optional[str] = None,
        search: Optional[str] = None,
        model: Optional[str] = None,
        size_filter: Optional[str] = None,
        date_filter: Optional[str] = None,
    ) -> int:
        """Count jobs matching filters."""
        where, params = self._build_job_filters(
            status, generator, job_type, search, model, size_filter, date_filter
        )
        async with self._db.execute(
            f"SELECT COUNT(*) FROM jobs {where}", params
        ) as cursor:
            row = await cursor.fetchone()
            return row[0]

    def _build_job_filters(
        self,
        status, generator, job_type, search, model, size_filter, date_filter
    ) -> tuple[str, list]:
        """Build WHERE clause for job queries."""
        conditions = []
        params = []

        if status is not None:
            conditions.append("status = ?")
            params.append(status.value)

        if generator is not None:
            conditions.append("generator = ?")
            params.append(generator.value)

        if job_type is not None:
            conditions.append("job_type = ?")
            params.append(job_type)

        if model is not None:
            conditions.append("model = ?")
            params.append(model)

        if search:
            conditions.append(
                "(original_prompt LIKE ? OR enhanced_prompt LIKE ?)"
            )
            params.extend([f"%{search}%", f"%{search}%"])

        if size_filter:
            if size_filter == "square":
                conditions.append(
                    "CAST(width AS REAL) / NULLIF(height, 0) BETWEEN 0.9 AND 1.1"
                )
            elif size_filter == "landscape":
                conditions.append(
                    "CAST(width AS REAL) / NULLIF(height, 0) BETWEEN 1.1 AND 1.8"
                )
            elif size_filter == "portrait":
                conditions.append(
                    "CAST(width AS REAL) / NULLIF(height, 0) BETWEEN 0.55 AND 0.9"
                )
            elif size_filter == "ultrawide":
                conditions.append(
                    "(CAST(width AS REAL) / NULLIF(height, 0) > 1.8 OR "
                    "CAST(width AS REAL) / NULLIF(height, 0) < 0.55)"
                )

        if date_filter:
            now = datetime.now()
            today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
            if date_filter == "today":
                conditions.append("created_at >= ?")
                params.append(today_start.isoformat())
            elif date_filter == "yesterday":
                yesterday = today_start - timedelta(days=1)
                conditions.append("created_at >= ? AND created_at < ?")
                params.extend([yesterday.isoformat(), today_start.isoformat()])
            elif date_filter == "last_7_days":
                week_ago = today_start - timedelta(days=7)
                conditions.append("created_at >= ?")
                params.append(week_ago.isoformat())
            elif date_filter == "last_30_days":
                month_ago = today_start - timedelta(days=30)
                conditions.append("created_at >= ?")
                params.append(month_ago.isoformat())
            elif date_filter == "this_month":
                month_start = today_start.replace(day=1)
                conditions.append("created_at >= ?")
                params.append(month_start.isoformat())

        where = "WHERE " + " AND ".join(conditions) if conditions else ""
        return where, params

    async def get_unique_models(self) -> list[str]:
        """Get unique model names sorted alphabetically."""
        async with self._db.execute(
            "SELECT DISTINCT model FROM jobs WHERE model IS NOT NULL ORDER BY model"
        ) as cursor:
            rows = await cursor.fetchall()
            return [r[0] for r in rows]

    async def list_jobs_by_batch(self, batch_id: str) -> list[Job]:
        """List all jobs in a batch, sorted by creation time."""
        async with self._db.execute(
            "SELECT * FROM jobs WHERE batch_id = ? ORDER BY created_at",
            (batch_id,),
        ) as cursor:
            rows = await cursor.fetchall()
            return [self._row_to_job(r) for r in rows]

    def generate_batch_id(self) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique = uuid.uuid4().hex[:6]
        return f"batch_{timestamp}_{unique}"

    async def mark_orphaned_jobs(self, cutoff_minutes: int = 15) -> int:
        """Mark jobs stuck in active states as failed."""
        cutoff = (datetime.now() - timedelta(minutes=cutoff_minutes)).isoformat()
        active = [s.value for s in (JobStatus.PENDING, JobStatus.PROCESSING, JobStatus.QUEUED, JobStatus.ENHANCING)]
        placeholders = ",".join("?" * len(active))
        now = datetime.now().isoformat()

        cursor = await self._db.execute(
            f"""UPDATE jobs SET status = ?, error = ?, completed_at = ?, updated_at = ?
            WHERE status IN ({placeholders}) AND created_at < ?""",
            [JobStatus.FAILED.value, "Orphaned after server restart", now, now]
            + active + [cutoff],
        )
        await self._db.commit()
        count = cursor.rowcount
        if count:
            logger.info(f"Marked {count} orphaned job(s) as failed")
        return count

    async def is_job_stalled(self, job_id: str, queue_timeout_minutes: int = 30) -> bool:
        """Check if a queued job is stalled and mark it failed."""
        async with self._db.execute(
            "SELECT status, updated_at FROM jobs WHERE id = ?", (job_id,)
        ) as cursor:
            row = await cursor.fetchone()
            if row is None or row["status"] != JobStatus.QUEUED.value:
                return False

        updated_at = datetime.fromisoformat(row["updated_at"])
        elapsed = (datetime.now() - updated_at).total_seconds()
        if elapsed > queue_timeout_minutes * 60:
            now = datetime.now().isoformat()
            await self._db.execute(
                "UPDATE jobs SET status = ?, error = ?, completed_at = ?, updated_at = ? WHERE id = ?",
                (
                    JobStatus.FAILED.value,
                    f"Stuck in queue — timed out after {queue_timeout_minutes} minutes",
                    now, now, job_id,
                ),
            )
            await self._db.commit()
            logger.warning(f"Job {job_id} timed out in queue after {elapsed:.0f}s")
            return True
        return False

    async def clear_completed(self, older_than_hours: int = 24) -> int:
        """Delete completed/failed/cancelled jobs older than N hours."""
        cutoff = (datetime.now() - timedelta(hours=older_than_hours)).isoformat()
        terminal = [JobStatus.COMPLETED.value, JobStatus.FAILED.value, JobStatus.CANCELLED.value]
        placeholders = ",".join("?" * len(terminal))
        cursor = await self._db.execute(
            f"DELETE FROM jobs WHERE status IN ({placeholders}) AND completed_at IS NOT NULL AND completed_at < ?",
            terminal + [cutoff],
        )
        await self._db.commit()
        return cursor.rowcount

    async def get_stats(self) -> dict[str, Any]:
        """Get job statistics."""
        stats = {"total": 0, "by_status": {}, "by_generator": {}}

        async with self._db.execute("SELECT COUNT(*) FROM jobs") as cur:
            stats["total"] = (await cur.fetchone())[0]

        async with self._db.execute(
            "SELECT status, COUNT(*) FROM jobs GROUP BY status"
        ) as cur:
            async for row in cur:
                stats["by_status"][row[0]] = row[1]

        async with self._db.execute(
            "SELECT generator, COUNT(*) FROM jobs GROUP BY generator"
        ) as cur:
            async for row in cur:
                stats["by_generator"][row[0]] = row[1]

        return stats

    async def compact_jobs(self, max_age_days: int = 365) -> int:
        """Delete jobs older than max_age_days. Returns count deleted."""
        cutoff = (datetime.now() - timedelta(days=max_age_days)).isoformat()
        cursor = await self._db.execute(
            "DELETE FROM jobs WHERE created_at < ?", (cutoff,)
        )
        await self._db.commit()
        return cursor.rowcount

    # ═══════════════════════════════════════════════════════════════════════
    # PROMPT OPERATIONS
    # ═══════════════════════════════════════════════════════════════════════

    async def get_or_create_prompt(self, text: str) -> str:
        """Insert or increment use_count for a prompt. Returns prompt hash."""
        h = hash_prompt(text)
        now = datetime.now().isoformat()
        await self._db.execute(
            """INSERT INTO prompts (hash, text, use_count, first_used_at, updated_at)
            VALUES (?, ?, 1, ?, ?)
            ON CONFLICT(hash) DO UPDATE SET use_count = use_count + 1, updated_at = ?""",
            (h, text, now, now, now),
        )
        await self._db.commit()
        return h

    async def search_prompts(self, query: str, limit: int = 20) -> list[dict]:
        """Full-text search on prompts via FTS5."""
        async with self._db.execute(
            """SELECT p.hash, p.text, p.use_count, p.rating, p.first_used_at
            FROM prompts_fts f
            JOIN prompts p ON p.rowid = f.rowid
            WHERE prompts_fts MATCH ?
            ORDER BY rank
            LIMIT ?""",
            (query, limit),
        ) as cursor:
            rows = await cursor.fetchall()
            return [
                {
                    "hash": r[0],
                    "text": r[1],
                    "use_count": r[2],
                    "rating": r[3],
                    "first_used_at": r[4],
                }
                for r in rows
            ]

    # ═══════════════════════════════════════════════════════════════════════
    # IMAGE OPERATIONS
    # ═══════════════════════════════════════════════════════════════════════

    async def upsert_image(self, image_data: dict) -> None:
        """Insert or update a single image record."""
        await self._db.execute(
            """INSERT OR REPLACE INTO images (
                path, filename, job_id, prompt_hash,
                model, seed, width, height, created_at,
                prompt_text, prompt_preview, job_type, generator,
                strength, guidance_scale, direction, extend_pixels,
                original_image, enhancement_stage, enhancement_level,
                refinement_strength, external_job_id, remote_job_id, local_job_id
            ) VALUES (
                ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?
            )""",
            (
                image_data["path"],
                image_data.get("filename", ""),
                image_data.get("job_id"),
                image_data.get("prompt_hash"),
                image_data.get("model"),
                image_data.get("seed"),
                image_data.get("width"),
                image_data.get("height"),
                image_data.get("created_at", datetime.now().isoformat()),
                image_data.get("prompt_text"),
                image_data.get("prompt_preview"),
                image_data.get("job_type"),
                image_data.get("generator"),
                image_data.get("strength"),
                image_data.get("guidance_scale"),
                image_data.get("direction"),
                image_data.get("extend_pixels"),
                image_data.get("original_image"),
                image_data.get("enhancement_stage"),
                image_data.get("enhancement_level"),
                image_data.get("refinement_strength"),
                image_data.get("external_job_id"),
                image_data.get("remote_job_id"),
                image_data.get("local_job_id"),
            ),
        )
        await self._db.commit()

    async def upsert_images_for_job(self, job: Job) -> int:
        """Index all images for a completed job. Returns count of images indexed."""
        if not job.result_paths:
            return 0

        prompt_hash = None
        prompt_text = job.enhanced_prompt or job.original_prompt
        if prompt_text:
            prompt_hash = await self.get_or_create_prompt(prompt_text)

        count = 0
        for path in job.result_paths:
            filename = Path(path).name if path else ""

            # Try to parse width/height from the image's txt sidecar or job
            w = job.width
            h = job.height
            seed_str = str(job.seed) if job.seed is not None else None

            # Try to read metadata from txt sidecar
            txt_path = self._resolve_image_path(path)
            if txt_path:
                sidecar = txt_path.with_suffix(".txt")
                if sidecar.exists():
                    try:
                        content = sidecar.read_text()
                        for line in content.split("\n"):
                            if line.startswith("Seed:"):
                                seed_str = line.split(":", 1)[1].strip()
                            elif line.startswith("Size:"):
                                size_str = line.split(":", 1)[1].strip()
                                if "x" in size_str:
                                    parts = size_str.split("x")
                                    w = int(parts[0])
                                    h = int(parts[1])
                    except Exception:
                        pass

            image_data = {
                "path": path,
                "filename": filename,
                "job_id": job.id,
                "prompt_hash": prompt_hash,
                "model": job.metadata.get("model"),
                "seed": seed_str,
                "width": w,
                "height": h,
                "created_at": (job.completed_at or job.created_at).isoformat(),
                "prompt_text": prompt_text,
                "prompt_preview": (prompt_text or "")[:200],
                "job_type": job.metadata.get("type"),
                "generator": job.generator.value,
                "strength": job.metadata.get("strength") or job.img2img_strength,
                "guidance_scale": job.metadata.get("guidance_scale"),
                "direction": job.metadata.get("direction"),
                "extend_pixels": job.metadata.get("extend_pixels"),
                "original_image": job.metadata.get("original_image"),
                "enhancement_stage": job.metadata.get("enhancement_stage"),
                "enhancement_level": job.metadata.get("enhancement_level"),
                "refinement_strength": job.metadata.get("refinement_strength"),
                "external_job_id": job.external_job_id,
                "remote_job_id": job.metadata.get("remote_job_id"),
                "local_job_id": job.id,
            }
            await self.upsert_image(image_data)
            count += 1

        return count

    def _resolve_image_path(self, web_path: str) -> Optional[Path]:
        """Convert a web path like /outputs/web_jobs/x/y.png to a filesystem Path."""
        if not web_path:
            return None
        # Try Docker path first
        fs_path = Path(web_path)
        if fs_path.exists():
            return fs_path
        # Try local dev path (running outside Docker). LOCAL_OUTPUT_DIR maps to /outputs.
        if web_path.startswith("/outputs"):
            base = Path(os.environ.get("LOCAL_OUTPUT_DIR", "./outputs")).expanduser()
            local_path = base / web_path[len("/outputs"):].lstrip("/")
            if local_path.exists():
                return local_path
        return None

    async def scan_new_images(self, max_age_hours: float = 24) -> int:
        """Scan web_jobs directories for images not yet in the database.

        Discovers images created by external tools (e.g. image machine) that
        bypass the normal /api/generate flow. Parses .txt sidecars for metadata.
        Only scans directories modified within max_age_hours to stay fast.
        Returns count of newly indexed images.
        """
        import time

        # Determine the web_jobs directory on disk
        web_jobs = Path("/outputs/web_jobs")
        if not web_jobs.exists():
            # Fallback for local development (running outside Docker)
            web_jobs = Path(os.environ.get("LOCAL_OUTPUT_DIR", "./outputs")).expanduser() / "web_jobs"
        if not web_jobs.exists():
            return 0

        # Get all known image paths from DB
        cursor = await self._db.execute("SELECT path FROM images")
        rows = await cursor.fetchall()
        known_paths = {row[0] for row in rows}

        cutoff = time.time() - (max_age_hours * 3600)
        count = 0
        for job_dir in web_jobs.iterdir():
            if not job_dir.is_dir():
                continue
            # Skip old directories for performance
            try:
                if job_dir.stat().st_mtime < cutoff:
                    continue
            except OSError:
                continue
            for png in sorted(job_dir.glob("*.png")):
                web_path = f"/outputs/web_jobs/{job_dir.name}/{png.name}"
                if web_path in known_paths:
                    continue

                # Parse metadata from .txt sidecar
                sidecar = png.with_suffix(".txt")
                model = None
                seed = None
                w, h = None, None
                prompt_text = None
                created_at = None
                job_type = "txt2img"

                if sidecar.exists():
                    try:
                        content = sidecar.read_text()
                        in_prompt = False
                        prompt_lines = []
                        for line in content.split("\n"):
                            if in_prompt:
                                prompt_lines.append(line)
                            elif line.startswith("Model:"):
                                model = line.split(":", 1)[1].strip()
                            elif line.startswith("Seed:"):
                                seed = line.split(":", 1)[1].strip()
                            elif line.startswith("Size:"):
                                size_str = line.split(":", 1)[1].strip()
                                if "x" in size_str:
                                    parts = size_str.split("x")
                                    w, h = int(parts[0]), int(parts[1])
                            elif line.startswith("Generated:"):
                                created_at = line.split(":", 1)[1].strip()
                            elif line.startswith("Job ID:"):
                                pass  # already have dir name
                            elif line.startswith("**") and "Prompt" in line:
                                in_prompt = True
                            elif line.startswith("Steps:") or line.startswith("Generation Time:"):
                                pass
                        if prompt_lines:
                            prompt_text = "\n".join(prompt_lines).strip()
                    except Exception as e:
                        logger.warning(f"Failed to parse sidecar {sidecar}: {e}")

                if not created_at:
                    # Fall back to file mtime
                    from datetime import timezone
                    mtime = png.stat().st_mtime
                    created_at = datetime.fromtimestamp(mtime).isoformat()

                prompt_hash = None
                if prompt_text:
                    prompt_hash = await self.get_or_create_prompt(prompt_text)

                image_data = {
                    "path": web_path,
                    "filename": png.name,
                    "job_id": None,
                    "prompt_hash": prompt_hash,
                    "model": model,
                    "seed": seed,
                    "width": w,
                    "height": h,
                    "created_at": created_at,
                    "prompt_text": prompt_text,
                    "prompt_preview": (prompt_text or "")[:200],
                    "job_type": job_type,
                    "generator": None,
                    "strength": None,
                    "guidance_scale": None,
                    "direction": None,
                    "extend_pixels": None,
                    "original_image": None,
                    "enhancement_stage": None,
                    "enhancement_level": None,
                    "refinement_strength": None,
                    "external_job_id": job_dir.name,
                    "remote_job_id": None,
                    "local_job_id": None,
                }
                await self.upsert_image(image_data)
                count += 1
                logger.info(f"Indexed external image: {web_path}")

        # --- Create jobs for orphaned external images ---
        jobs_created = await self._create_jobs_for_orphaned_images()
        if jobs_created:
            logger.info(f"Created {jobs_created} jobs from external images")

        return count

    async def _create_jobs_for_orphaned_images(self) -> int:
        """Create job records for external images that have no matching job.

        Groups images by external_job_id, builds a job from image metadata,
        and links images back to the new job ID.
        """
        # Find external_job_ids that have images but no corresponding job
        cursor = await self._db.execute("""
            SELECT DISTINCT i.external_job_id
            FROM images i
            WHERE i.external_job_id IS NOT NULL
              AND i.job_id IS NULL
              AND NOT EXISTS (
                  SELECT 1 FROM jobs j
                  WHERE j.external_job_id = i.external_job_id
              )
        """)
        orphan_ids = [row[0] for row in await cursor.fetchall()]
        if not orphan_ids:
            return 0

        created = 0
        for ext_id in orphan_ids:
            cursor = await self._db.execute(
                """SELECT path, prompt_text, prompt_hash, model, seed,
                          width, height, created_at, job_type
                   FROM images WHERE external_job_id = ?
                   ORDER BY created_at ASC""",
                (ext_id,),
            )
            rows = await cursor.fetchall()
            if not rows:
                continue

            # Use first image for job metadata
            first = rows[0]
            prompt = first[1] or ""
            prompt_hash = first[2]
            model = first[3]
            seed = first[4]
            w = first[5] or 1024
            h = first[6] or 1024
            created_at = first[7] or datetime.now().isoformat()
            job_type = first[8] or "txt2img"

            job_id = f"job_{ext_id}"
            result_paths = json.dumps([r[0] for r in rows])

            await self._db.execute(
                """INSERT OR IGNORE INTO jobs (
                    id, original_prompt, enhanced_prompt, status, generator,
                    width, height, seed, num_outputs, aspect_ratio,
                    enhance_enabled, enhance_provider, progress,
                    result_paths, error, created_at, updated_at, completed_at,
                    external_job_id, batch_id, source_image_path, img2img_strength,
                    model, job_type, steps, guidance_scale, negative_prompt,
                    direction, extend_pixels, remote_device_id, metadata_json
                ) VALUES (
                    ?, ?, NULL, 'completed', 'local',
                    ?, ?, ?, ?, NULL,
                    0, NULL, 100.0,
                    ?, NULL, ?, ?, ?,
                    ?, NULL, NULL, NULL,
                    ?, ?, NULL, NULL, NULL,
                    NULL, NULL, NULL, '{}'
                )""",
                (
                    job_id, prompt,
                    w, h, seed, len(rows),
                    result_paths, created_at, created_at, created_at,
                    ext_id,
                    model, job_type,
                ),
            )

            # Link images to the new job
            await self._db.execute(
                "UPDATE images SET job_id = ? WHERE external_job_id = ? AND job_id IS NULL",
                (job_id, ext_id),
            )
            created += 1

        if created:
            await self._db.commit()
        return created

    async def gallery_query(
        self,
        model: Optional[str] = None,
        size_filter: Optional[str] = None,
        sort: str = "newest",
        limit: int = 24,
        offset: int = 0,
    ) -> tuple[list[dict], int, list[str]]:
        """
        Query gallery images with filtering, sorting, and pagination.

        Returns: (images, total_count, available_models)
        """
        conditions = []
        params = []

        if model and model != "all":
            conditions.append("i.model = ?")
            params.append(model)

        if size_filter and size_filter != "all":
            if size_filter == "square":
                conditions.append(
                    "CAST(i.width AS REAL) / NULLIF(i.height, 0) BETWEEN 0.9 AND 1.1"
                )
            elif size_filter == "landscape":
                conditions.append(
                    "CAST(i.width AS REAL) / NULLIF(i.height, 0) > 1.1 AND "
                    "CAST(i.width AS REAL) / NULLIF(i.height, 0) <= 2.0"
                )
            elif size_filter == "portrait":
                conditions.append(
                    "CAST(i.width AS REAL) / NULLIF(i.height, 0) < 0.9 AND "
                    "CAST(i.width AS REAL) / NULLIF(i.height, 0) >= 0.5"
                )
            elif size_filter == "ultrawide":
                conditions.append(
                    "(CAST(i.width AS REAL) / NULLIF(i.height, 0) > 2.0 OR "
                    "CAST(i.width AS REAL) / NULLIF(i.height, 0) < 0.5)"
                )

        where = "WHERE " + " AND ".join(conditions) if conditions else ""

        # Order clause
        order_map = {
            "newest": "i.created_at DESC",
            "oldest": "i.created_at ASC",
            "best_images": "COALESCE(r.image_rating, 0) DESC, i.created_at DESC",
            "best_prompts": "COALESCE(p.rating, 0) DESC, i.created_at DESC",
            "favorites": "COALESCE(r.favorite, 0) DESC, i.created_at DESC",
            "retry": "COALESCE(r.retry, 0) DESC, i.created_at DESC",
        }
        order = order_map.get(sort, "i.created_at DESC")

        # Get total count
        count_sql = f"""
            SELECT COUNT(*) FROM images i
            LEFT JOIN image_ratings r ON r.image_path = i.path
            LEFT JOIN prompts p ON p.hash = i.prompt_hash
            {where}
        """
        async with self._db.execute(count_sql, params) as cur:
            total = (await cur.fetchone())[0]

        # Get images with ratings joined
        data_sql = f"""
            SELECT
                i.*,
                r.image_rating, r.favorite, r.retry, r.tags AS rating_tags,
                p.rating AS prompt_rating
            FROM images i
            LEFT JOIN image_ratings r ON r.image_path = i.path
            LEFT JOIN prompts p ON p.hash = i.prompt_hash
            {where}
            ORDER BY {order}
            LIMIT ? OFFSET ?
        """
        data_params = params + [limit, offset]

        async with self._db.execute(data_sql, data_params) as cur:
            rows = await cur.fetchall()

        images = []
        for row in rows:
            size = ""
            if row["width"] and row["height"]:
                size = f"{row['width']}x{row['height']}"

            tags = []
            if row["rating_tags"]:
                try:
                    tags = json.loads(row["rating_tags"])
                except (json.JSONDecodeError, TypeError):
                    pass

            images.append({
                "path": row["path"],
                "filename": row["filename"],
                "job_id": row["external_job_id"] or row["job_id"],
                "local_job_id": row["local_job_id"],
                "external_job_id": row["external_job_id"],
                "remote_job_id": row["remote_job_id"],
                "generator": row["generator"],
                "created": datetime.fromisoformat(row["created_at"]) if row["created_at"] else datetime.now(),
                "prompt": row["prompt_text"] or "",
                "prompt_preview": row["prompt_preview"] or "",
                "prompt_hash": row["prompt_hash"],
                "seed": row["seed"],
                "size": size,
                "model": row["model"],
                "type": row["job_type"],
                "strength": row["strength"],
                "guidance_scale": row["guidance_scale"],
                "direction": row["direction"],
                "extend_pixels": row["extend_pixels"],
                "original_image": row["original_image"],
                "enhancement_stage": row["enhancement_stage"],
                "enhancement_level": row["enhancement_level"],
                "refinement_strength": row["refinement_strength"],
                "image_rating": row["image_rating"],
                "prompt_rating": row["prompt_rating"],
                "favorite": bool(row["favorite"]) if row["favorite"] else False,
                "retry": bool(row["retry"]) if row["retry"] else False,
                "rating_tags": tags,
            })

        # Get available models
        async with self._db.execute(
            "SELECT DISTINCT model FROM images WHERE model IS NOT NULL ORDER BY model"
        ) as cur:
            models = [r[0] for r in await cur.fetchall()]

        return images, total, models

    async def delete_image(self, path: str) -> bool:
        """Delete an image and its ratings."""
        await self._db.execute("DELETE FROM image_ratings WHERE image_path = ?", (path,))
        await self._db.execute("DELETE FROM image_tags WHERE image_path = ?", (path,))
        cursor = await self._db.execute("DELETE FROM images WHERE path = ?", (path,))
        await self._db.commit()
        return cursor.rowcount > 0

    # ═══════════════════════════════════════════════════════════════════════
    # RATING OPERATIONS
    # ═══════════════════════════════════════════════════════════════════════

    async def get_image_rating(self, image_path: str) -> dict[str, Any]:
        """Get rating metadata for an image."""
        async with self._db.execute(
            "SELECT * FROM image_ratings WHERE image_path = ?", (image_path,)
        ) as cursor:
            row = await cursor.fetchone()
            if row is None:
                return {}
            tags = []
            if row["tags"]:
                try:
                    tags = json.loads(row["tags"])
                except (json.JSONDecodeError, TypeError):
                    pass
            return {
                "image_rating": row["image_rating"],
                "favorite": bool(row["favorite"]),
                "retry": bool(row["retry"]),
                "tags": tags,
                "notes": row["notes"],
                "updated_at": row["updated_at"],
            }

    async def set_image_rating(
        self,
        image_path: str,
        image_rating: Optional[int] = None,
        favorite: Optional[bool] = None,
        retry: Optional[bool] = None,
        tags: Optional[list[str]] = None,
        notes: Optional[str] = None,
    ) -> dict[str, Any]:
        """Set or update image rating. Returns the updated entry."""
        existing = await self.get_image_rating(image_path)
        now = datetime.now().isoformat()

        final_rating = image_rating if image_rating is not None else existing.get("image_rating")
        final_favorite = favorite if favorite is not None else existing.get("favorite", False)
        final_retry = retry if retry is not None else existing.get("retry", False)
        final_tags = json.dumps(tags) if tags is not None else json.dumps(existing.get("tags", []))
        final_notes = notes if notes is not None else existing.get("notes")

        await self._db.execute(
            """INSERT OR REPLACE INTO image_ratings
            (image_path, image_rating, favorite, retry, tags, notes, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (image_path, final_rating, int(final_favorite), int(final_retry),
             final_tags, final_notes, now),
        )
        await self._db.commit()
        return await self.get_image_rating(image_path)

    async def get_prompt_rating(self, prompt_hash: str) -> dict[str, Any]:
        """Get rating for a prompt."""
        async with self._db.execute(
            "SELECT rating, text, updated_at FROM prompts WHERE hash = ?", (prompt_hash,)
        ) as cursor:
            row = await cursor.fetchone()
            if row is None:
                return {}
            return {
                "prompt_rating": row["rating"],
                "prompt": row["text"],
                "updated_at": row["updated_at"],
            }

    async def set_prompt_rating(
        self,
        prompt_hash: str,
        prompt_rating: Optional[int] = None,
        tags: Optional[list[str]] = None,
        notes: Optional[str] = None,
        prompt_text: Optional[str] = None,
    ) -> dict[str, Any]:
        """Set or update prompt rating."""
        now = datetime.now().isoformat()

        if prompt_text:
            # Ensure prompt exists
            await self._db.execute(
                """INSERT INTO prompts (hash, text, use_count, first_used_at, updated_at)
                VALUES (?, ?, 0, ?, ?)
                ON CONFLICT(hash) DO NOTHING""",
                (prompt_hash, prompt_text, now, now),
            )

        if prompt_rating is not None:
            await self._db.execute(
                "UPDATE prompts SET rating = ?, updated_at = ? WHERE hash = ?",
                (prompt_rating, now, prompt_hash),
            )

        await self._db.commit()
        return await self.get_prompt_rating(prompt_hash)

    # ═══════════════════════════════════════════════════════════════════════
    # STATISTICS
    # ═══════════════════════════════════════════════════════════════════════

    async def get_generation_stats(self) -> dict[str, Any]:
        """Get comprehensive generation statistics."""
        stats = {}

        # Total images
        async with self._db.execute("SELECT COUNT(*) FROM images") as cur:
            stats["total_images"] = (await cur.fetchone())[0]

        # Total jobs
        async with self._db.execute("SELECT COUNT(*) FROM jobs") as cur:
            stats["total_jobs"] = (await cur.fetchone())[0]

        # Images per model
        async with self._db.execute(
            "SELECT model, COUNT(*) as cnt FROM images WHERE model IS NOT NULL GROUP BY model ORDER BY cnt DESC"
        ) as cur:
            stats["images_per_model"] = {r[0]: r[1] for r in await cur.fetchall()}

        # Rating distribution
        async with self._db.execute(
            "SELECT image_rating, COUNT(*) FROM image_ratings WHERE image_rating IS NOT NULL GROUP BY image_rating ORDER BY image_rating"
        ) as cur:
            stats["rating_distribution"] = {r[0]: r[1] for r in await cur.fetchall()}

        # Favorites count
        async with self._db.execute(
            "SELECT COUNT(*) FROM image_ratings WHERE favorite = 1"
        ) as cur:
            stats["favorites_count"] = (await cur.fetchone())[0]

        # Images per day (last 30 days)
        async with self._db.execute(
            """SELECT DATE(created_at) as day, COUNT(*) as cnt
            FROM images
            WHERE created_at >= DATE('now', '-30 days')
            GROUP BY day ORDER BY day"""
        ) as cur:
            stats["images_per_day"] = {r[0]: r[1] for r in await cur.fetchall()}

        # Unique prompts
        async with self._db.execute("SELECT COUNT(*) FROM prompts") as cur:
            stats["unique_prompts"] = (await cur.fetchone())[0]

        # Top prompts by use count
        async with self._db.execute(
            "SELECT text, use_count, rating FROM prompts ORDER BY use_count DESC LIMIT 10"
        ) as cur:
            stats["top_prompts"] = [
                {"text": r[0][:200], "use_count": r[1], "rating": r[2]}
                for r in await cur.fetchall()
            ]

        return stats

    # ═══════════════════════════════════════════════════════════════════════
    # BULK IMPORT (used by migration)
    # ═══════════════════════════════════════════════════════════════════════

    async def bulk_insert_job(self, job: Job) -> None:
        """Insert a job without commit (caller must commit)."""
        promoted, remaining = self._promote_metadata(job.metadata)
        await self._db.execute(
            """INSERT OR REPLACE INTO jobs (
                id, original_prompt, enhanced_prompt, status, generator,
                width, height, seed, num_outputs, aspect_ratio,
                enhance_enabled, enhance_provider, progress,
                result_paths, error, created_at, updated_at, completed_at,
                external_job_id, batch_id, source_image_path, img2img_strength,
                model, job_type, steps, guidance_scale, negative_prompt,
                direction, extend_pixels, remote_device_id, metadata_json
            ) VALUES (
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?
            )""",
            (
                job.id, job.original_prompt, job.enhanced_prompt,
                job.status.value, job.generator.value,
                job.width, job.height, job.seed, job.num_outputs, job.aspect_ratio,
                int(job.enhance_enabled), job.enhance_provider, job.progress,
                json.dumps(job.result_paths), job.error,
                job.created_at.isoformat(), job.updated_at.isoformat(),
                job.completed_at.isoformat() if job.completed_at else None,
                job.external_job_id, job.batch_id, job.source_image_path, job.img2img_strength,
                promoted.get("model"), promoted.get("type"), promoted.get("steps"),
                promoted.get("guidance_scale"), promoted.get("negative_prompt"),
                promoted.get("direction"), promoted.get("extend_pixels"),
                promoted.get("remote_device_id"), json.dumps(remaining),
            ),
        )

    async def bulk_insert_image(self, image_data: dict) -> None:
        """Insert an image without commit (caller must commit)."""
        await self._db.execute(
            """INSERT OR REPLACE INTO images (
                path, filename, job_id, prompt_hash,
                model, seed, width, height, created_at,
                prompt_text, prompt_preview, job_type, generator,
                strength, guidance_scale, direction, extend_pixels,
                original_image, enhancement_stage, enhancement_level,
                refinement_strength, external_job_id, remote_job_id, local_job_id
            ) VALUES (
                ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?
            )""",
            (
                image_data["path"],
                image_data.get("filename", ""),
                image_data.get("job_id"),
                image_data.get("prompt_hash"),
                image_data.get("model"),
                image_data.get("seed"),
                image_data.get("width"),
                image_data.get("height"),
                image_data.get("created_at", datetime.now().isoformat()),
                image_data.get("prompt_text"),
                image_data.get("prompt_preview"),
                image_data.get("job_type"),
                image_data.get("generator"),
                image_data.get("strength"),
                image_data.get("guidance_scale"),
                image_data.get("direction"),
                image_data.get("extend_pixels"),
                image_data.get("original_image"),
                image_data.get("enhancement_stage"),
                image_data.get("enhancement_level"),
                image_data.get("refinement_strength"),
                image_data.get("external_job_id"),
                image_data.get("remote_job_id"),
                image_data.get("local_job_id"),
            ),
        )

    async def bulk_insert_prompt(self, hash: str, text: str, use_count: int = 1, rating: Optional[int] = None) -> None:
        """Insert a prompt without commit (caller must commit)."""
        now = datetime.now().isoformat()
        await self._db.execute(
            """INSERT OR REPLACE INTO prompts (hash, text, use_count, rating, first_used_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)""",
            (hash, text, use_count, rating, now, now),
        )

    async def bulk_insert_image_rating(self, image_path: str, rating_data: dict) -> None:
        """Insert an image rating without commit (caller must commit)."""
        now = datetime.now().isoformat()
        tags = json.dumps(rating_data.get("tags", []))
        await self._db.execute(
            """INSERT OR REPLACE INTO image_ratings
            (image_path, image_rating, favorite, retry, tags, notes, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                image_path,
                rating_data.get("image_rating"),
                int(rating_data.get("favorite", False)),
                int(rating_data.get("retry", False)),
                tags,
                rating_data.get("notes"),
                rating_data.get("updated_at", now),
            ),
        )

    async def commit(self) -> None:
        """Explicit commit for bulk operations."""
        await self._db.commit()


# ═══════════════════════════════════════════════════════════════════════════
# Singleton
# ═══════════════════════════════════════════════════════════════════════════

_database: Optional[DatabaseService] = None


async def get_database() -> DatabaseService:
    """Get or create the singleton DatabaseService instance."""
    global _database
    if _database is None:
        _database = DatabaseService()
        await _database.initialize()
    return _database
