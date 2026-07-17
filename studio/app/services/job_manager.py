"""
Job Manager Service

Job queue for tracking image generation requests with JSONL persistence.
Provides create, read, update, and list operations for jobs.
"""

import json
import uuid
import logging
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any
from dataclasses import dataclass, field
from threading import Lock

logger = logging.getLogger(__name__)

# Persistence configuration
JOBS_FILE = Path("/data/jobs.jsonl")
JOBS_FILE_LOCAL = Path(__file__).parent.parent.parent / "data" / "jobs.jsonl"


class JobStatus(str, Enum):
    """Status values for generation jobs."""
    PENDING = "pending"
    ENHANCING = "enhancing"      # Prompt being enhanced by LLM
    QUEUED = "queued"            # Waiting in generation queue
    PROCESSING = "processing"    # Currently generating
    AWAITING_CONFIRMATION = "awaiting_confirmation"  # Paused for user input (e.g., mask approval)
    COMPLETED = "completed"      # Successfully completed
    FAILED = "failed"            # Failed with error
    CANCELLED = "cancelled"      # Cancelled by user


class GeneratorType(str, Enum):
    """Type of generator being used."""
    LOCAL = "local"    # Local MPS service
    REMOTE = "remote"  # Remote M2 via Obsidian


@dataclass
class Job:
    """Represents an image generation job."""
    id: str
    original_prompt: str
    enhanced_prompt: str | None = None
    status: JobStatus = JobStatus.PENDING
    generator: GeneratorType = GeneratorType.LOCAL

    # Generation settings
    width: int = 1024
    height: int = 1024
    seed: int | None = None
    num_outputs: int = 1
    aspect_ratio: str | None = None

    # LLM enhancement settings
    enhance_enabled: bool = False
    enhance_provider: str | None = None

    # Progress tracking
    progress: float = 0.0

    # Results
    result_paths: list[str] = field(default_factory=list)
    error: str | None = None

    # Timestamps
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    completed_at: datetime | None = None

    # External job reference (for local/remote generator)
    external_job_id: str | None = None

    # Batch support for multi-size generation
    batch_id: str | None = None

    # Image-to-image settings
    source_image_path: str | None = None
    img2img_strength: float | None = None

    # Metadata for additional info
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert job to dictionary for JSON serialization."""
        return {
            "id": self.id,
            "original_prompt": self.original_prompt,
            "enhanced_prompt": self.enhanced_prompt,
            "status": self.status.value,
            "generator": self.generator.value,
            "width": self.width,
            "height": self.height,
            "seed": self.seed,
            "num_outputs": self.num_outputs,
            "aspect_ratio": self.aspect_ratio,
            "enhance_enabled": self.enhance_enabled,
            "enhance_provider": self.enhance_provider,
            "progress": self.progress,
            "result_paths": self.result_paths,
            "error": self.error,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "external_job_id": self.external_job_id,
            "batch_id": self.batch_id,
            "source_image_path": self.source_image_path,
            "img2img_strength": self.img2img_strength,
            "metadata": self.metadata
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Job":
        """Create job from dictionary."""
        # Parse enums
        status = JobStatus(data.get("status", "pending"))
        generator = GeneratorType(data.get("generator", "local"))

        # Parse timestamps
        created_at = data.get("created_at")
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        elif created_at is None:
            created_at = datetime.now()

        updated_at = data.get("updated_at")
        if isinstance(updated_at, str):
            updated_at = datetime.fromisoformat(updated_at)
        elif updated_at is None:
            updated_at = datetime.now()

        completed_at = data.get("completed_at")
        if isinstance(completed_at, str):
            completed_at = datetime.fromisoformat(completed_at)

        return cls(
            id=data["id"],
            original_prompt=data.get("original_prompt", ""),
            enhanced_prompt=data.get("enhanced_prompt"),
            status=status,
            generator=generator,
            width=data.get("width", 1024),
            height=data.get("height", 1024),
            seed=data.get("seed"),
            num_outputs=data.get("num_outputs", 1),
            aspect_ratio=data.get("aspect_ratio"),
            enhance_enabled=data.get("enhance_enabled", False),
            enhance_provider=data.get("enhance_provider"),
            progress=data.get("progress", 0.0),
            result_paths=data.get("result_paths", []),
            error=data.get("error"),
            created_at=created_at,
            updated_at=updated_at,
            completed_at=completed_at,
            external_job_id=data.get("external_job_id"),
            batch_id=data.get("batch_id"),
            source_image_path=data.get("source_image_path"),
            img2img_strength=data.get("img2img_strength"),
            metadata=data.get("metadata", {})
        )


@dataclass
class CreateJobRequest:
    """Request parameters for creating a new job."""
    prompt: str
    width: int = 1024
    height: int = 1024
    seed: int | None = None
    num_outputs: int = 1
    aspect_ratio: str | None = None
    generator: GeneratorType = GeneratorType.LOCAL
    enhance_enabled: bool = False
    enhance_provider: str | None = None
    batch_id: str | None = None
    source_image_path: str | None = None
    img2img_strength: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class JobManager:
    """
    Manages image generation jobs with JSONL file persistence.

    Thread-safe implementation using locks for concurrent access.
    Jobs are stored in a dictionary keyed by job ID and persisted to a JSONL file.
    """

    def __init__(self):
        """Initialize the job manager and load existing jobs from file."""
        self._jobs: dict[str, Job] = {}
        self._lock = Lock()
        self._jobs_file = self._get_jobs_file_path()
        self._load_jobs_from_file()
        self._mark_orphaned_jobs()

    def _mark_orphaned_jobs(self) -> None:
        """Mark jobs stuck in non-terminal states as failed after server restart."""
        cutoff = datetime.now() - timedelta(minutes=15)
        orphaned_count = 0

        active_statuses = {JobStatus.PENDING, JobStatus.PROCESSING, JobStatus.QUEUED, JobStatus.ENHANCING}

        with self._lock:
            for job in self._jobs.values():
                if job.status in active_statuses and job.created_at < cutoff:
                    job.status = JobStatus.FAILED
                    job.error = "Orphaned after server restart"
                    job.completed_at = datetime.now()
                    job.updated_at = datetime.now()
                    self._save_job_to_file(job)
                    orphaned_count += 1
                    logger.warning(f"Marked orphaned job {job.id} (was {job.status}) as FAILED")

        if orphaned_count:
            logger.info(f"Marked {orphaned_count} orphaned job(s) as failed")

    def is_job_stalled(self, job_id: str, queue_timeout_minutes: int = 30) -> bool:
        """Check if a job is stalled in queue and mark it failed if so."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False

            if job.status != JobStatus.QUEUED:
                return False

            elapsed = (datetime.now() - job.updated_at).total_seconds()
            if elapsed > queue_timeout_minutes * 60:
                job.status = JobStatus.FAILED
                job.error = f"Stuck in queue — timed out after {queue_timeout_minutes} minutes"
                job.completed_at = datetime.now()
                job.updated_at = datetime.now()
                self._save_job_to_file(job)
                logger.warning(f"Job {job.id} timed out in queue after {elapsed:.0f}s")
                return True

        return False

    def _get_jobs_file_path(self) -> Path:
        """Get the appropriate jobs file path (container or local)."""
        if JOBS_FILE.parent.exists():
            JOBS_FILE.parent.mkdir(parents=True, exist_ok=True)
            return JOBS_FILE
        JOBS_FILE_LOCAL.parent.mkdir(parents=True, exist_ok=True)
        return JOBS_FILE_LOCAL

    def _load_jobs_from_file(self) -> None:
        """Load jobs from JSONL file on startup."""
        if not self._jobs_file.exists():
            logger.info(f"No jobs file found at {self._jobs_file}, starting fresh")
            return

        try:
            loaded_count = 0
            jobs_by_id: dict[str, Job] = {}

            with open(self._jobs_file, 'r') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        job = Job.from_dict(data)
                        # Keep only the latest version of each job (dedup on load)
                        jobs_by_id[job.id] = job
                        loaded_count += 1
                    except (json.JSONDecodeError, KeyError) as e:
                        logger.warning(f"Failed to parse job on line {line_num}: {e}")
                        continue

            # Filter out jobs older than 365 days (1 year)
            cutoff = datetime.now() - timedelta(days=365)
            for job_id, job in jobs_by_id.items():
                if job.created_at >= cutoff:
                    self._jobs[job_id] = job

            logger.info(f"Loaded {len(self._jobs)} jobs from {self._jobs_file} ({loaded_count} total entries)")

            # Compact if we filtered out many old jobs
            if loaded_count > len(self._jobs) * 2:
                self.compact_jobs_file()

        except Exception as e:
            logger.error(f"Failed to load jobs from file: {e}")

    def _save_job_to_file(self, job: Job) -> None:
        """Append a job to the JSONL file."""
        try:
            with open(self._jobs_file, 'a') as f:
                f.write(json.dumps(job.to_dict()) + '\n')
        except Exception as e:
            logger.error(f"Failed to save job {job.id} to file: {e}")

    def compact_jobs_file(self) -> int:
        """
        Compact the jobs file by removing old jobs and deduplicating.

        Returns:
            Number of jobs remaining after compaction
        """
        with self._lock:
            try:
                # Get current jobs that should be kept (less than 365 days old)
                cutoff = datetime.now() - timedelta(days=365)
                jobs_to_keep = {
                    job_id: job for job_id, job in self._jobs.items()
                    if job.created_at >= cutoff
                }

                # Write to temp file, then rename
                temp_file = self._jobs_file.with_suffix('.jsonl.tmp')
                with open(temp_file, 'w') as f:
                    for job in jobs_to_keep.values():
                        f.write(json.dumps(job.to_dict()) + '\n')

                # Atomic rename
                temp_file.replace(self._jobs_file)

                logger.info(f"Compacted jobs file: {len(jobs_to_keep)} jobs remaining")
                return len(jobs_to_keep)

            except Exception as e:
                logger.error(f"Failed to compact jobs file: {e}")
                return len(self._jobs)

    def _generate_job_id(self) -> str:
        """Generate a unique job ID."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique = uuid.uuid4().hex[:8]
        return f"job_{timestamp}_{unique}"

    def create_job(self, request: CreateJobRequest | dict[str, Any]) -> Job:
        """
        Create a new job and add it to the store.

        Args:
            request: Job creation request (CreateJobRequest or dict)

        Returns:
            The created Job object
        """
        # Normalize request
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
                metadata=request.get("metadata", {})
            )

        job_id = self._generate_job_id()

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
            metadata=request.metadata
        )

        with self._lock:
            self._jobs[job_id] = job

        # Persist to file
        self._save_job_to_file(job)

        return job

    def get_job(self, job_id: str) -> Job | None:
        """
        Get a job by ID.

        Args:
            job_id: The job ID to retrieve

        Returns:
            The Job object or None if not found
        """
        with self._lock:
            return self._jobs.get(job_id)

    def _filter_jobs(
        self,
        status: JobStatus | None = None,
        generator: GeneratorType | None = None,
        job_type: str | None = None,
        search: str | None = None,
        model: str | None = None,
        size_filter: str | None = None,
        date_filter: str | None = None
    ) -> list[Job]:
        """
        Internal method to filter jobs by various criteria.

        Args:
            status: Filter by job status
            generator: Filter by generator type
            job_type: Filter by job type (txt2img, img2img, inpaint, outpaint)
            search: Search string to filter by prompt text (case-insensitive)
            model: Filter by model name
            size_filter: Filter by image size/aspect ratio ('square', 'landscape', 'portrait', 'ultrawide')
            date_filter: Filter by date range ('today', 'yesterday', 'last_7_days', 'last_30_days', 'this_month')

        Returns:
            List of filtered Job objects (unsorted)
        """
        with self._lock:
            jobs = list(self._jobs.values())

        # Apply filters
        if status is not None:
            jobs = [j for j in jobs if j.status == status]

        if generator is not None:
            jobs = [j for j in jobs if j.generator == generator]

        if job_type is not None:
            jobs = [j for j in jobs if j.metadata.get("type") == job_type]

        # Filter by model
        if model is not None:
            jobs = [j for j in jobs if j.metadata.get("model") == model]

        # Filter by image size/aspect ratio
        if size_filter is not None:
            def matches_size(job: Job) -> bool:
                if job.width == 0 or job.height == 0:
                    return False
                ratio = job.width / job.height
                if size_filter == "square":
                    return 0.9 <= ratio <= 1.1
                elif size_filter == "landscape":
                    return 1.1 < ratio <= 1.8
                elif size_filter == "portrait":
                    return 0.55 <= ratio < 0.9
                elif size_filter == "ultrawide":
                    return ratio > 1.8 or ratio < 0.55
                return True
            jobs = [j for j in jobs if matches_size(j)]

        # Filter by date range
        if date_filter is not None:
            now = datetime.now()
            today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

            if date_filter == "today":
                jobs = [j for j in jobs if j.created_at >= today_start]
            elif date_filter == "yesterday":
                yesterday_start = today_start - timedelta(days=1)
                jobs = [j for j in jobs if yesterday_start <= j.created_at < today_start]
            elif date_filter == "last_7_days":
                week_ago = today_start - timedelta(days=7)
                jobs = [j for j in jobs if j.created_at >= week_ago]
            elif date_filter == "last_30_days":
                month_ago = today_start - timedelta(days=30)
                jobs = [j for j in jobs if j.created_at >= month_ago]
            elif date_filter == "this_month":
                month_start = today_start.replace(day=1)
                jobs = [j for j in jobs if j.created_at >= month_start]

        # Apply search filter (case-insensitive search on original and enhanced prompts)
        if search:
            search_lower = search.lower()
            jobs = [
                j for j in jobs
                if (j.original_prompt and search_lower in j.original_prompt.lower())
                or (j.enhanced_prompt and search_lower in j.enhanced_prompt.lower())
            ]

        return jobs

    def list_jobs(
        self,
        status: JobStatus | None = None,
        generator: GeneratorType | None = None,
        limit: int | None = None,
        offset: int = 0,
        search: str | None = None,
        job_type: str | None = None,
        model: str | None = None,
        size_filter: str | None = None,
        date_filter: str | None = None
    ) -> list[Job]:
        """
        List jobs with optional filtering.

        Args:
            status: Filter by job status
            generator: Filter by generator type
            limit: Maximum number of jobs to return
            offset: Number of jobs to skip
            search: Search string to filter by prompt text (case-insensitive)
            job_type: Filter by job type (txt2img, img2img, inpaint, outpaint)
            model: Filter by model name
            size_filter: Filter by image size/aspect ratio
            date_filter: Filter by date range

        Returns:
            List of Job objects sorted by creation time (newest first)
        """
        jobs = self._filter_jobs(
            status=status,
            generator=generator,
            job_type=job_type,
            search=search,
            model=model,
            size_filter=size_filter,
            date_filter=date_filter
        )

        # Sort by creation time (newest first)
        jobs.sort(key=lambda j: j.created_at, reverse=True)

        # Apply pagination
        if offset:
            jobs = jobs[offset:]

        if limit:
            jobs = jobs[:limit]

        return jobs

    def count_jobs(
        self,
        status: JobStatus | None = None,
        generator: GeneratorType | None = None,
        job_type: str | None = None,
        search: str | None = None,
        model: str | None = None,
        size_filter: str | None = None,
        date_filter: str | None = None
    ) -> int:
        """
        Count jobs matching the given filters.

        Args:
            status: Filter by job status
            generator: Filter by generator type
            job_type: Filter by job type (txt2img, img2img, inpaint, outpaint)
            search: Search string to filter by prompt text (case-insensitive)
            model: Filter by model name
            size_filter: Filter by image size/aspect ratio
            date_filter: Filter by date range

        Returns:
            Total count of matching jobs
        """
        jobs = self._filter_jobs(
            status=status,
            generator=generator,
            job_type=job_type,
            search=search,
            model=model,
            size_filter=size_filter,
            date_filter=date_filter
        )
        return len(jobs)

    def get_unique_models(self) -> list[str]:
        """
        Get list of unique model names from all jobs.

        Returns:
            List of unique model names, sorted alphabetically
        """
        with self._lock:
            models = set()
            for job in self._jobs.values():
                model = job.metadata.get("model")
                if model:
                    models.add(model)
        return sorted(models)

    def list_jobs_by_batch(self, batch_id: str) -> list[Job]:
        """
        List all jobs belonging to a specific batch.

        Args:
            batch_id: The batch ID to filter by

        Returns:
            List of Job objects in the batch, sorted by creation time
        """
        with self._lock:
            jobs = [j for j in self._jobs.values() if j.batch_id == batch_id]

        jobs.sort(key=lambda j: j.created_at)
        return jobs

    def generate_batch_id(self) -> str:
        """Generate a unique batch ID for multi-size generation."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique = uuid.uuid4().hex[:6]
        return f"batch_{timestamp}_{unique}"

    def update_job(
        self,
        job_id: str,
        status: JobStatus | None = None,
        result_paths: list[str] | None = None,
        error: str | None = None,
        enhanced_prompt: str | None = None,
        progress: float | None = None,
        external_job_id: str | None = None,
        metadata: dict[str, Any] | None = None
    ) -> Job | None:
        """
        Update a job's status and/or results.

        Args:
            job_id: The job ID to update
            status: New status value
            result_paths: List of result image paths
            error: Error message (for failed jobs)
            enhanced_prompt: The LLM-enhanced prompt
            progress: Progress percentage (0-100)
            external_job_id: External generator's job ID
            metadata: Additional metadata to merge

        Returns:
            The updated Job or None if not found
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None

            # Update fields
            if status is not None:
                job.status = status

                # Set completed timestamp when job finishes
                if status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
                    job.completed_at = datetime.now()

            if result_paths is not None:
                job.result_paths = result_paths

            if error is not None:
                job.error = error

            if enhanced_prompt is not None:
                job.enhanced_prompt = enhanced_prompt

            if progress is not None:
                job.progress = progress

            if external_job_id is not None:
                job.external_job_id = external_job_id

            if metadata is not None:
                job.metadata.update(metadata)

            job.updated_at = datetime.now()

            # Persist update to file
            self._save_job_to_file(job)

            return job

    def delete_job(self, job_id: str) -> bool:
        """
        Delete a job from the store.

        Args:
            job_id: The job ID to delete

        Returns:
            True if the job was deleted, False if not found
        """
        with self._lock:
            if job_id in self._jobs:
                del self._jobs[job_id]
                return True
            return False

    def clear_completed(self, older_than_hours: int = 24) -> int:
        """
        Clear completed jobs older than specified hours.

        Args:
            older_than_hours: Delete jobs completed more than this many hours ago

        Returns:
            Number of jobs deleted
        """
        cutoff = datetime.now()
        deleted_count = 0

        with self._lock:
            to_delete = []
            for job_id, job in self._jobs.items():
                if job.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
                    if job.completed_at:
                        age_hours = (cutoff - job.completed_at).total_seconds() / 3600
                        if age_hours > older_than_hours:
                            to_delete.append(job_id)

            for job_id in to_delete:
                del self._jobs[job_id]
                deleted_count += 1

        return deleted_count

    def get_stats(self) -> dict[str, Any]:
        """
        Get statistics about the job queue.

        Returns:
            Dictionary with job counts by status
        """
        with self._lock:
            stats = {
                "total": len(self._jobs),
                "by_status": {},
                "by_generator": {}
            }

            for job in self._jobs.values():
                # Count by status
                status_key = job.status.value
                stats["by_status"][status_key] = stats["by_status"].get(status_key, 0) + 1

                # Count by generator
                gen_key = job.generator.value
                stats["by_generator"][gen_key] = stats["by_generator"].get(gen_key, 0) + 1

            return stats


# Module-level singleton
_manager: JobManager | None = None


def get_job_manager() -> JobManager:
    """Get or create the singleton JobManager instance."""
    global _manager
    if _manager is None:
        _manager = JobManager()
    return _manager
