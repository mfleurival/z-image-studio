"""
Generation Tasks Service

Consolidated generation execution logic with generic polling.
Extracts the duplicated polling and task execution patterns from api.py
into reusable functions.
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Callable

from .job_manager import JobStatus
from .local_generator import get_local_generator

logger = logging.getLogger(__name__)

# Get singleton instances
local_generator = get_local_generator()


# ─────────────────────────────────────────────────────────────────────────────
# Local Generation Queue
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class GenerationTask:
    """A generation job queued for sequential processing on the local engine."""
    job_id: str
    task_fn: Callable
    kwargs: dict[str, Any] = field(default_factory=dict)


_local_queue: asyncio.Queue | None = None


def get_local_generation_queue() -> asyncio.Queue:
    """Get (lazily create) the queue for local generation tasks."""
    global _local_queue
    if _local_queue is None:
        _local_queue = asyncio.Queue()
    return _local_queue


async def _get_db():
    from .database import get_database
    return await get_database()


async def _is_job_cancelled(job_id: str) -> bool:
    """Check if a job has been cancelled by the user."""
    db = await _get_db()
    job = await db.get_job(job_id)
    return job is not None and job.status == JobStatus.CANCELLED


async def poll_for_completion(
    job_id: str,
    external_job_id: str,
    generator,
    max_wait: int = 1800,
    poll_interval: int = 3,
    job_type: str = "generation"
) -> bool:
    """
    Generic polling loop for job completion.

    Polls the generator for job status until completion, failure, or timeout.
    Handles cancellation checking during polling.

    Args:
        job_id: Local job ID
        external_job_id: External job ID from the generator
        generator: Generator service with check_status and cancel_job methods
        max_wait: Maximum wait time in seconds (default 30 minutes)
        poll_interval: Seconds between polls
        job_type: Type of job for logging purposes

    Returns:
        True if job completed successfully, False otherwise
    """
    db = await _get_db()
    elapsed = 0

    while elapsed < max_wait:
        await asyncio.sleep(poll_interval)
        elapsed += poll_interval

        # Check if job was cancelled by user
        if await _is_job_cancelled(job_id):
            logger.info(f"{job_type} job {job_id} was cancelled during polling, stopping")
            try:
                await generator.cancel_job(external_job_id)
            except Exception as e:
                logger.warning(f"Failed to cancel external {job_type} job {external_job_id}: {e}")
            return False

        try:
            status = await generator.check_status(external_job_id)
            logger.debug(f"{job_type} job {job_id} status: {status.get('status')}")

            if status.get("status") == "completed":
                # Don't overwrite cancelled status with completed
                if await _is_job_cancelled(job_id):
                    logger.info(f"{job_type} job {job_id} completed externally but was already cancelled")
                    return False

                result_paths = status.get("result_paths", [])
                await db.update_job(
                    job_id,
                    status=JobStatus.COMPLETED,
                    result_paths=result_paths
                )

                # Index images for completed job
                job = await db.get_job(job_id)
                if job:
                    await db.upsert_images_for_job(job)

                return True

            elif status.get("status") in ("failed", "cancelled"):
                if not await _is_job_cancelled(job_id):
                    await db.update_job(
                        job_id,
                        status=JobStatus.FAILED,
                        error=status.get("error", "Unknown error")
                    )
                return False

            # Still processing or queued, continue polling

        except Exception as e:
            logger.warning(f"Status check failed for {job_type} job {job_id}: {e}")

    # Timeout
    if not await _is_job_cancelled(job_id):
        await db.update_job(
            job_id,
            status=JobStatus.FAILED,
            error=f"{job_type} timed out after {max_wait}s"
        )
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Text-to-Image Generation Tasks
# ─────────────────────────────────────────────────────────────────────────────

async def run_local_txt2img_task(
    job_id: str,
    prompt: str,
    width: int,
    height: int,
    seed: int | None,
    num_outputs: int,
    filename: str | None
):
    """Background task for local Z-Image Turbo text-to-image generation."""
    db = await _get_db()
    try:
        if await _is_job_cancelled(job_id):
            logger.info(f"Job {job_id} was cancelled before generation started")
            return

        await db.update_job(job_id, status=JobStatus.PROCESSING)

        if await _is_job_cancelled(job_id):
            logger.info(f"Job {job_id} was cancelled before submitting to generator")
            return

        # Submit to local generator
        external_job_id = await local_generator.generate(
            prompt=prompt,
            width=width,
            height=height,
            seed=seed,
            num_outputs=num_outputs
        )

        await db.update_job(job_id, external_job_id=external_job_id)
        logger.info(f"Job {job_id} submitted to local generator as {external_job_id}")

        # Poll for completion
        await poll_for_completion(
            job_id=job_id,
            external_job_id=external_job_id,
            generator=local_generator,
            max_wait=1800,
            poll_interval=3,
            job_type="txt2img"
        )

    except Exception as e:
        logger.exception(f"Local txt2img generation failed for job {job_id}")
        if not await _is_job_cancelled(job_id):
            await db.update_job(job_id, status=JobStatus.FAILED, error=str(e))


async def run_zimage_base_task(
    job_id: str,
    prompt: str,
    width: int,
    height: int,
    seed: int | None,
    num_outputs: int,
    filename: str | None,
    negative_prompt: str | None,
    steps: int,
    guidance_scale: float
):
    """Background task for Z-Image Base generation (supports CFG and negative prompts)."""
    db = await _get_db()
    try:
        if await _is_job_cancelled(job_id):
            logger.info(f"Z-Image Base job {job_id} was cancelled before generation started")
            return

        await db.update_job(job_id, status=JobStatus.PROCESSING)

        if await _is_job_cancelled(job_id):
            logger.info(f"Z-Image Base job {job_id} was cancelled before submitting to generator")
            return

        external_job_id = await local_generator.generate_zimage_base(
            prompt=prompt,
            width=width,
            height=height,
            seed=seed,
            num_outputs=num_outputs,
            negative_prompt=negative_prompt,
            steps=steps,
            guidance_scale=guidance_scale,
            filename=filename,
        )

        await db.update_job(job_id, external_job_id=external_job_id)
        logger.info(f"Z-Image Base job {job_id} submitted as {external_job_id}")

        # Poll for completion (longer timeout for Base model)
        await poll_for_completion(
            job_id=job_id,
            external_job_id=external_job_id,
            generator=local_generator,
            max_wait=3600,  # 60 minutes for Base model
            poll_interval=5,
            job_type="Z-Image Base"
        )

    except Exception as e:
        logger.exception(f"Z-Image Base generation failed for job {job_id}")
        if not await _is_job_cancelled(job_id):
            await db.update_job(job_id, status=JobStatus.FAILED, error=str(e))


# ─────────────────────────────────────────────────────────────────────────────
# Image-to-Image Generation Tasks
# ─────────────────────────────────────────────────────────────────────────────

async def run_local_img2img_task(
    job_id: str,
    prompt: str,
    image_data: bytes,
    width: int,
    height: int,
    seed: int | None,
    num_outputs: int,
    strength: float,
    guidance_scale: float | None,
    filename: str | None
):
    """Background task for local img2img generation."""
    db = await _get_db()
    try:
        if await _is_job_cancelled(job_id):
            logger.info(f"Img2img job {job_id} was cancelled before generation started")
            return

        await db.update_job(job_id, status=JobStatus.PROCESSING)

        if await _is_job_cancelled(job_id):
            logger.info(f"Img2img job {job_id} was cancelled before submitting to generator")
            return

        external_job_id = await local_generator.generate_img2img(
            prompt=prompt,
            image_data=image_data,
            width=width,
            height=height,
            seed=seed,
            num_outputs=num_outputs,
            strength=strength,
            guidance_scale=guidance_scale,
            filename=filename
        )

        await db.update_job(job_id, external_job_id=external_job_id)
        logger.info(f"Img2img job {job_id} submitted as {external_job_id}")

        await poll_for_completion(
            job_id=job_id,
            external_job_id=external_job_id,
            generator=local_generator,
            max_wait=1800,
            poll_interval=3,
            job_type="img2img"
        )

    except Exception as e:
        logger.exception(f"Img2img generation failed for job {job_id}")
        if not await _is_job_cancelled(job_id):
            await db.update_job(job_id, status=JobStatus.FAILED, error=str(e))


async def run_img2img_base_task(
    job_id: str,
    prompt: str,
    image_data: bytes,
    width: int,
    height: int,
    seed: int | None,
    num_outputs: int,
    strength: float,
    negative_prompt: str | None,
    steps: int,
    guidance_scale: float,
    filename: str | None
):
    """Background task for Z-Image Base img2img generation (supports CFG + negative prompts)."""
    db = await _get_db()
    try:
        if await _is_job_cancelled(job_id):
            logger.info(f"Z-Image Base img2img job {job_id} was cancelled before generation started")
            return

        await db.update_job(job_id, status=JobStatus.PROCESSING)

        if await _is_job_cancelled(job_id):
            logger.info(f"Z-Image Base img2img job {job_id} was cancelled before submitting to generator")
            return

        external_job_id = await local_generator.generate_img2img_base(
            prompt=prompt,
            image_data=image_data,
            width=width,
            height=height,
            seed=seed,
            num_outputs=num_outputs,
            strength=strength,
            negative_prompt=negative_prompt,
            steps=steps,
            guidance_scale=guidance_scale,
            filename=filename
        )

        await db.update_job(job_id, external_job_id=external_job_id)
        logger.info(f"Z-Image Base img2img job {job_id} submitted as {external_job_id}")

        await poll_for_completion(
            job_id=job_id,
            external_job_id=external_job_id,
            generator=local_generator,
            max_wait=1800,
            poll_interval=3,
            job_type="img2img-base"
        )

    except Exception as e:
        logger.exception(f"Z-Image Base img2img generation failed for job {job_id}")
        if not await _is_job_cancelled(job_id):
            await db.update_job(job_id, status=JobStatus.FAILED, error=str(e))
