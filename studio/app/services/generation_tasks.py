"""
Generation Tasks Service

Consolidated generation execution logic with generic polling.
Extracts the duplicated polling and task execution patterns from api.py
into reusable functions.
"""

import asyncio
import logging
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from .job_manager import JobStatus
from .local_generator import get_local_generator
from .runtime_settings import get_runtime_settings

if TYPE_CHECKING:
    import httpx

logger = logging.getLogger(__name__)

# Get singleton instances
local_generator = get_local_generator()

# The GenerationTask dataclass and the local/remote-HTTP generation queues live in
# device_distribution.py so a single shared queue backs both the worker and the
# dispatchers. Import from there rather than redefining.

# PNG magic bytes: 0x89 P N G
PNG_MAGIC = b'\x89PNG'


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


# ─────────────────────────────────────────────────────────────────────────────
# Remote HTTP Generation Tasks
# ─────────────────────────────────────────────────────────────────────────────

async def _poll_remote_job(
    client: "httpx.AsyncClient",
    base_url: str,
    remote_job_id: str,
    device_name: str,
    local_job_id: str,
    poll_interval: float = 1.0,
    max_wait: float = 600.0,
) -> bytes:
    """
    Poll a remote async job until completion, then download the image.

    Args:
        client: httpx async client
        base_url: remote server base URL
        remote_job_id: job ID on the remote server
        device_name: display name for logging
        local_job_id: local job ID for cancellation checks
        poll_interval: seconds between polls
        max_wait: maximum total wait time

    Returns:
        Raw PNG image bytes

    Raises:
        RuntimeError: if job fails, times out, or image can't be downloaded
    """
    db = await _get_db()
    elapsed = 0.0
    while elapsed < max_wait:
        if await _is_job_cancelled(local_job_id):
            # Try to cancel on the remote side too
            try:
                await client.delete(f"{base_url}/jobs/{remote_job_id}")
            except Exception:
                pass
            return b""

        try:
            status_resp = await client.get(f"{base_url}/jobs/{remote_job_id}")
            if status_resp.status_code != 200:
                raise RuntimeError(
                    f"Failed to poll job {remote_job_id} on {device_name}: "
                    f"HTTP {status_resp.status_code}"
                )

            status_data = status_resp.json()
            job_status = status_data.get("status", "unknown")

            if job_status == "completed":
                logger.info(f"Remote job {remote_job_id} completed on {device_name}, downloading image...")

                # Download the image
                image_resp = await client.get(f"{base_url}/jobs/{remote_job_id}/image")
                if image_resp.status_code != 200:
                    raise RuntimeError(
                        f"Failed to download image for job {remote_job_id} from {device_name}: "
                        f"HTTP {image_resp.status_code}"
                    )

                image_bytes = image_resp.content
                if len(image_bytes) < 100:
                    raise RuntimeError(
                        f"Downloaded image too small ({len(image_bytes)} bytes) — "
                        f"likely not a valid image"
                    )

                return image_bytes

            elif job_status == "failed":
                error_msg = status_data.get("error", "Unknown error")
                raise RuntimeError(
                    f"Remote job {remote_job_id} failed on {device_name}: {error_msg}"
                )

            else:
                # Still pending/processing - extract step-level progress
                step = status_data.get("step")
                total_steps = status_data.get("total_steps")
                step_progress = status_data.get("step_progress")
                remote_stage = status_data.get("stage", job_status)
                model_loaded = status_data.get("model_loaded", False)

                # Update local job metadata with step-level progress
                progress_metadata = {"remote_stage": remote_stage}
                if step is not None and total_steps is not None:
                    progress_metadata["remote_step"] = step
                    progress_metadata["remote_total_steps"] = total_steps
                    progress_metadata["remote_step_progress"] = step_progress
                if model_loaded:
                    progress_metadata["model_loaded"] = model_loaded

                await db.update_job(local_job_id, metadata=progress_metadata)

                logger.debug(
                    f"Remote job {remote_job_id} on {device_name}: {job_status} "
                    f"(stage={remote_stage}, step={step_progress or 'N/A'}, {elapsed:.0f}s elapsed)"
                )

        except RuntimeError:
            raise
        except Exception as e:
            if "ConnectError" in type(e).__name__:
                raise RuntimeError(f"Lost connection to {device_name} ({base_url}) while polling")
            if "TimeoutException" in type(e).__name__:
                logger.warning(f"Poll timeout for {remote_job_id} on {device_name}, retrying...")
            else:
                raise

        await asyncio.sleep(poll_interval)
        elapsed += poll_interval

    raise RuntimeError(
        f"Remote job {remote_job_id} on {device_name} did not complete within {max_wait:.0f}s"
    )


async def run_remote_http_task(
    job_id: str,
    device_id: str,
    prompt: str,
    width: int,
    height: int,
    seed: int | None,
    num_outputs: int,
    model: str,
    filename: str | None
):
    """
    Background task for HTTP API remote generation.

    Supports two remote API patterns:
      - Sync: POST /generate returns raw PNG bytes (Content-Type: image/png)
      - Async fallback: POST /generate returns JSON with job_id, then poll
        GET /jobs/{job_id} and download GET /jobs/{job_id}/image
    """
    import httpx

    db = await _get_db()

    try:
        if await _is_job_cancelled(job_id):
            logger.info(f"HTTP remote job {job_id} was cancelled before generation started")
            return

        # Get device configuration
        device = get_runtime_settings().get_device(device_id)
        if not device:
            raise ValueError(f"Device {device_id} not found in settings")

        hostname = device.get("hostname", "")
        port = device.get("port", 8056)
        base_url = f"http://{hostname}:{port}"
        device_name = device.get("name", device_id)

        await db.update_job(
            job_id,
            status=JobStatus.PROCESSING,
            metadata={"remote_stage": "connecting", "remote_progress": f"0/{num_outputs}"}
        )
        logger.info(f"Starting HTTP remote generation for job {job_id} on {device_name} ({base_url})")

        # Map model names for remote API
        if "base" in model.lower():
            remote_model = "zimage-base"
        else:
            remote_model = "zimage"

        # Align dimensions to multiples of 64 (required by remote generation servers)
        if width % 64 != 0 or height % 64 != 0:
            aligned_w = (width // 64) * 64 or 64
            aligned_h = (height // 64) * 64 or 64
            logger.info(f"Aligning dimensions from {width}x{height} to {aligned_w}x{aligned_h} (multiples of 64)")
            width = aligned_w
            height = aligned_h

        # Prepare output directory
        output_dir = Path("/outputs/web_jobs") / job_id
        output_dir.mkdir(parents=True, exist_ok=True)

        result_paths = []

        # Generate images (one at a time for HTTP API)
        for i in range(num_outputs):
            if await _is_job_cancelled(job_id):
                logger.info(f"HTTP remote job {job_id} was cancelled during generation")
                return

            # Build request payload
            payload = {
                "prompt": prompt,
                "model": remote_model,
            }

            if width and height:
                payload["width"] = width
                payload["height"] = height
            if seed is not None:
                payload["seed"] = seed + i  # Different seed per output

            try:
                # Update progress
                stage = "loading_model" if i == 0 else "generating"
                await db.update_job(
                    job_id,
                    metadata={"remote_stage": stage, "remote_progress": f"{i}/{num_outputs}"}
                )

                async_endpoint = f"{base_url}/generate/async"
                sync_endpoint = f"{base_url}/generate"

                logger.info(f"Sending request to {async_endpoint} for output {i+1}/{num_outputs}")
                async with httpx.AsyncClient(timeout=600.0) as client:
                    # Try async endpoint first for progress tracking
                    resp = await client.post(async_endpoint, json=payload)

                    if resp.status_code == 404:
                        # Async endpoint not available, fall back to sync
                        logger.info(f"Async endpoint not available, falling back to {sync_endpoint}")
                        resp = await client.post(sync_endpoint, json=payload)

                    if resp.status_code != 200:
                        error_text = resp.text[:500]
                        raise RuntimeError(f"Remote API error ({resp.status_code}): {error_text}")

                    # Detect response type: sync (raw PNG) vs async (JSON job_id)
                    content_type = resp.headers.get("content-type", "")
                    is_png = (
                        "image/png" in content_type
                        or resp.content[:4] == PNG_MAGIC
                    )

                    if is_png:
                        # Sync API — response is the image
                        image_bytes = resp.content
                        logger.info(f"Received sync PNG response ({len(image_bytes)} bytes) from {device_name}")
                    else:
                        # Async API — response is JSON with job_id
                        try:
                            resp_data = resp.json()
                        except Exception:
                            raise RuntimeError(
                                f"Remote API returned unexpected response "
                                f"(Content-Type: {content_type}, "
                                f"{len(resp.content)} bytes, "
                                f"first 100 chars: {resp.content[:100]})"
                            )

                        remote_job_id = resp_data.get("job_id")
                        if not remote_job_id:
                            raise RuntimeError(f"Remote async API returned no job_id: {resp_data}")

                        logger.info(f"Received async job_id {remote_job_id} from {device_name}, polling for completion...")

                        await db.update_job(
                            job_id,
                            external_job_id=remote_job_id,
                            metadata={"remote_stage": "inference", "remote_job_id": remote_job_id}
                        )

                        # Poll for completion
                        image_bytes = await _poll_remote_job(
                            client, base_url, remote_job_id, device_name, job_id
                        )

                    # Update progress: image received
                    await db.update_job(
                        job_id,
                        metadata={
                            "remote_stage": "generating",
                            "remote_progress": f"{i + 1}/{num_outputs}"
                        }
                    )

                    # Save the image
                    output_filename = filename or f"gen_{uuid.uuid4().hex[:8]}"
                    if num_outputs > 1:
                        output_filename = f"{output_filename}_{i+1}"
                    output_path = output_dir / f"{output_filename}.png"

                    output_path.write_bytes(image_bytes)
                    logger.info(f"Saved remote image to {output_path} ({len(image_bytes)} bytes)")

                    # Save metadata txt file
                    meta_path = output_path.with_suffix(".txt")
                    meta_content = f"Seed: {seed + i if seed else 'random'}\nSize: {width}x{height}\nModel: {model}\nType: txt2img\nDevice: {device_name}\n\n{prompt}"
                    meta_path.write_text(meta_content)

                    result_paths.append(f"/outputs/web_jobs/{job_id}/{output_path.name}")

            except Exception as e:
                if "ConnectError" in type(e).__name__:
                    raise RuntimeError(f"Cannot connect to {base_url}: {e}")
                if "TimeoutException" in type(e).__name__:
                    raise RuntimeError(f"Request to {base_url} timed out after 600s")
                raise

        # All outputs generated successfully
        if not await _is_job_cancelled(job_id):
            await db.update_job(
                job_id,
                status=JobStatus.COMPLETED,
                result_paths=result_paths,
                metadata={"remote_stage": "completed"}
            )
            # Index images
            job = await db.get_job(job_id)
            if job:
                await db.upsert_images_for_job(job)
            logger.info(f"HTTP remote job {job_id} completed with {len(result_paths)} images from {device_name}")

    except Exception as e:
        logger.exception(f"HTTP remote generation failed for job {job_id} on device {device_id}")
        if not await _is_job_cancelled(job_id):
            await db.update_job(job_id, status=JobStatus.FAILED, error=str(e))


async def run_remote_img2img_task(
    job_id: str,
    device_id: str,
    prompt: str,
    image_data: bytes,
    width: int,
    height: int,
    seed: int | None,
    num_outputs: int,
    strength: float,
    model: str,
    negative_prompt: str | None,
    steps: int,
    guidance_scale: float | None,
    filename: str | None,
):
    """
    Background task for remote img2img generation via HTTP.

    Routes to the correct endpoint based on model:
      - zimage-base -> /generate-img2img-base
      - default     -> /generate-img2img (Z-Image Turbo)
    Sends the source image as multipart form data and saves the returned PNG.
    """
    import time
    import base64
    import httpx

    db = await _get_db()

    try:
        if await _is_job_cancelled(job_id):
            logger.info(f"Remote img2img job {job_id} was cancelled before generation started")
            return

        device = get_runtime_settings().get_device(device_id)
        if not device:
            raise ValueError(f"Device {device_id} not found in settings")

        hostname = device.get("hostname", "")
        port = device.get("port", 8056)
        base_url = f"http://{hostname}:{port}"
        device_name = device.get("name", device_id)

        await db.update_job(
            job_id,
            status=JobStatus.PROCESSING,
            metadata={"remote_stage": "connecting", "remote_progress": f"0/{num_outputs}"},
        )
        logger.info(f"Starting remote img2img for job {job_id} on {device_name} ({base_url}), model={model}")

        # Select endpoint based on model
        if "base" in model.lower():
            endpoint = f"{base_url}/generate-img2img-base"
        else:
            endpoint = f"{base_url}/generate-img2img"

        # Align dimensions to multiples of 64
        if width % 64 != 0 or height % 64 != 0:
            aligned_w = (width // 64) * 64 or 64
            aligned_h = (height // 64) * 64 or 64
            logger.info(f"Aligning dimensions from {width}x{height} to {aligned_w}x{aligned_h}")
            width = aligned_w
            height = aligned_h

        output_dir = Path("/outputs/web_jobs") / job_id
        output_dir.mkdir(parents=True, exist_ok=True)

        result_paths = []

        for i in range(num_outputs):
            if await _is_job_cancelled(job_id):
                logger.info(f"Remote img2img job {job_id} was cancelled during generation")
                return

            form_data = {
                "prompt": prompt,
                "width": str(width),
                "height": str(height),
                "strength": str(strength),
                "num_outputs": "1",  # one at a time over HTTP
            }
            if seed is not None:
                form_data["seed"] = str(seed + i)

            if "base" in model.lower():
                form_data["steps"] = str(steps)
                form_data["guidance_scale"] = str(guidance_scale if guidance_scale else 4.0)
                if negative_prompt:
                    form_data["negative_prompt"] = negative_prompt
            else:
                # Turbo — guidance MUST be 0.0; CFG > 0 breaks the distillation
                form_data["guidance_scale"] = str(guidance_scale if guidance_scale else 0.0)

            if filename:
                form_data["filename"] = filename

            stage = "loading_model" if i == 0 else "generating"
            await db.update_job(
                job_id,
                metadata={"remote_stage": stage, "remote_progress": f"{i}/{num_outputs}"},
            )
            logger.info(f"Sending img2img request to {endpoint} for output {i+1}/{num_outputs}")

            async with httpx.AsyncClient(timeout=600.0) as client:
                files = {"image": ("source.png", image_data, "image/png")}
                resp = await client.post(endpoint, data=form_data, files=files)

                if resp.status_code == 200:
                    content_type = resp.headers.get("content-type", "")
                    if "image/png" in content_type:
                        timestamp = int(time.time())
                        output_filename = f"img2img_{timestamp}_{i+1}.png"
                        output_path = output_dir / output_filename
                        output_path.write_bytes(resp.content)
                        result_paths.append(f"/outputs/web_jobs/{job_id}/{output_filename}")
                        logger.info(f"Remote img2img {i+1}/{num_outputs} saved: {output_path}")
                    elif "application/json" in content_type:
                        data = resp.json()
                        if data.get("success") and data.get("images"):
                            for img_info in data["images"]:
                                if isinstance(img_info, dict) and "image" in img_info:
                                    img_bytes = base64.b64decode(img_info["image"])
                                    timestamp = int(time.time())
                                    output_filename = f"img2img_{timestamp}_{i+1}.png"
                                    output_path = output_dir / output_filename
                                    output_path.write_bytes(img_bytes)
                                    result_paths.append(f"/outputs/web_jobs/{job_id}/{output_filename}")
                        elif "job_id" in data:
                            remote_job_id = data["job_id"]
                            image_bytes = await _poll_remote_job(base_url, remote_job_id, job_id)
                            if image_bytes:
                                timestamp = int(time.time())
                                output_filename = f"img2img_{timestamp}_{i+1}.png"
                                output_path = output_dir / output_filename
                                output_path.write_bytes(image_bytes)
                                result_paths.append(f"/outputs/web_jobs/{job_id}/{output_filename}")
                    else:
                        logger.warning(f"Unexpected content-type from remote: {content_type}")
                else:
                    error_msg = resp.text[:500]
                    logger.error(f"Remote img2img failed: {resp.status_code} - {error_msg}")
                    raise RuntimeError(f"Remote returned {resp.status_code}: {error_msg}")

        if result_paths:
            await db.update_job(
                job_id,
                status=JobStatus.COMPLETED,
                result_paths=result_paths,
                metadata={"remote_stage": "completed"},
            )
            job = await db.get_job(job_id)
            if job:
                await db.upsert_images_for_job(job)
            logger.info(f"Remote img2img job {job_id} completed with {len(result_paths)} images from {device_name}")
        else:
            raise RuntimeError("No images returned from remote img2img")

    except Exception as e:
        logger.exception(f"Remote img2img failed for job {job_id} on device {device_id}")
        if not await _is_job_cancelled(job_id):
            await db.update_job(job_id, status=JobStatus.FAILED, error=str(e))
