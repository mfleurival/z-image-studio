"""
API endpoints for Z-Image Web
"""
from fastapi import APIRouter, HTTPException, BackgroundTasks, Form, UploadFile, File, Request, Query
from fastapi.responses import JSONResponse
import asyncio
import html as html_module
import httpx
import logging
from pathlib import Path
from typing import Optional, List

from ..models import GenerationRequest, EnhanceRequest, JobStatus
from ..services import (
    get_job_manager, get_enhancer, get_local_generator,
    EnhancementMode, preprocess_image, get_image_dimensions, calculate_output_dimensions,
    JobStatus as ServiceJobStatus,
    get_runtime_settings,
    # Device distribution + generation queues
    get_local_generation_queue,
    get_remote_http_generation_queue,
    get_device_distribution_service,
    GenerationTask,
    # Generation Tasks
    run_local_txt2img_task,
    run_zimage_base_task,
    run_local_img2img_task,
    run_img2img_base_task,
    run_remote_http_task,
    run_remote_img2img_task,
    get_ratings_store,
    hash_prompt,
)
from ..services.database import get_database
from ..config import settings

router = APIRouter(prefix="/api", tags=["api"])
logger = logging.getLogger(__name__)

# Get singleton instances (kept for backward compat with legacy functions)
job_manager = get_job_manager()
llm_enhancer = get_enhancer()
local_generator = get_local_generator()
ratings_store = get_ratings_store()


async def _db():
    """Get database service instance."""
    return await get_database()

# Worker state tracking for diagnostics
_local_worker_state = {"active_job": None, "status": "idle", "jobs_completed": 0}
_remote_http_worker_state = {"active_job": None, "status": "idle", "jobs_completed": 0}

async def local_generation_worker():
    """Process local (M4) generation tasks one at a time, in queue order."""
    global _local_worker_state
    queue = get_local_generation_queue()
    logger.info("=" * 60)
    logger.info("LOCAL (M4) GENERATION QUEUE WORKER STARTED")
    logger.info(f"Queue initialized: {queue is not None}, initial size: {queue.qsize()}")
    logger.info("=" * 60)

    _local_worker_state["status"] = "waiting"
    tasks_processed = 0
    while True:
        try:
            _local_worker_state["status"] = "waiting"
            _local_worker_state["active_job"] = None
            logger.debug(f"[LOCAL] Worker waiting for task... (processed so far: {tasks_processed})")
            task: GenerationTask = await queue.get()
            tasks_processed += 1
            _local_worker_state["status"] = "processing"
            _local_worker_state["active_job"] = task.job_id
            logger.info("=" * 40)
            logger.info(f"[LOCAL] WORKER: Picked up job {task.job_id}")
            logger.info(f"  - Task function: {task.task_fn.__name__}")
            logger.info(f"  - Queue size after pickup: {queue.qsize()}")
            logger.info(f"  - Total tasks processed: {tasks_processed}")
            logger.info("=" * 40)

            try:
                logger.info(f"[LOCAL] WORKER: Starting execution for job {task.job_id}")
                await task.task_fn(**task.kwargs)
                logger.info(f"[LOCAL] WORKER: Completed job {task.job_id} successfully")
                _local_worker_state["jobs_completed"] += 1
            except Exception as e:
                logger.exception(f"[LOCAL] WORKER: Task failed for job {task.job_id}: {e}")
                # Update job status to failed
                try:
                    await (await _db()).update_job(task.job_id, status=ServiceJobStatus.FAILED, error=str(e))
                except Exception as update_err:
                    logger.error(f"[LOCAL] WORKER: Failed to update job status: {update_err}")
            finally:
                queue.task_done()
                logger.info(f"[LOCAL] WORKER: Marked job {task.job_id} as done in queue")
        except asyncio.CancelledError:
            _local_worker_state["status"] = "stopped"
            logger.info("[LOCAL] WORKER: Generation queue worker shutting down (cancelled)")
            break
        except Exception as e:
            logger.error(f"[LOCAL] WORKER: Unexpected error in queue worker: {e}")
            logger.exception(e)
            await asyncio.sleep(1)

async def remote_http_generation_worker():
    """Process remote HTTP generation tasks one at a time, in queue order."""
    global _remote_http_worker_state
    queue = get_remote_http_generation_queue()
    logger.info("=" * 60)
    logger.info("REMOTE HTTP GENERATION QUEUE WORKER STARTED")
    logger.info(f"Queue initialized: {queue is not None}, initial size: {queue.qsize()}")
    logger.info("=" * 60)

    _remote_http_worker_state["status"] = "waiting"
    tasks_processed = 0
    while True:
        try:
            _remote_http_worker_state["status"] = "waiting"
            _remote_http_worker_state["active_job"] = None
            logger.debug(f"[REMOTE HTTP] Worker waiting for task... (processed so far: {tasks_processed})")
            task: GenerationTask = await queue.get()
            tasks_processed += 1
            _remote_http_worker_state["status"] = "processing"
            _remote_http_worker_state["active_job"] = task.job_id
            logger.info("=" * 40)
            logger.info(f"[REMOTE HTTP] WORKER: Picked up job {task.job_id}")
            logger.info(f"  - Task function: {task.task_fn.__name__}")
            logger.info(f"  - Queue size after pickup: {queue.qsize()}")
            logger.info(f"  - Total tasks processed: {tasks_processed}")
            logger.info("=" * 40)

            try:
                logger.info(f"[REMOTE HTTP] WORKER: Starting execution for job {task.job_id}")
                await task.task_fn(**task.kwargs)
                logger.info(f"[REMOTE HTTP] WORKER: Completed job {task.job_id} successfully")
                _remote_http_worker_state["jobs_completed"] += 1
            except Exception as e:
                logger.exception(f"[REMOTE HTTP] WORKER: Task failed for job {task.job_id}: {e}")
                # Update job status to failed
                try:
                    await (await _db()).update_job(task.job_id, status=ServiceJobStatus.FAILED, error=str(e))
                except Exception as update_err:
                    logger.error(f"[REMOTE HTTP] WORKER: Failed to update job status: {update_err}")
            finally:
                queue.task_done()
                logger.info(f"[REMOTE HTTP] WORKER: Marked job {task.job_id} as done in queue")
        except asyncio.CancelledError:
            _remote_http_worker_state["status"] = "stopped"
            logger.info("[REMOTE HTTP] WORKER: Generation queue worker shutting down (cancelled)")
            break
        except Exception as e:
            logger.error(f"[REMOTE HTTP] WORKER: Unexpected error in queue worker: {e}")
            logger.exception(e)
            await asyncio.sleep(1)

# Legacy worker function for backwards compatibility
async def generation_worker():
    """Legacy function - starts local worker for backwards compatibility."""
    await local_generation_worker()


@router.get("/health")
async def health_check():
    """Service health check"""
    local_health = await local_generator.health_check()
    rs = get_runtime_settings()
    return {
        "status": "ok",
        "local_generator": local_health,
        "config": {
            "lmstudio_api": rs.get_lmstudio_base_url(),
            "local_generator_url": settings.LOCAL_GENERATOR_URL,
        }
    }


@router.get("/diagnostics")
async def get_diagnostics():
    """Detailed diagnostics for debugging queue and connection issues"""
    import httpx
    from datetime import datetime

    diagnostics = {
        "timestamp": datetime.now().isoformat(),
        "workers": {
            "local": {
                "status": _local_worker_state["status"],
                "active_job": _local_worker_state["active_job"],
                "jobs_completed": _local_worker_state["jobs_completed"],
                "queue_size": get_local_generation_queue().qsize(),
                "device": "local",
            },
            "remote_http": {
                "status": _remote_http_worker_state["status"],
                "active_job": _remote_http_worker_state["active_job"],
                "jobs_completed": _remote_http_worker_state["jobs_completed"],
                "queue_size": get_remote_http_generation_queue().qsize(),
                "device": "remote_http",
            },
        },
        "queue": {
            "local": {
                "size": get_local_generation_queue().qsize(),
                "initialized": get_local_generation_queue() is not None,
                "device": "local",
            },
            "remote_http": {
                "size": get_remote_http_generation_queue().qsize(),
                "initialized": get_remote_http_generation_queue() is not None,
                "device": "remote_http",
            },
            # Legacy field for backwards compatibility
            "size": get_local_generation_queue().qsize(),
            "initialized": get_local_generation_queue() is not None,
        },
        "flask_service": {
            "url": settings.LOCAL_GENERATOR_URL,
            "status": "unknown",
            "error": None,
            "queue_status": None,
        },
        "recent_jobs": [],
    }

    # Test Flask service connection
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            # Health check
            health_resp = await client.get(f"{settings.LOCAL_GENERATOR_URL}/health")
            if health_resp.status_code == 200:
                diagnostics["flask_service"]["status"] = "connected"
                diagnostics["flask_service"]["health"] = health_resp.json()
            else:
                diagnostics["flask_service"]["status"] = "error"
                diagnostics["flask_service"]["error"] = f"HTTP {health_resp.status_code}"

            # Queue status from Flask
            try:
                queue_resp = await client.get(f"{settings.LOCAL_GENERATOR_URL}/queue-status")
                if queue_resp.status_code == 200:
                    diagnostics["flask_service"]["queue_status"] = queue_resp.json()
            except Exception as e:
                diagnostics["flask_service"]["queue_status"] = {"error": str(e)}

    except httpx.ConnectError as e:
        diagnostics["flask_service"]["status"] = "unreachable"
        diagnostics["flask_service"]["error"] = f"Cannot connect: {str(e)}"
    except Exception as e:
        diagnostics["flask_service"]["status"] = "error"
        diagnostics["flask_service"]["error"] = str(e)

    # Get recent jobs
    try:
        jobs = await (await _db()).list_jobs(limit=10)
        diagnostics["recent_jobs"] = [
            {
                "id": j.id,
                "status": j.status.value if hasattr(j.status, 'value') else str(j.status),
                "created_at": j.created_at.isoformat() if j.created_at else None,
                "prompt_preview": j.original_prompt[:50] + "..." if j.original_prompt and len(j.original_prompt) > 50 else j.original_prompt,
            }
            for j in jobs
        ]
    except Exception as e:
        diagnostics["recent_jobs"] = {"error": str(e)}

    return diagnostics


@router.post("/diagnostics/cleanup-stuck-jobs")
async def cleanup_stuck_jobs():
    """
    Mark all stuck jobs (pending, queued, processing, enhancing) as failed.
    Use this after server restart if jobs are stuck in the queue.
    """
    from datetime import datetime

    active_statuses = {
        ServiceJobStatus.PENDING,
        ServiceJobStatus.PROCESSING,
        ServiceJobStatus.QUEUED,
        ServiceJobStatus.ENHANCING,
    }

    # Get all jobs in active states
    stuck_jobs = []
    for status in active_statuses:
        stuck_jobs.extend(await (await _db()).list_jobs(status=status))

    cleaned_count = 0
    cleaned_jobs = []

    for job in stuck_jobs:
        await (await _db()).update_job(
            job.id,
            status=ServiceJobStatus.FAILED,
            error="Marked as failed during queue cleanup (server restart or manual cleanup)"
        )
        cleaned_count += 1
        cleaned_jobs.append({
            "id": job.id,
            "previous_status": job.status.value if hasattr(job.status, 'value') else str(job.status),
            "prompt_preview": job.original_prompt[:50] + "..." if job.original_prompt and len(job.original_prompt) > 50 else job.original_prompt,
        })
        logger.info(f"Cleanup: Marked stuck job {job.id} (was {job.status}) as FAILED")

    return {
        "status": "ok",
        "cleaned_count": cleaned_count,
        "cleaned_jobs": cleaned_jobs,
        "message": f"Marked {cleaned_count} stuck job(s) as failed"
    }


@router.post("/diagnostics/test-generation")
async def test_generation():
    """Submit a minimal test job to verify the pipeline works"""
    import httpx

    result = {
        "steps": [],
        "success": False,
    }

    # Step 1: Check Flask service
    result["steps"].append({"name": "Check Flask service", "status": "running"})
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{settings.LOCAL_GENERATOR_URL}/health")
            if resp.status_code == 200:
                result["steps"][-1]["status"] = "passed"
                result["steps"][-1]["detail"] = resp.json()
            else:
                result["steps"][-1]["status"] = "failed"
                result["steps"][-1]["detail"] = f"HTTP {resp.status_code}"
                return result
    except Exception as e:
        result["steps"][-1]["status"] = "failed"
        result["steps"][-1]["detail"] = str(e)
        return result

    # Step 2: Check queue
    result["steps"].append({"name": "Check queue", "status": "running"})
    queue = get_local_generation_queue()
    result["steps"][-1]["status"] = "passed"
    result["steps"][-1]["detail"] = {"queue_size": queue.qsize(), "initialized": queue is not None}

    # Step 3: Submit test job directly to Flask
    result["steps"].append({"name": "Submit test job to Flask", "status": "running"})
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            test_payload = {
                "prompt": "test image, simple colors",
                "width": 512,
                "height": 512,
                "num_outputs": 1,
                "steps": 20,
                "guidance_scale": 3.5,
            }
            resp = await client.post(
                f"{settings.LOCAL_GENERATOR_URL}/generate-zimage-base",
                json=test_payload
            )
            if resp.status_code == 200:
                result["steps"][-1]["status"] = "passed"
                result["steps"][-1]["detail"] = resp.json()
                result["success"] = True
            else:
                result["steps"][-1]["status"] = "failed"
                result["steps"][-1]["detail"] = {"status_code": resp.status_code, "body": resp.text[:500]}
    except Exception as e:
        result["steps"][-1]["status"] = "failed"
        result["steps"][-1]["detail"] = str(e)

    return result


# ── Local Generator Service Controls ─────────────────────────────────────────
# These endpoints provide status/control for the local MPS service (port 8056)


@router.get("/local/status")
async def get_local_service_status():
    """
    Get comprehensive status of the local MPS generator service.
    Returns health, loaded pipelines, queue status, and job counts.
    """
    # Get health check (includes pipeline status)
    health = await local_generator.health_check()

    # Get queue status
    queue_status = await local_generator.get_queue_status()

    # Determine overall status
    if not health.get("healthy", False) and health.get("error"):
        status = "offline"
    elif health.get("status") == "healthy":
        status = "online"
    else:
        status = "unknown"

    # Extract pipeline status from health response
    pipelines = health.get("pipelines", {})

    return {
        "status": status,
        "pipelines": pipelines,
        "active_jobs": queue_status.get("active_jobs", 0),
        "active_generations": queue_status.get("active_jobs", 0),
        "total_jobs": health.get("total_jobs", 0),
        "queue_depth": queue_status.get("queue_depth", 0),
        "queued_job_ids": queue_status.get("queued_job_ids", []),
        "error": health.get("error") or queue_status.get("error"),
    }


@router.post("/local/preload")
async def preload_local_service():
    """
    Preload the default model pipeline to warm up the GPU.
    This pre-loads weights into memory for faster first generation.
    """
    result = await local_generator.preload_model()

    if result.get("status") == "error":
        raise HTTPException(
            status_code=503,
            detail=result.get("error", "Failed to preload model")
        )

    return {
        "success": True,
        "status": result.get("status", "loaded"),
        "load_time_seconds": result.get("load_time_seconds"),
        "message": result.get("message", "Model preloaded successfully"),
    }


@router.post("/local/unload")
async def unload_local_service():
    """
    Unload all pipelines from the local MPS service to free GPU memory.
    Returns 409 if there are active generations in progress.
    """
    # First check if there are active jobs
    queue_status = await local_generator.get_queue_status()
    active_jobs = queue_status.get("active_jobs", 0)

    if active_jobs > 0:
        raise HTTPException(
            status_code=409,
            detail=f"Cannot unload: {active_jobs} generation(s) in progress"
        )

    # Attempt to unload
    success = await local_generator.unload_model()

    if not success:
        raise HTTPException(
            status_code=503,
            detail="Failed to unload pipelines"
        )

    return {
        "success": True,
        "message": "Pipelines unloaded successfully",
    }


@router.post("/generate")
async def generate_image(
    request: Request,
    background_tasks: BackgroundTasks,
    prompt: str = Form(...),
    target_device: str = Form("local"),
    aspect_ratio: Optional[str] = Form(None),  # Legacy single value (deprecated)
    seed: Optional[str] = Form(None),
    num_outputs: int = Form(1),
    strength: float = Form(0.8),
    filename: Optional[str] = Form(None),
    model: str = Form("zimage-base"),
    # Z-Image Base specific parameters
    negative_prompt: Optional[str] = Form(None),
    steps: int = Form(28),
    guidance_scale: float = Form(4.0),
):
    """Submit a new image generation job (accepts form data from HTMX) - always uses Z-Image Base

    Supports multi-size batch generation:
    - Form field 'aspect_ratios[]' (checkbox array) for multiple sizes
    - num_outputs applies per size (e.g., 2 sizes x 3 outputs = 6 total images)
    """
    # Parse aspect ratios from the new checkbox array format
    form_data = await request.form()
    aspect_ratios_list = form_data.getlist("aspect_ratios[]")

    # Fall back to legacy single aspect_ratio if no array provided
    if not aspect_ratios_list:
        if aspect_ratio:
            aspect_ratios_list = [aspect_ratio]
        else:
            aspect_ratios_list = ["1:1_md"]  # Default

    logger.info(f"Generate request: {len(aspect_ratios_list)} sizes x {num_outputs} outputs = {len(aspect_ratios_list) * num_outputs} total images")

    # Parse seed (form sends empty string for no value)
    seed_int = int(seed) if seed and seed.strip() else None

    # Trigger immediate LLM unload to free GPU memory for image generation
    llm_enhancer.trigger_immediate_unload()

    # If multiple sizes, generate a batch ID to group them
    batch_id = (await _db()).generate_batch_id() if len(aspect_ratios_list) > 1 else None

    jobs_created = []

    # Get device distribution service for routing (this Mac / auto / remote-only / specific device)
    device_service = get_device_distribution_service()
    target = "local"  # last-selected target, used for the response partial label

    for ratio in aspect_ratios_list:
        # Use device distribution service to select a device for this job
        device_target = device_service.select_device(target_device)
        target = device_target.target_type
        remote_device_id = device_target.device_id

        logger.info(f"Selected device: {target}" + (f" ({remote_device_id})" if remote_device_id else ""))

        # Look up resolution using the full ratio key (including _md/_sm/_xs/_2k suffix)
        if target == "local":
            resolution = settings.M4_ASPECT_RATIOS.get(ratio, (1024, 1024))
        else:
            resolution = settings.M2_ASPECT_RATIOS.get(ratio, (1024, 1024))
        width, height = resolution

        # Clean ratio for display/metadata (strip size suffixes)
        clean_ratio = ratio.replace("_hr", "").replace("_md", "").replace("_sm", "").replace("_xs", "").replace("_2k", "")

        # Create job metadata
        job_metadata = {"model": model}
        if remote_device_id:
            job_metadata["remote_device_id"] = remote_device_id
            device = get_runtime_settings().get_device(remote_device_id)
            if device:
                job_metadata["remote_device_name"] = device.get("name", "Unknown")

        # Create job
        from ..services import CreateJobRequest, GeneratorType
        job_request = CreateJobRequest(
            prompt=prompt,
            width=width,
            height=height,
            seed=seed_int,
            num_outputs=num_outputs,
            aspect_ratio=clean_ratio,
            generator=GeneratorType.LOCAL if target == "local" else GeneratorType.REMOTE,
            batch_id=batch_id,
            metadata=job_metadata,
        )
        job = await (await _db()).create_job(job_request)
        jobs_created.append(job)
        logger.info(f"Created job {job.id} ({ratio} -> {width}x{height}) for target {target}" + (f" (device: {remote_device_id})" if remote_device_id else "") + (f" in batch {batch_id}" if batch_id else ""))

        # Dispatch to the appropriate queue using the device distribution service
        await (await _db()).update_job(job.id, status=ServiceJobStatus.QUEUED)
        if device_target.is_local:
            if "base" in model.lower():
                # Z-Image Base: supports CFG and negative prompts, 28+ steps
                await device_service.enqueue_task(
                    job_id=job.id,
                    task_fn=run_zimage_base_task,
                    kwargs=dict(
                        job_id=job.id, prompt=prompt, width=width, height=height,
                        seed=seed_int, num_outputs=num_outputs, filename=filename,
                        negative_prompt=negative_prompt, steps=steps, guidance_scale=guidance_scale
                    ),
                    device_target=device_target,
                )
            else:
                # Z-Image Turbo (default): fast generation
                await device_service.enqueue_task(
                    job_id=job.id,
                    task_fn=run_local_txt2img_task,
                    kwargs=dict(
                        job_id=job.id, prompt=prompt, width=width, height=height,
                        seed=seed_int, num_outputs=num_outputs, filename=filename
                    ),
                    device_target=device_target,
                )
        elif device_target.is_remote_http and remote_device_id:
            # Remote HTTP engine (a second Mac reachable over LAN/Tailscale)
            await device_service.enqueue_task(
                job_id=job.id,
                task_fn=run_remote_http_task,
                kwargs=dict(
                    job_id=job.id,
                    device_id=remote_device_id,
                    prompt=prompt,
                    width=width,
                    height=height,
                    seed=seed_int,
                    num_outputs=num_outputs,
                    model=model,
                    filename=filename
                ),
                device_target=device_target,
            )

    # Return HTML partial for HTMX with detailed progress
    from fastapi.responses import HTMLResponse
    import time
    start_time = int(time.time())

    # For single job, show single job status
    if len(jobs_created) == 1:
        job = jobs_created[0]
        width, height = job.width, job.height
        return HTMLResponse(content=f'''
            <div class="job-status-card"
                 hx-get="/api/jobs/{job.id}"
                 hx-trigger="every 1s"
                 hx-swap="outerHTML"
                 data-start-time="{start_time}">
                <div class="job-header">
                    <span class="job-id">Job: {job.id[-8:]}</span>
                    <span class="status-badge status-pending">initializing</span>
                </div>
                <div class="job-progress">
                    <div class="progress-header">
                        <span class="spinner"></span>
                        <span class="progress-stage">Initializing Generation Pipeline</span>
                    </div>
                    <div class="progress-steps">
                        <div class="progress-step active">
                            <span class="step-icon spinner"></span>
                            <span>Submitting job to generator...</span>
                        </div>
                        <div class="progress-step pending">
                            <span class="step-icon waiting"></span>
                            <span>Loading model shards</span>
                        </div>
                        <div class="progress-step pending">
                            <span class="step-icon waiting"></span>
                            <span>Running inference</span>
                        </div>
                        <div class="progress-step pending">
                            <span class="step-icon waiting"></span>
                            <span>Saving output</span>
                        </div>
                    </div>
                </div>
                <div class="job-meta">
                    <span class="model-badge">{model}</span>
                    <span>Size: {width}x{height}</span>
                    <span>Images: {num_outputs}</span>
                    <span>Target: {"Local" if target == "local" else "Remote"}</span>
                </div>
            </div>
        ''')

    # For batch (multiple sizes), show batch status
    total_images = len(jobs_created) * num_outputs
    sizes_str = ", ".join([f"{j.width}x{j.height}" for j in jobs_created])
    jobs_html = "".join([f'''
        <div class="batch-job-item"
             hx-get="/api/jobs/{job.id}"
             hx-trigger="every 1s"
             hx-swap="outerHTML">
            <span class="job-size">{job.width}x{job.height}</span>
            <span class="status-badge status-pending">queued</span>
            <span class="job-count">{num_outputs} img</span>
        </div>
    ''' for job in jobs_created])

    return HTMLResponse(content=f'''
        <div class="batch-status-card" data-batch-id="{batch_id}" data-start-time="{start_time}">
            <div class="batch-header">
                <span class="batch-label">Batch Generation</span>
                <span class="batch-count">{len(jobs_created)} sizes x {num_outputs} = {total_images} images</span>
            </div>
            <div class="batch-progress">
                <div class="progress-header">
                    <span class="spinner"></span>
                    <span class="progress-stage">Processing batch...</span>
                </div>
            </div>
            <div class="batch-jobs">
                {jobs_html}
            </div>
            <div class="job-meta">
                <span class="model-badge">{model}</span>
                <span>Sizes: {sizes_str}</span>
            </div>
        </div>
    ''')


@router.post("/generate-img2img")
async def generate_img2img(
    request: Request,
    background_tasks: BackgroundTasks,
    image: UploadFile = File(...),
    prompt: str = Form(...),
    aspect_ratio: str = Form("source"),
    seed: Optional[str] = Form(None),
    num_outputs: int = Form(1),
    strength: float = Form(0.50),
    guidance_scale: Optional[float] = Form(None),
    filename: Optional[str] = Form(None),
    model: str = Form("zimage-base"),
    # Z-Image Base specific parameters
    negative_prompt: Optional[str] = Form(None),
    steps: int = Form(28),
    # Device selection
    target_device: str = Form("local"),
):
    """Submit a new image-to-image generation job (routes to model-specific pipeline, supports remote devices)"""

    # Read and validate the uploaded image
    image_data = await image.read()

    if len(image_data) == 0:
        from fastapi.responses import HTMLResponse
        return HTMLResponse(content='<div class="error-message">No image data received</div>')

    if len(image_data) > 20 * 1024 * 1024:  # 20MB limit
        from fastapi.responses import HTMLResponse
        return HTMLResponse(content='<div class="error-message">Image too large (max 20MB)</div>')

    try:
        # Preprocess the image
        processed_image = preprocess_image(image_data, max_dimension=1280)
        source_width, source_height = get_image_dimensions(processed_image)
    except Exception as e:
        from fastapi.responses import HTMLResponse
        return HTMLResponse(content=f'<div class="error-message">Invalid image: {str(e)}</div>')

    # Calculate output dimensions
    if aspect_ratio == "source":
        width, height = source_width, source_height
    else:
        resolution = settings.M4_ASPECT_RATIOS.get(aspect_ratio, (1024, 1024))
        width, height = resolution

    # Parse seed
    seed_int = int(seed) if seed and seed.strip() else None

    # Select a device (this Mac / auto / remote-only / specific device)
    device_service = get_device_distribution_service()
    device_target = device_service.select_device(target_device)
    remote_device_id = device_target.device_id
    is_remote = device_target.is_remote_http and remote_device_id
    logger.info(f"img2img selected device: {device_target.target_type}" + (f" ({remote_device_id})" if remote_device_id else ""))

    # Create job
    from ..services import CreateJobRequest, GeneratorType
    job_metadata = {"model": model, "type": "img2img", "strength": strength, "guidance_scale": guidance_scale}
    if remote_device_id:
        job_metadata["remote_device_id"] = remote_device_id
        _dev = get_runtime_settings().get_device(remote_device_id)
        if _dev:
            job_metadata["remote_device_name"] = _dev.get("name", "Unknown")
    job_request = CreateJobRequest(
        prompt=prompt,
        width=width,
        height=height,
        seed=seed_int,
        num_outputs=num_outputs,
        aspect_ratio=aspect_ratio,
        generator=GeneratorType.REMOTE if is_remote else GeneratorType.LOCAL,
        source_image_path=f"uploaded_{image.filename}",
        img2img_strength=strength,
        metadata=job_metadata,
    )
    job = await (await _db()).create_job(job_request)
    logger.info(f"Created img2img job {job.id}")

    # Persist source image to disk for restart capability
    upload_dir = Path(f"/data/uploads/{job.id}")
    upload_dir.mkdir(parents=True, exist_ok=True)
    (upload_dir / "source.png").write_bytes(processed_image)
    await (await _db()).update_job(job.id, metadata={**job.metadata, "source_image_disk_path": str(upload_dir / "source.png")})

    # Trigger immediate LLM unload
    llm_enhancer.trigger_immediate_unload()

    await (await _db()).update_job(job.id, status=ServiceJobStatus.QUEUED)
    logger.info(f"Queueing img2img generation for job {job.id} on {device_target.target_type} (model={model})")

    # Route to a remote device, or the correct local img2img task by model
    if is_remote:
        # Remote HTTP engine (a second Mac reachable over LAN/Tailscale)
        await device_service.enqueue_task(
            job_id=job.id,
            task_fn=run_remote_img2img_task,
            kwargs=dict(
                job_id=job.id, device_id=remote_device_id, prompt=prompt,
                image_data=processed_image, width=width, height=height,
                seed=seed_int, num_outputs=num_outputs, strength=strength,
                model=model, negative_prompt=negative_prompt,
                steps=steps, guidance_scale=guidance_scale, filename=filename
            ),
            device_target=device_target,
        )
    elif "base" in model.lower():
        # Z-Image Base: supports CFG and negative prompts
        await get_local_generation_queue().put(GenerationTask(
            job_id=job.id,
            task_fn=run_img2img_base_task,
            kwargs=dict(
                job_id=job.id, prompt=prompt, image_data=processed_image,
                width=width, height=height, seed=seed_int, num_outputs=num_outputs,
                strength=strength, negative_prompt=negative_prompt,
                steps=steps, guidance_scale=guidance_scale if guidance_scale else 4.0,
                filename=filename
            )
        ))
    else:
        # Z-Image Turbo (default): fast generation
        await get_local_generation_queue().put(GenerationTask(
            job_id=job.id,
            task_fn=run_local_img2img_task,
            kwargs=dict(
                job_id=job.id, prompt=prompt, image_data=processed_image,
                width=width, height=height, seed=seed_int, num_outputs=num_outputs,
                strength=strength, guidance_scale=guidance_scale if guidance_scale else 0.0,
                filename=filename
            )
        ))

    # Return HTML partial for HTMX
    from fastapi.responses import HTMLResponse
    import time
    start_time = int(time.time())

    return HTMLResponse(content=f'''
        <div class="job-status-card"
             hx-get="/api/jobs/{job.id}"
             hx-trigger="every 1s"
             hx-swap="outerHTML"
             data-start-time="{start_time}">
            <div class="job-header">
                <span class="job-id">Job: {job.id[-8:]}</span>
                <span class="status-badge status-pending">initializing</span>
            </div>
            <div class="job-progress">
                <div class="progress-header">
                    <span class="spinner"></span>
                    <span class="progress-stage">Initializing Img2Img Pipeline</span>
                </div>
                <div class="progress-steps">
                    <div class="progress-step active">
                        <span class="step-icon spinner"></span>
                        <span>Preprocessing source image...</span>
                    </div>
                    <div class="progress-step pending">
                        <span class="step-icon waiting"></span>
                        <span>Loading img2img model</span>
                    </div>
                    <div class="progress-step pending">
                        <span class="step-icon waiting"></span>
                        <span>Running transformation (strength: {strength})</span>
                    </div>
                    <div class="progress-step pending">
                        <span class="step-icon waiting"></span>
                        <span>Saving output</span>
                    </div>
                </div>
            </div>
            <div class="job-meta">
                <span class="model-badge">{model}</span>
                <span>Size: {width}x{height}</span>
                <span>Strength: {strength}</span>
                <span>Images: {num_outputs}</span>
            </div>
        </div>
    ''')

@router.get("/jobs")
async def list_jobs(limit: int = 100):
    """List recent jobs"""
    jobs = await (await _db()).list_jobs(limit=limit)
    return {"jobs": [job.to_dict() for job in jobs]}


@router.get("/jobs/active")
async def get_active_jobs():
    """Get active jobs for the sidebar panel - returns HTML for HTMX with granular progress"""
    from fastapi.responses import HTMLResponse
    from ..services import JobStatus as ServiceJobStatus, GeneratorType

    # Get all jobs and filter to active ones
    all_jobs = await (await _db()).list_jobs(limit=50)
    active_statuses = (ServiceJobStatus.PENDING, ServiceJobStatus.PROCESSING, ServiceJobStatus.QUEUED, ServiceJobStatus.ENHANCING)
    active_jobs = [j for j in all_jobs if j.status in active_statuses]

    # Debug logging
    if all_jobs:
        logger.info(f"Active jobs check: {len(all_jobs)} total jobs, statuses: {[(j.id[-8:], j.status.value) for j in all_jobs[:10]]}")
    logger.info(f"Found {len(active_jobs)} active jobs")

    if not active_jobs:
        return HTMLResponse(content='''
            <div class="empty-state-mini">
                <span>No active jobs</span>
            </div>
        ''')

    # Sort active jobs by created_at descending (newest first) for display
    active_jobs.sort(key=lambda j: j.created_at, reverse=True)

    # Calculate queue positions for pending/queued jobs
    local_queue = [j for j in active_jobs if j.generator == GeneratorType.LOCAL]
    remote_queue = [j for j in active_jobs if j.generator == GeneratorType.REMOTE]
    local_queue.sort(key=lambda j: j.created_at)
    remote_queue.sort(key=lambda j: j.created_at)
    local_positions = {j.id: (i + 1, len(local_queue)) for i, j in enumerate(local_queue)}
    remote_positions = {j.id: (i + 1, len(remote_queue)) for i, j in enumerate(remote_queue)}

    html_items = []
    for job in active_jobs:
        # Determine device info
        is_remote = job.generator == GeneratorType.REMOTE
        if is_remote:
            device_name = job.metadata.get("remote_device_name", "Remote")
            if "(" in device_name:
                device_name = device_name.split("(")[0].strip()
            device_class = "device-remote"
            position, total = remote_positions.get(job.id, (1, 1))
        else:
            device_name = "Local (M4)"
            device_class = "device-local"
            position, total = local_positions.get(job.id, (1, 1))

        status_text = job.status.value
        status_class = job.status.value
        job_id = job.id

        # Get job details for display
        model_name = job.metadata.get("model", "z-image-turbo")
        model_display = model_name.upper().replace("-", " ") if "z-image" in model_name.lower() else model_name
        size_display = f"{job.width}x{job.height}"
        images_display = f"{job.num_outputs} img{'s' if job.num_outputs > 1 else ''}"

        # Compute step states for progress visualization
        progress_pct = 0
        step1_class, step1_icon = "pending", "waiting"
        step2_class, step2_icon = "pending", "waiting"
        step3_class, step3_icon = "pending", "waiting"
        step4_class, step4_icon = "pending", "waiting"
        step1_label = f"Submitting to {device_name}"
        step2_label = "Loading model shards"
        step3_label = "Running inference"
        step4_label = "Saving output files"

        # Local job step progress
        local_step = None
        local_total_steps = None
        local_stage = None

        if job.status == ServiceJobStatus.PENDING:
            progress_pct = 2
            step1_class, step1_icon = "active", "spinner"

        elif job.status == ServiceJobStatus.QUEUED:
            progress_pct = 5
            step1_class, step1_icon = "active", "spinner"
            step1_label = f"Queued on {device_name}..."

        elif job.status == ServiceJobStatus.PROCESSING:
            if is_remote:
                stage = job.metadata.get("remote_stage", "")
                step = job.metadata.get("remote_step", 0)
                total_steps = job.metadata.get("remote_total_steps", 28)

                if stage in ("loading", "loading_model"):
                    step1_class, step1_icon = "completed", "check"
                    step2_class, step2_icon = "active", "spinner"
                    progress_pct = 15
                elif stage in ("inference", "generating"):
                    step1_class, step1_icon = "completed", "check"
                    step2_class, step2_icon = "completed", "check"
                    step3_class, step3_icon = "active", "spinner"
                    if total_steps > 0:
                        progress_pct = 20 + int((step / total_steps) * 65)
                        step3_label = f"Running inference (Step {step}/{total_steps})"
                    else:
                        progress_pct = 50
                elif stage == "saving":
                    step1_class, step1_icon = "completed", "check"
                    step2_class, step2_icon = "completed", "check"
                    step3_class, step3_icon = "completed", "check"
                    step4_class, step4_icon = "active", "spinner"
                    progress_pct = 90
                else:
                    step1_class, step1_icon = "active", "spinner"
                    progress_pct = 5
            else:
                # Local jobs - fetch live status
                if job.external_job_id:
                    try:
                        live_status = await local_generator.check_status(job.external_job_id)
                        local_step = live_status.get("step")
                        local_total_steps = live_status.get("total_steps")
                        local_stage = live_status.get("stage")

                        if local_stage in ("loading", "loading_model"):
                            step1_class, step1_icon = "completed", "check"
                            step2_class, step2_icon = "active", "spinner"
                            progress_pct = 15
                            step2_label = "Loading Z-Image model shards"
                        elif local_stage in ("inference", "generating"):
                            step1_class, step1_icon = "completed", "check"
                            step2_class, step2_icon = "completed", "check"
                            step3_class, step3_icon = "active", "spinner"
                            if local_step is not None and local_total_steps is not None and local_total_steps > 0:
                                progress_pct = 20 + int((local_step / local_total_steps) * 65)
                                step3_label = f"Running inference (Step {local_step}/{local_total_steps})"
                            else:
                                progress_pct = 50
                        elif local_stage == "saving":
                            step1_class, step1_icon = "completed", "check"
                            step2_class, step2_icon = "completed", "check"
                            step3_class, step3_icon = "completed", "check"
                            step4_class, step4_icon = "active", "spinner"
                            progress_pct = 90
                        else:
                            step1_class, step1_icon = "completed", "check"
                            step2_class, step2_icon = "active", "spinner"
                            progress_pct = 30
                    except Exception:
                        step1_class, step1_icon = "completed", "check"
                        step2_class, step2_icon = "active", "spinner"
                        progress_pct = 30
                else:
                    step1_class, step1_icon = "active", "spinner"
                    progress_pct = 10

        # Cancel button for active jobs
        cancel_btn = f'''<button class="cancel-btn"
            hx-post="/api/jobs/{job_id}/cancel"
            hx-target="closest .job-status-card"
            hx-swap="outerHTML"
            onclick="event.stopPropagation()">Cancel</button>'''

        # Prepare prompt preview with truncation
        full_prompt = job.prompt or ""
        prompt_preview = full_prompt[:80] + "..." if len(full_prompt) > 80 else full_prompt

        html_items.append(f'''
            <div class="job-status-card status-{status_class}">
                <div class="job-header">
                    <span class="job-id">Job: {job_id[-8:]}</span>
                    <span class="device-badge {device_class}">{device_name}</span>
                    <span class="status-badge status-{status_class}">{status_text}</span>
                    {cancel_btn}
                </div>
                <div class="job-prompt" title="{full_prompt}">{prompt_preview}</div>
                <div class="job-progress">
                    <div class="progress-bar-container">
                        <div class="progress-bar" style="width: {progress_pct}%"></div>
                    </div>
                    <div class="progress-steps">
                        <div class="progress-step {step1_class}">
                            <span class="step-icon {step1_icon}"></span>
                            <span>{step1_label}</span>
                        </div>
                        <div class="progress-step {step2_class}">
                            <span class="step-icon {step2_icon}"></span>
                            <span>{step2_label}</span>
                        </div>
                        <div class="progress-step {step3_class}">
                            <span class="step-icon {step3_icon}"></span>
                            <span>{step3_label}</span>
                        </div>
                        <div class="progress-step {step4_class}">
                            <span class="step-icon {step4_icon}"></span>
                            <span>{step4_label}</span>
                        </div>
                    </div>
                </div>
                <div class="job-details-info">
                    Seed: {job.seed or 'random'} | Resolution: {size_display}
                </div>
                <div class="job-meta">
                    <span class="model-badge">{model_display}</span>
                    <span>Size: {size_display}</span>
                    <span>Images: {job.num_outputs}</span>
                </div>
            </div>
        ''')

    return HTMLResponse(content="".join(html_items))


@router.get("/jobs/{job_id}")
async def get_job(job_id: str):
    """Get job status - returns HTML for HTMX polling"""
    from fastapi.responses import HTMLResponse
    from ..services import JobStatus as ServiceJobStatus, GeneratorType

    job = await (await _db()).get_job(job_id)
    if not job:
        return HTMLResponse(content='<div class="error-message">Job not found</div>')

    # Check for stalled jobs (Feature 1.3)
    if job.status == ServiceJobStatus.QUEUED:
        if await (await _db()).is_job_stalled(job_id):
            job = await (await _db()).get_job(job_id)

    # For local jobs that are processing, check with the local generator
    progress_info = None
    remote_stage = None
    local_step = None
    local_total_steps = None
    local_step_progress = None
    local_stage = None
    local_model_loaded = False
    is_remote_job = job.generator == GeneratorType.REMOTE
    if job.generator == GeneratorType.LOCAL and job.status == ServiceJobStatus.PROCESSING:
        if job.external_job_id:
            try:
                live_status = await local_generator.check_status(job.external_job_id)
                logger.debug(f"Live status for {job_id}: {live_status}")
                if live_status.get("status") == "completed":
                    await (await _db()).update_job(
                        job_id,
                        status=ServiceJobStatus.COMPLETED,
                        result_paths=live_status.get("result_paths", [])
                    )
                    job = await (await _db()).get_job(job_id)
                elif live_status.get("status") == "failed":
                    await (await _db()).update_job(
                        job_id,
                        status=ServiceJobStatus.FAILED,
                        error=live_status.get("error")
                    )
                    job = await (await _db()).get_job(job_id)
                else:
                    # Store progress info for display
                    progress_info = live_status.get("progress")
                    # Extract step-level progress for local jobs
                    local_step = live_status.get("step")
                    local_total_steps = live_status.get("total_steps")
                    local_step_progress = live_status.get("step_progress")
                    local_stage = live_status.get("stage")
                    local_model_loaded = live_status.get("model_loaded", False)
            except Exception as e:
                logger.warning(f"Failed to check live status: {e}")

    # For remote jobs, read progress from job metadata
    elif is_remote_job and job.status in (ServiceJobStatus.PROCESSING, ServiceJobStatus.QUEUED):
        progress_info = job.metadata.get("remote_progress")
        remote_stage = job.metadata.get("remote_stage")

    # Build HTML response
    status_class = job.status.value
    polling_attr = ''
    poll_interval = "1s"  # Faster polling for better visibility
    if job.status in (ServiceJobStatus.PENDING, ServiceJobStatus.PROCESSING, ServiceJobStatus.QUEUED):
        polling_attr = f'hx-get="/api/jobs/{job_id}" hx-trigger="every {poll_interval}" hx-swap="outerHTML"'

    # Build device badge for job header
    device_badge_html = ''
    if is_remote_job:
        device_display_name = job.metadata.get("remote_device_name", "Remote")
        # Shorten device name for display (e.g., "M3 MacBook (DOOM-BOT-prime)" -> "M3 MacBook")
        if "(" in device_display_name:
            device_display_name = device_display_name.split("(")[0].strip()
        device_badge_html = f'<span class="device-badge device-remote">{device_display_name}</span>'
    else:
        device_badge_html = '<span class="device-badge device-local">Local (M4)</span>'

    # Build images HTML if completed
    images_html = ''
    if job.status == ServiceJobStatus.COMPLETED and job.result_paths:
        images_html = '<div class="job-images">'
        for i, path in enumerate(job.result_paths):
            images_html += f'<a href="{path}" class="glightbox" data-gallery="job-{job.id}"><img src="{path}" alt="Generated image" class="result-thumb"></a>'
        images_html += '</div>'
        # Add edit button to open the post-processing editor
        first_path = job.result_paths[0]
        images_html += f'''
            <div class="job-actions" style="display: flex; gap: var(--spacing-sm); margin-top: var(--spacing-sm);">
                <button type="button" class="btn btn-secondary" style="font-size: 0.8rem; padding: 4px 12px;"
                    onclick="openEditor('{first_path}', {{size: '{job.width}x{job.height}', seed: '{job.seed or "random"}'}})">
                    Edit / Post-Process
                </button>
            </div>
        '''

    # Build error HTML if failed
    error_html = ''
    if job.status == ServiceJobStatus.FAILED and job.error:
        error_html = f'<div class="job-error">Error: {job.error}</div>'

    # Build restart button for failed/cancelled jobs
    restart_html = ''
    if job.status in (ServiceJobStatus.FAILED, ServiceJobStatus.CANCELLED):
        job_type = job.metadata.get("type")
        if job_type == "img2img":
            if job.metadata.get("source_image_disk_path"):
                restart_html = f'<button class="restart-btn" hx-post="/api/jobs/{job_id}/restart" hx-target="closest .job-status-card" hx-swap="outerHTML" hx-confirm="Restart this job?" onclick="event.stopPropagation()">Restart</button>'
            else:
                restart_html = '<span class="restart-unavailable">Restart unavailable (source image not persisted)</span>'
        else:
            # text2img jobs are always restartable
            restart_html = f'<button class="restart-btn" hx-post="/api/jobs/{job_id}/restart" hx-target="closest .job-status-card" hx-swap="outerHTML" hx-confirm="Restart this job?" onclick="event.stopPropagation()">Restart</button>'

    # Detailed progress indicator for processing
    progress_html = ''
    if job.status in (ServiceJobStatus.PENDING, ServiceJobStatus.PROCESSING, ServiceJobStatus.QUEUED):
        # Parse progress info (format: "1/3" or similar)
        current_image = 0
        total_images = job.num_outputs
        is_generating = False
        if progress_info:
            try:
                parts = progress_info.split("/")
                current_image = int(parts[0])
                is_generating = current_image > 0
            except:
                pass

        # Remote job progress uses metadata stages
        device_name = job.metadata.get("remote_device_name", "")

        if is_remote_job:
            # Remote job: derive step states from remote_stage metadata
            # New M3 API stages: "loading" | "inference" | "saving" | "completed"
            # Legacy stages: "connecting" | "loading_model" | "generating"
            # Extract step-level progress for inference stage
            remote_step = job.metadata.get("remote_step")
            remote_total_steps = job.metadata.get("remote_total_steps")
            remote_step_progress = job.metadata.get("remote_step_progress")  # "15/28" format
            model_loaded = job.metadata.get("model_loaded", False)

            # Normalize stage names (support both old and new API formats)
            normalized_stage = remote_stage
            if remote_stage in ("loading_model", "loading"):
                normalized_stage = "loading"
            elif remote_stage in ("generating", "inference"):
                normalized_stage = "inference"
            elif remote_stage == "saving":
                normalized_stage = "saving"

            if normalized_stage == "loading":
                step1_class, step1_icon = "completed", "check"
                step2_class, step2_icon = "active", "spinner"
                step3_class, step3_icon = "pending", "waiting"
                step4_class, step4_icon = "pending", "waiting"
                progress_pct = 15
                stage_text = f"Loading model on {device_name}"
            elif normalized_stage == "inference":
                step1_class, step1_icon = "completed", "check"
                step2_class, step2_icon = "completed", "check"
                step3_class, step3_icon = "active", "spinner"
                step4_class, step4_icon = "pending", "waiting"

                # Calculate progress based on step-level data if available
                if remote_step is not None and remote_total_steps is not None and remote_total_steps > 0:
                    # Step progress within inference stage (20% to 85%)
                    step_pct = (remote_step / remote_total_steps) * 65
                    progress_pct = 20 + step_pct
                    stage_text = f"Step {remote_step}/{remote_total_steps} on {device_name}"
                else:
                    # Fallback to image-based progress
                    base_pct = 30
                    per_image_pct = 55 / max(total_images, 1)
                    progress_pct = base_pct + (current_image * per_image_pct)
                    if current_image > 0:
                        stage_text = f"Generated {current_image}/{total_images} on {device_name}"
                    else:
                        stage_text = f"Running inference on {device_name}"
            elif normalized_stage == "saving":
                step1_class, step1_icon = "completed", "check"
                step2_class, step2_icon = "completed", "check"
                step3_class, step3_icon = "completed", "check"
                step4_class, step4_icon = "active", "spinner"
                progress_pct = 90
                stage_text = f"Saving output on {device_name}"
            else:
                # connecting or unknown
                step1_class, step1_icon = "active", "spinner"
                step2_class, step2_icon = "pending", "waiting"
                step3_class, step3_icon = "pending", "waiting"
                step4_class, step4_icon = "pending", "waiting"
                progress_pct = 5
                stage_text = f"Connecting to {device_name}"

            step1_label = f"Sent to {device_name}"
            step2_label = f"Loading model on {device_name}"
            # Show step progress in the label if available
            if remote_step_progress and normalized_stage == "inference":
                step3_label = f"Running inference (Step {remote_step_progress})"
            else:
                step3_label = f"Generating images ({current_image}/{total_images})"
            step4_label = "Saving & downloading results"
        else:
            # Local job: use step-level progress like remote jobs
            local_device_name = "Local (M4)"

            # Normalize stage names
            normalized_local_stage = local_stage
            if local_stage in ("loading_model", "loading"):
                normalized_local_stage = "loading"
            elif local_stage in ("generating", "inference"):
                normalized_local_stage = "inference"
            elif local_stage == "saving":
                normalized_local_stage = "saving"

            if normalized_local_stage == "loading":
                step1_class, step1_icon = "completed", "check"
                step2_class, step2_icon = "active", "spinner"
                step3_class, step3_icon = "pending", "waiting"
                step4_class, step4_icon = "pending", "waiting"
                progress_pct = 15
                stage_text = f"Loading model on {local_device_name}"
            elif normalized_local_stage == "inference":
                step1_class, step1_icon = "completed", "check"
                step2_class, step2_icon = "completed", "check"
                step3_class, step3_icon = "active", "spinner"
                step4_class, step4_icon = "pending", "waiting"

                # Calculate progress based on step-level data if available
                if local_step is not None and local_total_steps is not None and local_total_steps > 0:
                    # Step progress within inference stage (20% to 85%)
                    step_pct = (local_step / local_total_steps) * 65
                    progress_pct = 20 + step_pct
                    stage_text = f"Step {local_step}/{local_total_steps} on {local_device_name}"
                else:
                    # Fallback to image-based progress
                    base_pct = 30
                    per_image_pct = 55 / max(total_images, 1)
                    progress_pct = base_pct + (current_image * per_image_pct)
                    stage_text = f"Generating {current_image}/{total_images} on {local_device_name}"
            elif normalized_local_stage == "saving":
                step1_class, step1_icon = "completed", "check"
                step2_class, step2_icon = "completed", "check"
                step3_class, step3_icon = "completed", "check"
                step4_class, step4_icon = "active", "spinner"
                progress_pct = 90
                stage_text = f"Saving output on {local_device_name}"
            elif not job.external_job_id:
                # Job not yet submitted to local generator
                step1_class, step1_icon = "active", "spinner"
                step2_class, step2_icon = "pending", "waiting"
                step3_class, step3_icon = "pending", "waiting"
                step4_class, step4_icon = "pending", "waiting"
                progress_pct = 5
                stage_text = f"Submitting to {local_device_name}..."
            else:
                # Job submitted but no stage info yet (queued on local generator)
                step1_class, step1_icon = "completed", "check"
                step2_class, step2_icon = "active", "spinner"
                step3_class, step3_icon = "pending", "waiting"
                step4_class, step4_icon = "pending", "waiting"
                progress_pct = 10
                stage_text = f"Queued on {local_device_name}"

            step1_label = f"Sent to {local_device_name}"
            step2_label = "Loading Z-Image model shards"
            # Show step progress in the label if available
            if local_step_progress and normalized_local_stage == "inference":
                step3_label = f"Running inference (Step {local_step_progress})"
            else:
                step3_label = f"Running inference ({current_image}/{total_images} images)"
            step4_label = "Saving output files"

        # Device badge for progress area - already shown in header, so only show for remote
        device_badge = ''

        progress_html = f'''
            <div class="job-progress">
                <div class="progress-header">
                    <span class="spinner"></span>
                    <span class="progress-stage">{stage_text}</span>{device_badge}
                </div>
                <div class="progress-bar-container">
                    <div class="progress-bar" style="width: {progress_pct}%"></div>
                </div>
                <div class="progress-steps">
                    <div class="progress-step {step1_class}">
                        <span class="step-icon {step1_icon}"></span>
                        <span>{step1_label}</span>
                    </div>
                    <div class="progress-step {step2_class}">
                        <span class="step-icon {step2_icon}"></span>
                        <span>{step2_label}</span>
                    </div>
                    <div class="progress-step {step3_class}">
                        <span class="step-icon {step3_icon}"></span>
                        <span>{step3_label}</span>
                    </div>
                    <div class="progress-step {step4_class}">
                        <span class="step-icon {step4_icon}"></span>
                        <span>{step4_label}</span>
                    </div>
                </div>
                <div class="progress-details">
                    Seed: {job.seed or 'random'} | Resolution: {job.width}x{job.height}{f" | Images: {current_image}/{total_images}" if is_remote_job and total_images > 1 else ""}
                </div>
            </div>
        '''

    # Success message for completed jobs
    success_html = ''
    if job.status == ServiceJobStatus.COMPLETED:
        num_images = len(job.result_paths) if job.result_paths else 0
        # Determine completed device name
        if is_remote_job:
            completed_device = job.metadata.get("remote_device_name", "Remote")
            if "(" in completed_device:
                completed_device = completed_device.split("(")[0].strip()
        else:
            completed_device = "Local (M4)"
        success_html = f'''
            <div class="job-progress" style="background: rgba(16, 185, 129, 0.08); border-color: rgba(16, 185, 129, 0.2);">
                <div class="progress-header" style="color: var(--color-success);">
                    <span class="step-icon check"></span>
                    <span class="progress-stage" style="color: var(--color-success);">Completed on {completed_device}</span>
                </div>
                <div class="progress-details">
                    Generated {num_images} image{"s" if num_images != 1 else ""} | Seed: {job.seed or 'random'}
                    <button type="button" class="reuse-btn" onclick="reuseJobSettings('{job.id}')" style="margin-left: var(--spacing-sm);">Reuse Settings</button>
                </div>
            </div>
        '''

    # Build prompt display for completed/failed jobs
    prompt_html = ''
    if job.status in (ServiceJobStatus.COMPLETED, ServiceJobStatus.FAILED):
        escaped_prompt = html_module.escape(job.original_prompt or '')
        prompt_html = f'''
            <details class="job-prompt-details">
                <summary class="job-prompt-summary">Prompt</summary>
                <p class="job-prompt-text">{escaped_prompt}</p>
            </details>
        '''

    html = f'''
        <div class="job-status-card status-{status_class}" {polling_attr}>
            <div class="job-header">
                <span class="job-id">Job: {job.id[-8:]}</span>
                {device_badge_html}
                <span class="status-badge status-{status_class}">{status_class}</span>
                {f'<button class="cancel-btn" hx-post="/api/jobs/{job_id}/cancel" hx-target="closest .job-status-card" hx-swap="outerHTML" onclick="event.stopPropagation()">Cancel</button>' if job.status in (ServiceJobStatus.PENDING, ServiceJobStatus.PROCESSING, ServiceJobStatus.QUEUED) else ''}
            </div>
            {progress_html}
            {success_html}
            {images_html}
            {error_html}
            {restart_html}
            {prompt_html}
            <div class="job-meta">
                <span class="model-badge">{job.metadata.get("model", "z-image-turbo")}</span>
                {'<span class="type-badge">' + job.metadata.get("type") + '</span>' if job.metadata.get("type") else ''}
                <span>Size: {job.width}x{job.height}</span>
                <span>Images: {job.num_outputs}</span>
                {'<span>Strength: ' + str(job.metadata.get("strength")) + '</span>' if job.metadata.get("strength") is not None else ''}
                {'<span>Guidance: ' + str(job.metadata.get("guidance_scale")) + '</span>' if job.metadata.get("guidance_scale") is not None else ''}
                {'<span>Direction: ' + job.metadata.get("direction") + '</span>' if job.metadata.get("direction") else ''}
                {'<span>Extend: ' + str(job.metadata.get("extend_pixels")) + 'px</span>' if job.metadata.get("extend_pixels") else ''}
            </div>
        </div>
    '''

    return HTMLResponse(content=html)


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str, source: Optional[str] = Query(None)):
    """Cancel a running or pending job"""
    from fastapi.responses import HTMLResponse
    from ..services import JobStatus as ServiceJobStatus

    job = await (await _db()).get_job(job_id)
    if not job:
        return HTMLResponse(content='<div class="error-message">Job not found</div>', status_code=404)

    # Only cancel jobs that are still active
    if job.status in (ServiceJobStatus.COMPLETED, ServiceJobStatus.FAILED, ServiceJobStatus.CANCELLED):
        return HTMLResponse(content='<div class="error-message">Job already finished</div>')

    # Try to cancel on the external generator
    if job.external_job_id:
        try:
            await local_generator.cancel_job(job.external_job_id)
        except Exception as e:
            logger.warning(f"Failed to cancel external job {job.external_job_id}: {e}")

    # Mark as cancelled in our job manager
    await (await _db()).update_job(job_id, status=ServiceJobStatus.CANCELLED, error="Cancelled by user")

    # Return panel-formatted card for the jobs page
    if source == "panel":
        escaped_prompt = html_module.escape(job.original_prompt or "")
        model_badge = f'<span class="model-badge">{html_module.escape(job.metadata.get("model", ""))}</span>' if job.metadata.get("model") else ""
        seed_html = f'<span>Seed: {job.seed}</span>' if job.seed else ""
        prompt_html = ""
        if job.original_prompt:
            summary = html_module.escape(job.original_prompt[:100])
            if len(job.original_prompt) > 100:
                summary += "..."
            prompt_html = f'''
                <details class="job-prompt-details">
                    <summary class="job-prompt-summary">{summary}</summary>
                    <p class="job-prompt-text">{escaped_prompt}</p>
                </details>
            '''
        html = f'''
            <div class="job-card status-cancelled">
                <div class="job-card-header">
                    <span class="job-id">{job.id[-8:]}</span>
                    <span class="status-badge status-cancelled">cancelled</span>
                    <span class="job-generator">{job.generator.value.upper()}</span>
                </div>
                {prompt_html}
                <div class="job-details">
                    {model_badge}
                    <span>{job.width}x{job.height}</span>
                    <span>{job.num_outputs} image{"s" if job.num_outputs != 1 else ""}</span>
                    {seed_html}
                    <span>{job.created_at.strftime('%Y-%m-%d %H:%M:%S')}</span>
                </div>
                <div class="job-error">Cancelled by user</div>
            </div>
        '''
        return HTMLResponse(content=html)

    # Return inline status card for the generation page
    html = f'''
        <div class="job-status-card status-cancelled">
            <div class="job-header">
                <span class="job-id">Job: {job.id[-8:]}</span>
                <span class="status-badge status-cancelled">cancelled</span>
            </div>
            <div class="job-progress" style="background: rgba(156, 163, 175, 0.08); border-color: rgba(156, 163, 175, 0.2);">
                <div class="progress-header" style="color: #9ca3af;">
                    <span class="step-icon">&#10005;</span>
                    <span class="progress-stage" style="color: #9ca3af;">Job Cancelled</span>
                </div>
                <div class="progress-details">
                    Cancelled by user
                </div>
            </div>
            <div class="job-meta">
                <span>Size: {job.width}x{job.height}</span>
                <span>Images: {job.num_outputs}</span>
            </div>
        </div>
    '''
    return HTMLResponse(content=html)


@router.post("/jobs/{job_id}/restart")
async def restart_job(job_id: str, source: Optional[str] = Query(None)):
    """Restart a failed or cancelled job by creating a new job with the same parameters."""
    from fastapi.responses import HTMLResponse
    from ..services import JobStatus as ServiceJobStatus, CreateJobRequest, GeneratorType
    import time

    job = await (await _db()).get_job(job_id)
    if not job:
        return HTMLResponse(content='<div class="error-message">Job not found</div>', status_code=404)

    if job.status not in (ServiceJobStatus.FAILED, ServiceJobStatus.CANCELLED):
        return HTMLResponse(content='<div class="error-message">Only failed or cancelled jobs can be restarted</div>')

    job_type = job.metadata.get("type")  # None = text2img, "img2img", "inpaint", "outpaint"
    model = job.metadata.get("model", "z-image-turbo")

    # For image-based types, read persisted source images from disk
    source_image_data = None
    if job_type == "img2img":
        disk_path = job.metadata.get("source_image_disk_path")
        if not disk_path or not Path(disk_path).exists():
            return HTMLResponse(content='<div class="error-message">Source image no longer available — cannot restart this job</div>')
        source_image_data = Path(disk_path).read_bytes()

    # Build metadata for the new job, preserving key fields and adding restart provenance
    new_metadata = {"model": model, "restarted_from": job_id}
    if job_type:
        new_metadata["type"] = job_type
    if job.metadata.get("strength") is not None:
        new_metadata["strength"] = job.metadata["strength"]
    if job.metadata.get("guidance_scale") is not None:
        new_metadata["guidance_scale"] = job.metadata["guidance_scale"]
    # Copy disk path so the new job can also be restarted if it fails
    if job.metadata.get("source_image_disk_path"):
        new_metadata["source_image_disk_path"] = job.metadata["source_image_disk_path"]
    if job.metadata.get("negative_prompt"):
        new_metadata["negative_prompt"] = job.metadata["negative_prompt"]

    # Create a new job with the same parameters
    new_job_request = CreateJobRequest(
        prompt=job.original_prompt or "",
        width=job.width,
        height=job.height,
        seed=job.seed,
        num_outputs=job.num_outputs,
        aspect_ratio=job.aspect_ratio,
        generator=job.generator,
        source_image_path=job.source_image_path,
        img2img_strength=job.img2img_strength,
        metadata=new_metadata,
    )
    new_job = await (await _db()).create_job(new_job_request)
    logger.info(f"Restarting job {job_id} as new job {new_job.id} (type={job_type}, model={model})")

    # Trigger immediate LLM unload
    llm_enhancer.trigger_immediate_unload()

    # Queue the appropriate generation task - all restart jobs go to local queue (M4)
    await (await _db()).update_job(new_job.id, status=ServiceJobStatus.QUEUED)
    logger.info(f"Queueing restart job {new_job.id} (type={job_type}) on LOCAL queue")

    if job_type is None:
        # text2img - route to correct generator based on model
        if "base" in model.lower():
            # Z-Image Base: supports CFG and negative prompts, 28+ steps
            negative_prompt = new_metadata.get("negative_prompt")
            steps = new_metadata.get("steps", 28)
            guidance_scale = new_metadata.get("guidance_scale", 4.0)
            await get_local_generation_queue().put(GenerationTask(
                job_id=new_job.id,
                task_fn=run_zimage_base_task,
                kwargs=dict(
                    job_id=new_job.id, prompt=new_job.original_prompt, width=new_job.width, height=new_job.height,
                    seed=new_job.seed, num_outputs=new_job.num_outputs, filename=None,
                    negative_prompt=negative_prompt, steps=steps, guidance_scale=guidance_scale
                )
            ))
        else:
            # Z-Image Turbo (default): fast generation
            await get_local_generation_queue().put(GenerationTask(
                job_id=new_job.id,
                task_fn=run_local_txt2img_task,
                kwargs=dict(
                    job_id=new_job.id, prompt=new_job.original_prompt, width=new_job.width, height=new_job.height,
                    seed=new_job.seed, num_outputs=new_job.num_outputs, filename=None
                )
            ))
    elif job_type == "img2img":
        strength = job.metadata.get("strength", 0.75)
        guidance_scale = job.metadata.get("guidance_scale")
        if "base" in model.lower():
            negative_prompt = new_metadata.get("negative_prompt")
            await get_local_generation_queue().put(GenerationTask(
                job_id=new_job.id,
                task_fn=run_img2img_base_task,
                kwargs=dict(
                    job_id=new_job.id, prompt=new_job.original_prompt, image_data=source_image_data,
                    width=new_job.width, height=new_job.height, seed=new_job.seed,
                    num_outputs=new_job.num_outputs, strength=strength,
                    negative_prompt=negative_prompt, steps=new_metadata.get("steps", 28),
                    guidance_scale=guidance_scale if guidance_scale else 4.0, filename=None
                )
            ))
        else:
            await get_local_generation_queue().put(GenerationTask(
                job_id=new_job.id,
                task_fn=run_local_img2img_task,
                kwargs=dict(job_id=new_job.id, prompt=new_job.original_prompt, image_data=source_image_data, width=new_job.width, height=new_job.height, seed=new_job.seed, num_outputs=new_job.num_outputs, strength=strength, guidance_scale=guidance_scale, filename=None)
            ))

    start_time = int(time.time())

    # Return HTML based on source context
    if source == "panel":
        # Jobs list page: return a job-card div with polling
        html = f'''
            <div class="job-card status-queued"
                 hx-get="/api/jobs/{new_job.id}"
                 hx-trigger="every 1s"
                 hx-swap="outerHTML">
                <div class="job-card-header">
                    <span class="job-id">{new_job.id[-8:]}</span>
                    <span class="status-badge status-queued">queued</span>
                    <span class="job-generator">{new_job.generator.value.upper()}</span>
                    <button class="cancel-btn"
                            hx-post="/api/jobs/{new_job.id}/cancel?source=panel"
                            hx-target="closest .job-card"
                            hx-swap="outerHTML"
                            hx-confirm="Cancel this job?"
                            onclick="event.stopPropagation()">
                        Cancel
                    </button>
                </div>
                <div class="job-details">
                    <span class="model-badge">{html_module.escape(model)}</span>
                    {'<span class="type-badge">' + html_module.escape(job_type) + '</span>' if job_type else ''}
                    <span>{new_job.width}x{new_job.height}</span>
                    <span>{new_job.num_outputs} image{"s" if new_job.num_outputs != 1 else ""}</span>
                    <span>Restarted from {job_id[-8:]}</span>
                </div>
            </div>
        '''
        return HTMLResponse(content=html)

    # Inline status card (generation page)
    html = f'''
        <div class="job-status-card"
             hx-get="/api/jobs/{new_job.id}"
             hx-trigger="every 1s"
             hx-swap="outerHTML"
             data-start-time="{start_time}">
            <div class="job-header">
                <span class="job-id">Job: {new_job.id[-8:]}</span>
                <span class="status-badge status-pending">restarting</span>
            </div>
            <div class="job-progress">
                <div class="progress-header">
                    <span class="spinner"></span>
                    <span class="progress-stage">Restarting Generation</span>
                </div>
                <div class="progress-steps">
                    <div class="progress-step active">
                        <span class="step-icon spinner"></span>
                        <span>Re-queuing job (from {job_id[-8:]})...</span>
                    </div>
                </div>
            </div>
            <div class="job-meta">
                <span class="model-badge">{model}</span>
                {'<span class="type-badge">' + html_module.escape(job_type) + '</span>' if job_type else ''}
                <span>Size: {new_job.width}x{new_job.height}</span>
                <span>Images: {new_job.num_outputs}</span>
            </div>
        </div>
    '''
    return HTMLResponse(content=html)


@router.get("/jobs/{job_id}/settings")
async def get_job_settings(job_id: str):
    """Get job settings for reuse"""
    job = await (await _db()).get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    return {
        "prompt": job.original_prompt,
        "aspect_ratio": job.aspect_ratio,
        "seed": job.seed,
        "num_outputs": job.num_outputs,
        "width": job.width,
        "height": job.height,
        "target_device": "local_m4" if job.generator.value == "local" else "remote_m2",
        "model": job.metadata.get("model", "z-image-turbo"),
        "enhanced_prompt": job.enhanced_prompt,
        "enhancement_mode": job.metadata.get("enhancement_mode"),
        "enhance_provider": job.metadata.get("enhance_provider"),
    }


@router.post("/post-process")
async def apply_post_processing(request: Request):
    """Apply post-processing effects to an image"""
    from fastapi.responses import JSONResponse
    from ..services import get_post_processor, PostProcessConfig
    from PIL import Image as PILImage
    from pathlib import Path
    import time

    try:
        body = await request.json()
        image_path = body.get("image_path", "")
        config_data = body.get("config", {})
        preview = body.get("preview", False)

        logger.info(f"Post-process request: image_path={image_path}, preview={preview}")
        logger.info(f"Post-process config: {config_data}")

        # The image_path from the frontend is a URL like /outputs/web_jobs/uuid/file.png
        # Convert to filesystem path
        if image_path.startswith("/outputs/"):
            fs_path = Path("/outputs") / image_path[len("/outputs/"):]
        else:
            logger.error(f"Invalid image path (does not start with /outputs/): {image_path}")
            return JSONResponse({"error": f"Invalid image path: {image_path}"}, status_code=400)

        logger.info(f"Post-process: fs_path={fs_path}, exists={fs_path.exists()}")

        if not fs_path.exists():
            return JSONResponse({"error": f"Image not found at {fs_path}"}, status_code=404)

        # Build PostProcessConfig
        config = PostProcessConfig.from_dict(config_data)

        if not config.has_any_effect:
            return JSONResponse({"result_path": image_path})

        # Load and process the image
        img = PILImage.open(fs_path).convert("RGB")
        processor = get_post_processor()
        result = processor.apply(img, config, preview=preview)

        # Save result alongside original
        timestamp = int(time.time())
        if preview:
            result_filename = f"{fs_path.stem}_preview.jpg"
            result_path = fs_path.parent / result_filename
            result.save(result_path, "JPEG", quality=85)
        else:
            result_filename = f"{fs_path.stem}_pp_{timestamp}.png"
            result_path = fs_path.parent / result_filename
            result.save(result_path, "PNG")

        # Convert back to URL path
        result_url = "/outputs/" + str(result_path.relative_to(Path("/outputs")))

        return JSONResponse({"result_path": result_url})

    except Exception as e:
        logger.exception(f"Post-processing error: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)


@router.post("/gallery/ratings")
async def update_gallery_ratings(request: Request):
    """Update image and/or prompt ratings metadata."""
    def _parse_rating(value):
        if value is None:
            return None
        try:
            rating_val = int(value)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="Rating must be an integer")
        if rating_val < 0 or rating_val > 5:
            raise HTTPException(status_code=400, detail="Rating must be between 0 and 5")
        return rating_val

    def _parse_bool(value):
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            if value.lower() in ("true", "1", "yes"):
                return True
            if value.lower() in ("false", "0", "no"):
                return False
        raise HTTPException(status_code=400, detail="Boolean value required")

    body = await request.json()
    image_path = body.get("image_path")
    prompt_hash = body.get("prompt_hash")
    prompt_text = body.get("prompt")

    if not prompt_hash and prompt_text:
        prompt_hash = hash_prompt(prompt_text)

    image_rating = _parse_rating(body.get("image_rating"))
    prompt_rating = _parse_rating(body.get("prompt_rating"))
    favorite = _parse_bool(body.get("favorite"))
    retry = _parse_bool(body.get("retry"))
    tags = body.get("tags")
    notes = body.get("notes")

    if not image_path and not prompt_hash:
        raise HTTPException(status_code=400, detail="image_path or prompt_hash required")

    # Validate image path if provided
    if image_path:
        if not image_path.startswith("/outputs/web_jobs/"):
            raise HTTPException(status_code=400, detail="Invalid image path")

        fs_path = Path("/outputs") / image_path[len("/outputs/"):]
        resolved = fs_path.resolve()
        outputs_root = Path("/outputs/web_jobs").resolve()
        if not str(resolved).startswith(str(outputs_root)):
            raise HTTPException(status_code=403, detail="Path traversal not allowed")

    image_entry = None
    prompt_entry = None

    if image_path:
        image_entry = await (await _db()).set_image_rating(
            image_path,
            image_rating=image_rating,
            favorite=favorite,
            retry=retry,
            tags=tags if isinstance(tags, list) else None,
            notes=notes,
        )

    if prompt_hash:
        prompt_entry = await (await _db()).set_prompt_rating(
            prompt_hash,
            prompt_rating=prompt_rating,
            tags=tags if isinstance(tags, list) else None,
            notes=notes,
            prompt_text=prompt_text,
        )

    return JSONResponse({
        "status": "ok",
        "image": image_entry,
        "prompt": prompt_entry,
    })


@router.delete("/gallery/image")
async def delete_gallery_image(request: Request):
    """Delete a generated image and its associated metadata files."""
    from fastapi.responses import JSONResponse
    from pathlib import Path

    try:
        body = await request.json()
        image_path = body.get("image_path", "")

        if not image_path:
            return JSONResponse({"error": "No image_path provided"}, status_code=400)

        # Convert web path to filesystem path
        if not image_path.startswith("/outputs/web_jobs/"):
            return JSONResponse({"error": "Invalid image path"}, status_code=400)

        fs_path = Path("/outputs") / image_path[len("/outputs/"):]

        # Security: resolve and verify the path stays inside outputs
        resolved = fs_path.resolve()
        outputs_root = Path("/outputs/web_jobs").resolve()
        if not str(resolved).startswith(str(outputs_root)):
            return JSONResponse({"error": "Path traversal not allowed"}, status_code=403)

        if not fs_path.exists():
            return JSONResponse({"error": "Image not found"}, status_code=404)

        # Delete the image and associated files
        deleted_files = []
        job_dir = fs_path.parent

        # Delete the image itself
        fs_path.unlink()
        deleted_files.append(fs_path.name)

        # Delete associated metadata .txt file
        txt_file = fs_path.with_suffix('.txt')
        if txt_file.exists():
            txt_file.unlink()
            deleted_files.append(txt_file.name)

        # Delete associated mask file (for inpaint jobs)
        mask_file = fs_path.with_suffix('.mask.png')
        if mask_file.exists():
            mask_file.unlink()
            deleted_files.append(mask_file.name)

        # Delete post-processed variants (e.g., _pp_*, _preview.*)
        stem = fs_path.stem
        for related in job_dir.glob(f"{stem}_*"):
            related.unlink()
            deleted_files.append(related.name)

        # Remove job directory if empty
        dir_removed = False
        if job_dir.exists() and not any(job_dir.iterdir()):
            job_dir.rmdir()
            dir_removed = True

        logger.info(f"Deleted gallery image: {image_path} ({len(deleted_files)} files, dir_removed={dir_removed})")

        return JSONResponse({
            "status": "deleted",
            "deleted_files": deleted_files,
            "dir_removed": dir_removed,
        })

    except Exception as e:
        logger.exception(f"Gallery delete error: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)


@router.post("/enhance-prompt")
async def enhance_prompt(
    prompt: str = Form(...),
    llm_provider: str = Form("qwen"),
    enhancement_mode: str = Form("general"),
    image: Optional[UploadFile] = File(None),
):
    """Enhance a prompt using LLM with optional mode. Accepts optional image for vision-based transform enhancement."""
    try:
        image_data = None
        if image is not None:
            image_data = await image.read()
            if len(image_data) == 0:
                image_data = None
            else:
                logger.info(f"Enhance-prompt received image: {len(image_data)} bytes, mode={enhancement_mode}")
        else:
            logger.info(f"Enhance-prompt: no image attached, mode={enhancement_mode}")

        enhanced = await llm_enhancer.enhance_prompt(
            prompt=prompt,
            provider=llm_provider,
            mode=enhancement_mode,
            image_data=image_data,
        )

        # Return HTML partial for HTMX
        from fastapi.responses import HTMLResponse
        import html

        escaped_for_html = html.escape(enhanced)

        return HTMLResponse(content=f'''
            <div class="enhanced-result">
                <div class="enhanced-header">
                    <span class="enhanced-label">Enhanced Prompt</span>
                    <span class="char-count">{len(enhanced)} characters</span>
                </div>
                <div class="enhanced-text" id="enhanced-text">{escaped_for_html}</div>
                <button type="button" class="btn btn-secondary" onclick="useEnhancedPrompt(document.getElementById('enhanced-text').textContent)">
                    Use This Prompt
                </button>
            </div>
        ''')
    except Exception as e:
        logger.exception("Prompt enhancement failed")
        from fastapi.responses import HTMLResponse
        return HTMLResponse(
            content=f'<div class="error-message">Enhancement failed: {str(e)}</div>',
            status_code=200  # Return 200 so HTMX displays it
        )


@router.post("/modify-prompt")
async def modify_prompt(
    prompt: str = Form(...),
    instruction: str = Form(...),
    llm_provider: str = Form("qwen"),
):
    """Modify a prompt according to a custom instruction without enhancing it."""
    try:
        modified = await llm_enhancer.modify_prompt(
            prompt=prompt,
            instruction=instruction,
            provider=llm_provider,
        )

        # Return HTML partial for HTMX (same format as enhance)
        from fastapi.responses import HTMLResponse
        import html

        escaped_for_html = html.escape(modified)

        return HTMLResponse(content=f'''
            <div class="enhanced-result">
                <div class="enhanced-header">
                    <span class="enhanced-label" style="color: var(--color-primary);">Modified Prompt</span>
                    <span class="char-count">{len(modified)} characters</span>
                </div>
                <div class="enhanced-text" id="enhanced-text">{escaped_for_html}</div>
                <button type="button" class="btn btn-secondary" onclick="useEnhancedPrompt(document.getElementById('enhanced-text').textContent)">
                    Use This Prompt
                </button>
            </div>
        ''')
    except Exception as e:
        logger.exception("Prompt modification failed")
        from fastapi.responses import HTMLResponse
        return HTMLResponse(
            content=f'<div class="error-message">Modification failed: {str(e)}</div>',
            status_code=200
        )


@router.get("/aspect-ratios/{target}")
async def get_aspect_ratios(target: str):
    """Get available aspect ratios for a target device"""
    if target == "local":
        return {"ratios": settings.M4_ASPECT_RATIOS}
    elif target == "remote":
        return {"ratios": settings.M2_ASPECT_RATIOS}
    else:
        raise HTTPException(status_code=400, detail="Invalid target. Use 'local' or 'remote'")


@router.get("/batch/{batch_id}")
async def get_batch_status(batch_id: str):
    """Get status of all jobs in a batch"""
    jobs = await (await _db()).list_jobs_by_batch(batch_id)

    if not jobs:
        raise HTTPException(status_code=404, detail="Batch not found")

    return {
        "batch_id": batch_id,
        "jobs": [job.to_dict() for job in jobs],
        "total": len(jobs),
        "completed": sum(1 for j in jobs if j.status.value == "completed"),
        "failed": sum(1 for j in jobs if j.status.value == "failed"),
    }


# ── Advanced / System Controls ────────────────────────────────────────────


@router.get("/advanced/status")
async def advanced_status():
    """Get status of all loaded models (MPS pipelines + LMStudio LLM)."""
    import httpx

    # MPS service health
    mps_status = {"available": False}
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"{local_generator.base_url}/health", timeout=5.0)
            if resp.status_code == 200:
                mps_status = resp.json()
                mps_status["available"] = True
    except Exception as e:
        mps_status["error"] = str(e)

    # LMStudio status
    llm_status = await llm_enhancer.get_llm_status()

    return {
        "mps": mps_status,
        "llm": llm_status,
    }


@router.post("/advanced/unload-mps")
async def unload_mps_pipelines():
    """Unload all image generation pipelines from the MPS service."""
    import httpx
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(f"{local_generator.base_url}/unload", timeout=30.0)
            data = resp.json()
            if resp.status_code == 409:
                return JSONResponse(content=data, status_code=409)
            return data
    except httpx.ConnectError:
        raise HTTPException(status_code=502, detail="Cannot connect to MPS service")
    except Exception as e:
        logger.warning(f"Failed to unload MPS pipelines: {type(e).__name__}: {e}")
        raise HTTPException(status_code=502, detail=f"MPS service error: {type(e).__name__}: {e}")


@router.post("/advanced/unload-llm")
async def unload_llm_model():
    """Force-unload the LLM model from LMStudio."""
    result = await llm_enhancer.force_unload_llm()
    return result


@router.post("/advanced/unload-all")
async def unload_all_models():
    """Unload both MPS pipelines and the LLM model."""
    import httpx

    results = {}

    # Unload MPS
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(f"{local_generator.base_url}/unload", timeout=30.0)
            results["mps"] = resp.json()
    except Exception as e:
        results["mps"] = {"status": "error", "error": str(e)}

    # Unload LLM
    results["llm"] = await llm_enhancer.force_unload_llm()

    return results


# ── Runtime Settings ─────────────────────────────────────────────────


@router.get("/settings")
async def get_settings():
    """Return current runtime settings."""
    rs = get_runtime_settings()
    return rs.get_all()


@router.put("/settings")
async def update_settings(request: Request):
    """Update runtime settings and persist to disk."""
    body = await request.json()
    rs = get_runtime_settings()

    lmstudio_url = body.get("lmstudio_url")
    if lmstudio_url is not None:
        # Normalize: ensure it has a scheme
        lmstudio_url = lmstudio_url.strip()
        if lmstudio_url and not lmstudio_url.startswith("http"):
            lmstudio_url = f"http://{lmstudio_url}"
        rs.update(lmstudio_url=lmstudio_url)

    return {"status": "saved", "settings": rs.get_all()}


@router.post("/settings/test-lmstudio")
async def test_lmstudio_connection(request: Request):
    """Test connectivity to LM Studio at a given URL."""
    import lmstudio as lms
    from urllib.parse import urlparse

    body = await request.json()
    url = body.get("url", "").strip()

    if not url:
        return JSONResponse(
            {"status": "error", "message": "No URL provided"},
            status_code=400,
        )

    # Normalize URL to host:port for the SDK
    if not url.startswith("http"):
        url = f"http://{url}"
    parsed = urlparse(url)
    host = parsed.hostname or url.replace("http://", "").replace("https://", "")
    port = parsed.port or 1234
    api_host = f"{host}:{port}"

    def _test_connection():
        try:
            client = lms.Client(api_host=api_host)
            loaded = client.list_loaded_models()
            return {
                "status": "ok",
                "message": f"Connected to LM Studio at {api_host}",
                "loaded_models": [str(m) for m in loaded],
                "model_count": len(loaded),
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"Cannot connect to LM Studio at {api_host}: {e}",
            }

    import asyncio
    result = await asyncio.to_thread(_test_connection)
    status_code = 200 if result["status"] == "ok" else 502
    return JSONResponse(result, status_code=status_code)


# ── Device Management ────────────────────────────────────────────────


@router.get("/settings/devices")
async def list_devices():
    """List all configured image generation devices."""
    rs = get_runtime_settings()
    return {"devices": rs.get_devices()}


@router.post("/settings/devices")
async def add_device(request: Request):
    """Add a new image generation device."""
    rs = get_runtime_settings()
    body = await request.json()

    try:
        device = rs.add_device(body)
        return {"status": "created", "device": device}
    except ValueError as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=400)


@router.put("/settings/devices/{device_id}")
async def update_device(device_id: str, request: Request):
    """Update an existing device."""
    rs = get_runtime_settings()
    body = await request.json()

    try:
        device = rs.update_device(device_id, body)
        if device:
            return {"status": "updated", "device": device}
        return JSONResponse({"status": "error", "message": "Device not found"}, status_code=404)
    except ValueError as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=400)


@router.delete("/settings/devices/{device_id}")
async def remove_device(device_id: str):
    """Remove a device."""
    rs = get_runtime_settings()
    if rs.remove_device(device_id):
        return {"status": "deleted"}
    return JSONResponse({"status": "error", "message": "Device not found"}, status_code=404)


@router.post("/settings/devices/{device_id}/test")
async def test_device_connection(device_id: str):
    """Test connectivity to a configured HTTP device."""
    import httpx

    rs = get_runtime_settings()
    device = rs.get_device(device_id)

    if not device:
        return JSONResponse({"status": "error", "message": "Device not found"}, status_code=404)

    device_type = device.get("type")
    hostname = device.get("hostname", "")

    if device_type == "http":
        # Test HTTP API connectivity
        port = device.get("port", 8056)
        url = f"http://{hostname}:{port}/health"

        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(url, timeout=5.0)
                if resp.status_code == 200:
                    data = resp.json()
                    return {
                        "status": "ok",
                        "message": f"Connected to {hostname}:{port}",
                        "details": data,
                    }
                return {
                    "status": "error",
                    "message": f"Server returned status {resp.status_code}",
                }
        except httpx.ConnectError:
            return JSONResponse({
                "status": "error",
                "message": f"Cannot connect to {hostname}:{port}",
            }, status_code=502)
        except Exception as e:
            return JSONResponse({
                "status": "error",
                "message": f"Connection failed: {e}",
            }, status_code=502)

    return JSONResponse({
        "status": "error",
        "message": f"Unknown device type: {device_type}",
    }, status_code=400)


# ── Device Service Control (via Control Agent) ──────────────────────

@router.get("/devices/{device_id}/service/status")
async def get_device_service_status(device_id: str):
    """Get the service status from a device's control agent."""
    import httpx

    rs = get_runtime_settings()
    device = rs.get_device(device_id)

    if not device:
        return JSONResponse({"status": "error", "message": "Device not found"}, status_code=404)

    if device.get("type") != "http":
        return JSONResponse({
            "status": "error",
            "message": "Service control is only available for HTTP devices"
        }, status_code=400)

    hostname = device.get("hostname", "")
    control_port = device.get("control_port", 8421)
    control_url = f"http://{hostname}:{control_port}/status"

    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(control_url, timeout=5.0)
            if resp.status_code == 200:
                return resp.json()
            return JSONResponse({
                "status": "error",
                "message": f"Control agent returned status {resp.status_code}",
            }, status_code=502)
    except httpx.ConnectError:
        return JSONResponse({
            "status": "error",
            "message": f"Control agent not reachable at {hostname}:{control_port}",
            "control_agent": "unreachable",
            "generator": {"running": "unknown"}
        }, status_code=502)
    except Exception as e:
        return JSONResponse({
            "status": "error",
            "message": f"Failed to contact control agent: {e}",
        }, status_code=502)


@router.post("/devices/{device_id}/service/start")
async def start_device_service(device_id: str):
    """Start the generator service on a remote device via control agent."""
    import httpx

    rs = get_runtime_settings()
    device = rs.get_device(device_id)

    if not device:
        return JSONResponse({"status": "error", "message": "Device not found"}, status_code=404)

    if device.get("type") != "http":
        return JSONResponse({
            "status": "error",
            "message": "Service control is only available for HTTP devices"
        }, status_code=400)

    hostname = device.get("hostname", "")
    control_port = device.get("control_port", 8421)
    control_url = f"http://{hostname}:{control_port}/start"
    device_name = device.get("name", device_id)

    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(control_url, timeout=30.0)  # Longer timeout for startup
            if resp.status_code == 200:
                data = resp.json()
                logger.info(f"Started generator service on {device_name}: {data}")
                return data
            return JSONResponse({
                "status": "error",
                "message": f"Control agent returned status {resp.status_code}",
            }, status_code=502)
    except httpx.ConnectError:
        return JSONResponse({
            "status": "error",
            "message": f"Control agent not reachable at {hostname}:{control_port}. Is the control agent running?",
        }, status_code=502)
    except Exception as e:
        return JSONResponse({
            "status": "error",
            "message": f"Failed to start service: {e}",
        }, status_code=502)


@router.post("/devices/{device_id}/service/stop")
async def stop_device_service(device_id: str):
    """Stop the generator service on a remote device via control agent."""
    import httpx

    rs = get_runtime_settings()
    device = rs.get_device(device_id)

    if not device:
        return JSONResponse({"status": "error", "message": "Device not found"}, status_code=404)

    if device.get("type") != "http":
        return JSONResponse({
            "status": "error",
            "message": "Service control is only available for HTTP devices"
        }, status_code=400)

    hostname = device.get("hostname", "")
    control_port = device.get("control_port", 8421)
    control_url = f"http://{hostname}:{control_port}/stop"
    device_name = device.get("name", device_id)

    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(control_url, timeout=10.0)
            if resp.status_code == 200:
                data = resp.json()
                logger.info(f"Stopped generator service on {device_name}: {data}")
                return data
            return JSONResponse({
                "status": "error",
                "message": f"Control agent returned status {resp.status_code}",
            }, status_code=502)
    except httpx.ConnectError:
        return JSONResponse({
            "status": "error",
            "message": f"Control agent not reachable at {hostname}:{control_port}",
        }, status_code=502)
    except Exception as e:
        return JSONResponse({
            "status": "error",
            "message": f"Failed to stop service: {e}",
        }, status_code=502)


@router.post("/devices/{device_id}/service/restart")
async def restart_device_service(device_id: str):
    """Restart the generator service on a remote device via control agent."""
    import httpx

    rs = get_runtime_settings()
    device = rs.get_device(device_id)

    if not device:
        return JSONResponse({"status": "error", "message": "Device not found"}, status_code=404)

    if device.get("type") != "http":
        return JSONResponse({
            "status": "error",
            "message": "Service control is only available for HTTP devices"
        }, status_code=400)

    hostname = device.get("hostname", "")
    control_port = device.get("control_port", 8421)
    control_url = f"http://{hostname}:{control_port}/restart"
    device_name = device.get("name", device_id)

    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(control_url, timeout=30.0)  # Longer timeout for restart
            if resp.status_code == 200:
                data = resp.json()
                logger.info(f"Restarted generator service on {device_name}: {data}")
                return data
            return JSONResponse({
                "status": "error",
                "message": f"Control agent returned status {resp.status_code}",
            }, status_code=502)
    except httpx.ConnectError:
        return JSONResponse({
            "status": "error",
            "message": f"Control agent not reachable at {hostname}:{control_port}",
        }, status_code=502)
    except Exception as e:
        return JSONResponse({
            "status": "error",
            "message": f"Failed to restart service: {e}",
        }, status_code=502)


# ── Gallery Images JSON (for editor filmstrip) ──────────────────────

@router.get("/gallery/images")
async def gallery_images_api():
    """Return gallery images as JSON for the editor filmstrip."""
    db = await _db()
    images, _, _ = await db.gallery_query(limit=100, offset=0, sort="newest")
    # Convert datetime to ISO string for JSON serialisation
    result = []
    for img in images:
        created = img.get("created")
        result.append({
            "path": img["path"],
            "filename": img["filename"],
            "job_id": img["job_id"],
            "prompt": img.get("prompt", ""),
            "seed": img.get("seed"),
            "size": img.get("size", ""),
            "model": img.get("model"),
            "type": img.get("type"),
            "created": created.isoformat() if hasattr(created, "isoformat") else created,
        })
    return result


@router.post("/gallery/scan")
async def scan_for_new_images():
    """Trigger a filesystem scan for externally-generated images."""
    db = await _db()
    count = await db.scan_new_images(max_age_hours=168)  # 7 days
    return {"indexed": count, "message": f"Found and indexed {count} new images"}


@router.get("/stats")
async def generation_stats():
    """Get comprehensive generation statistics."""
    db = await _db()
    return await db.get_generation_stats()


@router.get("/prompts/search")
async def search_prompts(q: str = "", limit: int = 20):
    """Search prompts using full-text search."""
    if not q.strip():
        return {"results": []}
    db = await _db()
    results = await db.search_prompts(q.strip(), limit=min(limit, 50))
    return {"results": results}


@router.post("/upscale")
async def upscale_uploaded_image(
    image: UploadFile = File(...),
    scale: float = Form(2.0),
):
    """
    Upscale an UPLOADED image via the local engine's Real-ESRGAN /upscale endpoint.

    Accepts the image bytes directly, so any image — including ones not produced
    by this server — can be upscaled. The bytes are forwarded to the local MPS
    upscaler, and the returned PNG is written under /outputs so it is web-servable
    just like a generation result.

    Returns JSON: {status, web_path, scale, original_size, upscaled_size}.
    """
    if scale < 1.5 or scale > 4.0:
        return JSONResponse({"error": "scale must be between 1.5 and 4.0"}, status_code=400)

    image_bytes = await image.read()
    if not image_bytes:
        return JSONResponse({"error": "empty image upload"}, status_code=400)

    # Forward to the local engine's Real-ESRGAN /upscale. The engine returns the
    # upscaled PNG bytes directly.
    upscale_url = f"{settings.LOCAL_GENERATOR_URL}/upscale"
    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            resp = await client.post(
                upscale_url,
                files={"image": ("input.png", image_bytes, "image/png")},
                data={"scale": str(scale)},
            )
            resp.raise_for_status()
    except httpx.HTTPStatusError as e:
        try:
            detail = e.response.json().get("error", e.response.text)
        except Exception:
            detail = e.response.text
        return JSONResponse(
            {"error": f"Upscale failed ({e.response.status_code}): {detail}"},
            status_code=502,
        )
    except httpx.HTTPError as e:
        return JSONResponse(
            {"error": f"Cannot reach upscaler at {upscale_url}: {e}"}, status_code=502
        )

    out_bytes = resp.content
    # PNG magic guard: makes a non-image response an explicit failure rather than
    # a corrupt file.
    if not out_bytes or out_bytes[:4] != b"\x89PNG":
        return JSONResponse(
            {"error": "Upscaler did not return PNG bytes."},
            status_code=502,
        )

    from datetime import datetime
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_dir = Path("/outputs/upscaled")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = f"upscaled_{ts}.png"
    (out_dir / out_name).write_bytes(out_bytes)

    return JSONResponse({
        "status": "completed",
        "web_path": f"/outputs/upscaled/{out_name}",
        "scale": scale,
        "original_size": resp.headers.get("X-Original-Size"),
        "upscaled_size": resp.headers.get("X-Upscaled-Size"),
    })
