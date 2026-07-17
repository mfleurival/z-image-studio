"""
Z-Image Web - FastAPI Application Entry Point

A web interface for AI image generation using local and remote backends.
"""

import os
import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.models import HealthResponse, AspectRatiosResponse, AspectRatioInfo

# Configure logging
logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan manager.
    Handles startup and shutdown events.
    """
    # Startup
    logger.info("=" * 60)
    logger.info(f"Starting {settings.APP_NAME}")
    logger.info("=" * 60)
    logger.info("Configuration:")
    logger.info(f"  - LMStudio API Base: {settings.LMSTUDIO_API_BASE}")
    logger.info(f"  - Local Generator URL: {settings.LOCAL_GENERATOR_URL}")
    logger.info(f"  - Output Directory: {settings.OUTPUT_DIR}")
    logger.info(f"  - Gemini API Key: {'configured' if settings.GEMINI_API_KEY else 'not set'}")
    logger.info(f"  - Debug Mode: {settings.DEBUG}")
    logger.info("=" * 60)

    # Log available aspect ratios
    logger.info("Available aspect ratios:")
    logger.info(f"  - M4: {list(settings.aspect_ratios_m4.keys())}")
    logger.info(f"  - M2: {list(settings.aspect_ratios_m2.keys())}")

    # Initialize SQLite database
    from app.services.database import get_database
    db = await get_database()
    logger.info("SQLite database initialized")

    # Mark orphaned jobs from previous run
    await db.mark_orphaned_jobs()

    # Re-queue any jobs that were interrupted by a restart
    from app.services.job_manager import JobStatus as ServiceJobStatus, GeneratorType
    from app.routers.api import local_generation_worker, remote_http_generation_worker
    from app.services import (
        get_local_generation_queue, get_remote_http_generation_queue, GenerationTask,
        run_local_txt2img_task, run_zimage_base_task, run_remote_http_task,
    )

    interrupted_jobs = await db.list_jobs(limit=100, status=ServiceJobStatus.PROCESSING)
    interrupted_jobs += await db.list_jobs(limit=100, status=ServiceJobStatus.QUEUED)

    if interrupted_jobs:
        logger.info(f"Found {len(interrupted_jobs)} interrupted jobs to re-queue")
        local_queue = get_local_generation_queue()
        remote_queue = get_remote_http_generation_queue()

        for job in interrupted_jobs:
            # Reset status to QUEUED
            await db.update_job(job.id, status=ServiceJobStatus.QUEUED)

            model = job.metadata.get("model", "zimage-turbo")

            if job.generator == GeneratorType.REMOTE:
                # Remote HTTP job: re-queue to the remote worker if we still know the device
                device_id = job.metadata.get("remote_device_id")
                if device_id:
                    await remote_queue.put(GenerationTask(
                        job_id=job.id,
                        task_fn=run_remote_http_task,
                        kwargs=dict(
                            job_id=job.id, device_id=device_id,
                            prompt=job.original_prompt,
                            width=job.width, height=job.height,
                            seed=job.seed, num_outputs=job.num_outputs,
                            model=model, filename=None
                        )
                    ))
                    logger.info(f"Re-queued REMOTE job {job.id} to device {device_id}")
                else:
                    logger.warning(f"Cannot re-queue REMOTE job {job.id}: no device_id in metadata")
                    await db.update_job(job.id, status=ServiceJobStatus.FAILED,
                                        error="Lost device info during restart")
                continue

            # Local job: determine which local task to use based on model
            if "base" in model.lower():
                task_fn = run_zimage_base_task
                kwargs = dict(
                    job_id=job.id, prompt=job.original_prompt,
                    width=job.width, height=job.height,
                    seed=job.seed, num_outputs=job.num_outputs,
                    filename=None,
                    negative_prompt=job.metadata.get("negative_prompt"),
                    steps=job.metadata.get("steps", 28),
                    guidance_scale=job.metadata.get("guidance_scale", 4.0)
                )
            else:
                task_fn = run_local_txt2img_task
                kwargs = dict(
                    job_id=job.id, prompt=job.original_prompt,
                    width=job.width, height=job.height,
                    seed=job.seed, num_outputs=job.num_outputs,
                    filename=None
                )

            await local_queue.put(GenerationTask(job_id=job.id, task_fn=task_fn, kwargs=kwargs))
            logger.info(f"Re-queued job {job.id} (model={model})")

    # Start the device-specific generation queue workers
    local_worker_task = asyncio.create_task(local_generation_worker())
    remote_http_worker_task = asyncio.create_task(remote_http_generation_worker())

    logger.info("Started local + remote HTTP generation queue workers")

    # Start filesystem watcher for externally-generated images
    async def image_scan_worker():
        """Periodically scan for new images added by external tools."""
        # Initial scan on startup
        await asyncio.sleep(5)
        try:
            count = await db.scan_new_images()
            if count:
                logger.info(f"Startup scan: indexed {count} new external images")
        except Exception as e:
            logger.warning(f"Startup image scan failed: {e}")

        # Periodic scan every 30 seconds
        while True:
            try:
                await asyncio.sleep(30)
                count = await db.scan_new_images()
                if count:
                    logger.info(f"Periodic scan: indexed {count} new external images")
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning(f"Periodic image scan failed: {e}")

    image_scan_task = asyncio.create_task(image_scan_worker())
    logger.info("  - IMAGE SCAN worker: watches for externally-generated images (every 30s)")

    yield

    # Shutdown - gracefully cancel workers
    logger.info("Shutting down queue workers...")

    local_worker_task.cancel()
    remote_http_worker_task.cancel()
    image_scan_task.cancel()

    # Wait for all workers to finish
    for task, name in [(local_worker_task, "LOCAL"), (remote_http_worker_task, "REMOTE HTTP"), (image_scan_task, "IMAGE SCAN")]:
        try:
            await task
        except asyncio.CancelledError:
            logger.info(f"{name} worker shut down successfully")

    # Close database
    await db.close()

    logger.info(f"Shutting down {settings.APP_NAME}")


# Create FastAPI application
app = FastAPI(
    title=settings.APP_NAME,
    description="Web interface for AI image generation with local and remote backends",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
static_path = Path("/app/static")
if static_path.exists():
    app.mount("/static", StaticFiles(directory=str(static_path)), name="static")
    logger.info(f"Mounted static files from {static_path}")
else:
    # Fallback for local development
    local_static = Path(__file__).parent / "static"
    if local_static.exists():
        app.mount("/static", StaticFiles(directory=str(local_static)), name="static")
        logger.info(f"Mounted static files from {local_static}")

# Mount outputs directory for serving generated images
outputs_path = Path("/outputs")
if outputs_path.exists():
    app.mount("/outputs", StaticFiles(directory=str(outputs_path)), name="outputs")
    logger.info(f"Mounted outputs directory from {outputs_path}")
else:
    # Fallback for local development (running outside Docker)
    local_outputs = Path(os.environ.get("LOCAL_OUTPUT_DIR", "./outputs")).expanduser()
    if local_outputs.exists():
        app.mount("/outputs", StaticFiles(directory=str(local_outputs)), name="outputs")
        logger.info(f"Mounted outputs directory from {local_outputs}")

# Setup Jinja2 templates
templates_path = Path("/app/templates")
if not templates_path.exists():
    # Fallback for local development
    templates_path = Path(__file__).parent / "templates"

templates = Jinja2Templates(directory=str(templates_path))


# Import and include routers
# The api router already has prefix="/api" in its definition
# The views router handles "/" and other HTML pages
try:
    from app.routers import api, views
    # Note: api.router already has prefix="/api" defined, so no prefix needed here
    app.include_router(api.router, tags=["api"])
    app.include_router(views.router, tags=["views"])
    logger.info("Routers loaded successfully")
except ImportError as e:
    logger.warning(f"Could not load routers: {e}")
    logger.warning("API and view routes will not be available until routers are created")


@app.get("/health/status", response_model=HealthResponse, tags=["health"])
async def health_check() -> HealthResponse:
    """
    Health check endpoint.
    Returns application status and basic information.
    """
    return HealthResponse(
        status="healthy",
        app_name=settings.APP_NAME,
        version="1.0.0",
        timestamp=datetime.utcnow()
    )


@app.get("/api/health/check", response_model=HealthResponse, tags=["health"])
async def health() -> HealthResponse:
    """
    Alternative health check endpoint (API version).
    """
    return await health_check()


@app.get("/api/aspect-ratios", response_model=AspectRatiosResponse, tags=["api"])
async def get_aspect_ratios() -> AspectRatiosResponse:
    """
    Get available aspect ratios for M4 and M2 chips.
    """
    m4_ratios = [
        AspectRatioInfo(ratio=ratio, width=dims[0], height=dims[1])
        for ratio, dims in settings.aspect_ratios_m4.items()
    ]
    m2_ratios = [
        AspectRatioInfo(ratio=ratio, width=dims[0], height=dims[1])
        for ratio, dims in settings.aspect_ratios_m2.items()
    ]

    return AspectRatiosResponse(m4=m4_ratios, m2=m2_ratios)


@app.get("/api/config/public", tags=["api"])
async def get_public_config() -> dict:
    """
    Get public configuration values safe to expose to the frontend.
    """
    return {
        "app_name": settings.APP_NAME,
        "aspect_ratios": settings.get_all_aspect_ratios(),
        "default_aspect_ratio": "1:1",
        "max_outputs": 10,
        "max_prompt_length": 10000,
    }


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Global exception handler for unhandled errors.
    """
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An internal server error occurred",
            "error": str(exc) if settings.DEBUG else "Internal server error"
        }
    )


# For running with uvicorn directly
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG,
        log_level="debug" if settings.DEBUG else "info"
    )
