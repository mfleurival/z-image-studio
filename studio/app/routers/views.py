"""
HTML view routes for Z-Image Web
"""
import os
from pathlib import Path
from datetime import datetime
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from ..config import settings
from ..services import get_runtime_settings
from ..services.database import get_database, hash_prompt

router = APIRouter(tags=["views"])
templates = Jinja2Templates(directory="app/templates")
# Cache-buster for static assets: changes on every process start (i.e. every
# container restart / deploy), so browsers (esp. mobile Safari over Tailscale)
# fetch fresh CSS instead of serving a stale cached copy. Append `?v={{ asset_v }}`
# to static links in templates.
templates.env.globals["asset_v"] = datetime.now().strftime("%Y%m%d%H%M%S")


async def _db():
    return await get_database()


@router.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Main page with generation form"""
    from ..services import JobStatus as ServiceJobStatus

    db = await _db()

    # Get active jobs for initial server-side render
    all_jobs = await db.list_jobs(limit=50)
    active_statuses = (ServiceJobStatus.PENDING, ServiceJobStatus.PROCESSING, ServiceJobStatus.QUEUED, ServiceJobStatus.ENHANCING)
    active_jobs = [j for j in all_jobs if j.status in active_statuses]
    active_jobs.sort(key=lambda j: j.created_at, reverse=True)

    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "request": request,
            "m4_ratios": settings.M4_ASPECT_RATIOS,
            "m2_ratios": settings.M2_ASPECT_RATIOS,
            "active_jobs": active_jobs,
        }
    )


@router.get("/jobs", response_class=HTMLResponse)
async def jobs_page(request: Request):
    """Jobs list page"""
    db = await _db()

    # Default pagination values
    per_page = 24
    page = 1

    # Get total count and jobs for first page
    total_jobs = await db.count_jobs()
    total_pages = max(1, (total_jobs + per_page - 1) // per_page)
    jobs = await db.list_jobs(limit=per_page, offset=0)

    # Get unique models for filter dropdown
    models = await db.get_unique_models()
    ratings_map, prompt_ratings = await _build_job_ratings(jobs)

    return templates.TemplateResponse(
        request,
        "jobs.html",
        {
            "request": request,
            "jobs": jobs,
            "ratings_map": ratings_map,
            "prompt_ratings": prompt_ratings,
            "search": "",
            "status": "all",
            "job_type": "all",
            "model": "all",
            "size_filter": "all",
            "date_filter": "all",
            "page": page,
            "per_page": per_page,
            "total_pages": total_pages,
            "total_jobs": total_jobs,
            "models": models,
        }
    )


@router.get("/components/job-status/{job_id}", response_class=HTMLResponse)
async def job_status_component(request: Request, job_id: str):
    """HTMX partial for job status updates"""
    db = await _db()
    job = await db.get_job(job_id)
    return templates.TemplateResponse(
        request,
        "components/job_status.html",
        {
            "request": request,
            "job": job,
        }
    )


@router.get("/components/enhanced-prompt", response_class=HTMLResponse)
async def enhanced_prompt_component(request: Request, prompt: str, char_count: int):
    """HTMX partial for enhanced prompt display"""
    return templates.TemplateResponse(
        request,
        "components/enhanced_prompt.html",
        {
            "request": request,
            "prompt": prompt,
            "char_count": char_count,
        }
    )


@router.get("/settings", response_class=HTMLResponse)
async def settings_page(request: Request):
    """Settings page for runtime configuration"""
    rs = get_runtime_settings()
    return templates.TemplateResponse(
        request,
        "settings.html",
        {
            "request": request,
            "current_settings": rs.get_all(),
        }
    )


async def _build_job_ratings(jobs):
    db = await _db()
    ratings_map = {}
    prompt_ratings = {}
    for job in jobs:
        prompt_hash_val = hash_prompt(job.original_prompt) if job.original_prompt else None
        prompt_meta = await db.get_prompt_rating(prompt_hash_val) if prompt_hash_val else {}
        prompt_ratings[job.id] = {
            "prompt_hash": prompt_hash_val,
            "prompt_rating": prompt_meta.get("prompt_rating"),
        }
        for path in job.result_paths:
            ratings_map[path] = await db.get_image_rating(path)
    return ratings_map, prompt_ratings


@router.get("/partials/jobs", response_class=HTMLResponse)
async def jobs_partial(
    request: Request,
    search: str = "",
    status: str = "",
    job_type: str = "",
    model: str = "",
    size_filter: str = "",
    date_filter: str = "",
    page: int = 1,
    per_page: int = 24
):
    """HTMX partial for jobs tab content with pagination and filtering"""
    from ..services.job_manager import JobStatus
    db = await _db()

    # Parse filters
    search_term = search.strip() if search else None
    status_filter = None
    if status and status != "all":
        try:
            status_filter = JobStatus(status)
        except ValueError:
            pass

    type_filter = job_type if job_type and job_type != "all" else None
    model_filter = model if model and model != "all" else None
    size_filter_val = size_filter if size_filter and size_filter != "all" else None
    date_filter_val = date_filter if date_filter and date_filter != "all" else None

    # Ensure valid pagination params
    page = max(1, page)
    per_page = min(max(12, per_page), 96)  # Between 12 and 96

    # Get total count and calculate pagination
    total_jobs = await db.count_jobs(
        status=status_filter,
        job_type=type_filter,
        search=search_term,
        model=model_filter,
        size_filter=size_filter_val,
        date_filter=date_filter_val
    )
    total_pages = max(1, (total_jobs + per_page - 1) // per_page)
    page = min(page, total_pages)  # Clamp to valid range

    offset = (page - 1) * per_page

    # Get paginated jobs
    jobs = await db.list_jobs(
        limit=per_page,
        offset=offset,
        search=search_term,
        status=status_filter,
        job_type=type_filter,
        model=model_filter,
        size_filter=size_filter_val,
        date_filter=date_filter_val
    )

    # Get unique models for filter dropdown
    models = await db.get_unique_models()

    # Build ratings data for jobs
    ratings_map, prompt_ratings = await _build_job_ratings(jobs)

    return templates.TemplateResponse(
        request,
        "partials/jobs.html",
        {
            "request": request,
            "jobs": jobs,
            "ratings_map": ratings_map,
            "prompt_ratings": prompt_ratings,
            "search": search_term or "",
            "status": status or "all",
            "job_type": job_type or "all",
            "model": model or "all",
            "size_filter": size_filter or "all",
            "date_filter": date_filter or "all",
            "page": page,
            "per_page": per_page,
            "total_pages": total_pages,
            "total_jobs": total_jobs,
            "models": models,
        }
    )


@router.get("/partials/settings", response_class=HTMLResponse)
async def settings_partial(request: Request):
    """HTMX partial for settings modal content"""
    rs = get_runtime_settings()
    return templates.TemplateResponse(
        request,
        "partials/settings.html",
        {
            "request": request,
            "current_settings": rs.get_all(),
        }
    )


@router.get("/partials/gallery", response_class=HTMLResponse)
async def gallery_partial(
    request: Request,
    page: int = 1,
    per_page: int = 24,
    model: str = "all",
    size_filter: str = "all",
    sort: str = "newest",
):
    """HTMX partial for gallery tab content with pagination and filtering"""
    db = await _db()

    # Ensure valid pagination params
    page = max(1, page)
    per_page = min(max(12, per_page), 96)
    offset = (page - 1) * per_page

    model_filter = model if model != "all" else None
    size_filter_val = size_filter if size_filter != "all" else None

    images, total_images, available_models = await db.gallery_query(
        model=model_filter,
        size_filter=size_filter_val,
        sort=sort,
        limit=per_page,
        offset=offset,
    )

    total_pages = (total_images + per_page - 1) // per_page if total_images > 0 else 1
    page = max(1, min(page, total_pages))

    return templates.TemplateResponse(
        request,
        "partials/gallery.html",
        {
            "request": request,
            "images": images,
            "page": page,
            "per_page": per_page,
            "total_images": total_images,
            "total_pages": total_pages,
            "model": model,
            "size_filter": size_filter,
            "sort": sort,
            "models": available_models,
        }
    )


def _scan_gallery_images():
    """Legacy filesystem scan - kept for backward compatibility.
    Prefer using db.gallery_query() instead."""
    # Import the old implementation pieces we need
    from ..services import get_job_manager, get_ratings_store, hash_prompt as hp
    job_manager = get_job_manager()
    ratings_store = get_ratings_store()

    images = []
    models_set = set()

    outputs_dir = Path("/outputs/web_jobs")
    if not outputs_dir.exists():
        # Fallback for local development (running outside Docker)
        outputs_dir = Path(os.environ.get("LOCAL_OUTPUT_DIR", "./outputs")).expanduser() / "web_jobs"

    if outputs_dir.exists():
        all_jobs = job_manager.list_jobs(limit=1000)
        ext_id_to_job = {}
        for j in all_jobs:
            if j.external_job_id:
                ext_id_to_job[j.external_job_id] = j

        for job_dir in outputs_dir.iterdir():
            if job_dir.is_dir():
                matched_job = ext_id_to_job.get(job_dir.name)
                for img_file in job_dir.glob("*.png"):
                    mtime = img_file.stat().st_mtime
                    created = datetime.fromtimestamp(mtime)
                    txt_file = img_file.with_suffix('.txt')
                    prompt_full = ""
                    seed = None
                    size = ""
                    model_name = None
                    gen_type = None
                    strength = None
                    guidance_scale = None
                    direction = None
                    extend_pixels = None
                    if txt_file.exists():
                        try:
                            content = txt_file.read_text()
                            for line in content.split('\n'):
                                if line.startswith('Seed:'):
                                    seed = line.split(':', 1)[1].strip()
                                elif line.startswith('Size:'):
                                    size = line.split(':', 1)[1].strip()
                                elif line.startswith('Model:'):
                                    model_name = line.split(':', 1)[1].strip()
                                elif line.startswith('Type:'):
                                    gen_type = line.split(':', 1)[1].strip()
                            if '\n\n' in content:
                                prompt_full = content.split('\n\n', 1)[1].strip()
                        except:
                            pass
                    original_image = None
                    enhancement_stage = None
                    enhancement_level = None
                    refinement_strength = None
                    if matched_job:
                        model_name = matched_job.metadata.get("model") or model_name
                        gen_type = matched_job.metadata.get("type") or gen_type
                        strength = matched_job.metadata.get("strength")
                        guidance_scale = matched_job.metadata.get("guidance_scale")
                        direction = matched_job.metadata.get("direction")
                        extend_pixels = matched_job.metadata.get("extend_pixels")
                        original_image = matched_job.metadata.get("original_image")
                        enhancement_stage = matched_job.metadata.get("enhancement_stage")
                        enhancement_level = matched_job.metadata.get("enhancement_level")
                        refinement_strength = matched_job.metadata.get("refinement_strength")
                        if not prompt_full and matched_job.original_prompt:
                            prompt_full = matched_job.original_prompt
                        if not seed and matched_job.seed is not None:
                            seed = str(matched_job.seed)
                        if not size and matched_job.width and matched_job.height:
                            size = f"{matched_job.width}x{matched_job.height}"
                    if model_name:
                        models_set.add(model_name)
                    web_path = f"/outputs/web_jobs/{job_dir.name}/{img_file.name}"
                    prompt_preview = prompt_full[:200] if prompt_full else ""
                    prompt_hash_val = hp(prompt_full) if prompt_full else None
                    image_rating_meta = ratings_store.get_image(web_path)
                    prompt_rating_meta = ratings_store.get_prompt(prompt_hash_val) if prompt_hash_val else {}
                    local_job_id = matched_job.id if matched_job else None
                    external_job_id = job_dir.name
                    remote_job_id = matched_job.metadata.get("remote_job_id") if matched_job else None
                    generator = matched_job.generator.value if matched_job else None
                    images.append({
                        "path": web_path,
                        "filename": img_file.name,
                        "job_id": job_dir.name,
                        "local_job_id": local_job_id,
                        "external_job_id": external_job_id,
                        "remote_job_id": remote_job_id,
                        "generator": generator,
                        "created": created,
                        "prompt": prompt_full,
                        "prompt_preview": prompt_preview,
                        "prompt_hash": prompt_hash_val,
                        "seed": seed,
                        "size": size,
                        "model": model_name,
                        "type": gen_type,
                        "strength": strength,
                        "guidance_scale": guidance_scale,
                        "direction": direction,
                        "extend_pixels": extend_pixels,
                        "original_image": original_image,
                        "enhancement_stage": enhancement_stage,
                        "enhancement_level": enhancement_level,
                        "refinement_strength": refinement_strength,
                        "image_rating": image_rating_meta.get("image_rating"),
                        "prompt_rating": prompt_rating_meta.get("prompt_rating"),
                        "favorite": image_rating_meta.get("favorite"),
                        "retry": image_rating_meta.get("retry"),
                        "rating_tags": image_rating_meta.get("tags"),
                    })

    images.sort(key=lambda x: x["created"], reverse=True)
    return images, sorted(models_set)


@router.get("/gallery", response_class=HTMLResponse)
async def gallery_page(
    request: Request,
    page: int = 1,
    per_page: int = 24,
    model: str = "all",
    size_filter: str = "all",
    sort: str = "newest",
):
    """Gallery page showing all generated images with pagination and filtering"""
    db = await _db()

    # Ensure valid pagination params
    page = max(1, page)
    per_page = min(max(12, per_page), 96)
    offset = (page - 1) * per_page

    model_filter = model if model != "all" else None
    size_filter_val = size_filter if size_filter != "all" else None

    images, total_images, available_models = await db.gallery_query(
        model=model_filter,
        size_filter=size_filter_val,
        sort=sort,
        limit=per_page,
        offset=offset,
    )

    total_pages = (total_images + per_page - 1) // per_page if total_images > 0 else 1
    page = max(1, min(page, total_pages))

    return templates.TemplateResponse(
        request,
        "gallery.html",
        {
            "request": request,
            "images": images,
            "page": page,
            "per_page": per_page,
            "total_images": total_images,
            "total_pages": total_pages,
            "model": model,
            "size_filter": size_filter,
            "sort": sort,
            "models": available_models,
        }
    )
