#!/usr/bin/env python3
"""
Local Generator Service
Native Flask service for MPS GPU acceleration on M4 Max.
Runs OUTSIDE Docker to access Metal Performance Shaders.

Usage:
    python local_generator_service.py

Endpoints:
    GET  /health                - Health check
    POST /generate              - Submit Z-Image Turbo generation job (fast, 9 steps)
    POST /generate-img2img      - Submit Z-Image Turbo img2img job
    POST /generate-zimage-base  - Submit Z-Image Base job (CFG + negative prompts, 28-50 steps)
    POST /generate-img2img-base - Submit Z-Image Base img2img job (CFG + negative prompts)
    POST /upscale               - AI upscale an image (Real-ESRGAN)
    GET  /jobs/<job_id>         - Get job status/results
    GET  /jobs                  - List all jobs
    POST /cancel/<job_id>       - Cancel a running job
    POST /preload               - Preload pipeline
    POST /unload                - Unload all pipelines
"""

import os
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
# Models are pulled from the HuggingFace Hub into the standard cache (~/.cache/huggingface).
# To store weights elsewhere (e.g. an external SSD), export HF_HOME before launching:
#   export HF_HOME=/path/to/huggingface_models

import uuid
import time
import random
import threading
from pathlib import Path
from datetime import datetime
from flask import Flask, request, jsonify, Response
from PIL import Image
import io
import base64

import torch

# Configuration
# Bind address. Defaults to localhost-only for safety. To use this machine as a
# dedicated generation device for a Studio on another host, set ENGINE_HOST — bind
# it to your Tailscale interface (recommended) or 0.0.0.0 on a trusted LAN only.
#   export ENGINE_HOST=0.0.0.0
HOST = os.environ.get("ENGINE_HOST", "127.0.0.1")
PORT = int(os.environ.get("ENGINE_PORT", "8056"))
# Where generated images are written. Set ENGINE_OUTPUT_DIR to the SAME host folder
# you map to /outputs in the Studio's docker-compose.yml so both see the same files.
_OUTPUT_BASE = Path(os.environ.get("ENGINE_OUTPUT_DIR", "./outputs")).expanduser().resolve()
OUTPUT_DIR = _OUTPUT_BASE / "web_jobs"
UPLOADS_DIR = _OUTPUT_BASE / "uploads"
MODEL_ID = "Tongyi-MAI/Z-Image-Turbo"
DEFAULT_STEPS = 9
IMG2IMG_STEPS = 9  # Steps for img2img — paired with strength=0.50 (eff=4) for painterly texture + subject preservation
GUIDANCE_SCALE = 0.0
IMG2IMG_GUIDANCE_SCALE = 0.0  # MUST be 0 — guidance is baked into Turbo distillation; CFG > 0 breaks output
MAX_OUTPUTS = 10
DEFAULT_IMG2IMG_STRENGTH = 0.50  # tuned 2026-05-17 on portrait+style-transfer; preserves subject without facial drift

# Z-Image Base configuration (non-distilled, supports CFG and negative prompts)
ZIMAGE_BASE_MODEL_ID = "Tongyi-MAI/Z-Image"
ZIMAGE_BASE_DEFAULT_STEPS = 28  # Range: 28-50 (50 for quality, 28 for speed)
ZIMAGE_BASE_GUIDANCE_SCALE = 4.0  # Range: 3.0-5.0

# Ensure output directories exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

# Flask app
app = Flask(__name__)

# Global state
pipeline = None  # Text-to-image pipeline (Z-Image Turbo)
img2img_pipeline = None  # Image-to-image pipeline (Z-Image Turbo)
zimage_base_pipeline = None  # Z-Image Base pipeline (non-distilled, CFG support)
pipeline_lock = threading.Lock()
jobs = {}  # job_id -> {status, progress, images, error, created_at}
cancelled_jobs = set()  # job IDs that have been cancelled
_active_generations = 0  # Count of in-flight generation threads
_gen_count_lock = threading.Lock()
generation_semaphore = threading.Semaphore(1)  # Only one GPU generation at a time


def _begin_generation():
    """Increment active generation counter (call at start of worker)."""
    global _active_generations
    with _gen_count_lock:
        _active_generations += 1


def _end_generation():
    """Decrement active generation counter (call in worker finally block)."""
    global _active_generations
    with _gen_count_lock:
        _active_generations = max(0, _active_generations - 1)


def _cleanup_mps():
    """Synchronize MPS, run GC, and clear GPU cache between generations."""
    import gc
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()


class JobCancelled(Exception):
    """Raised inside a pipeline callback to abort inference mid-step."""
    pass


def make_progress_callback(job_id, total_steps):
    """Create a callback_on_step_end that tracks progress and handles cancellation.

    Updates job with:
    - step_progress: "5/28" format
    - step: current step number (1-indexed)
    - total_steps: total inference steps
    - stage: "inference" during generation
    """
    def _cb(pipe, step, timestep, callback_kwargs):
        # Check for cancellation
        if job_id in cancelled_jobs:
            raise JobCancelled(f"Job {job_id} cancelled by user")

        # Update step progress (step is 0-indexed, so add 1 for display)
        if job_id in jobs:
            jobs[job_id]["step"] = step + 1
            jobs[job_id]["total_steps"] = total_steps
            jobs[job_id]["step_progress"] = f"{step + 1}/{total_steps}"
            jobs[job_id]["stage"] = "inference"

        return callback_kwargs
    return _cb


def make_cancel_callback(job_id):
    """Legacy wrapper - use make_progress_callback instead when total_steps is known."""
    def _cb(pipe, step, timestep, callback_kwargs):
        if job_id in cancelled_jobs:
            raise JobCancelled(f"Job {job_id} cancelled by user")
        return callback_kwargs
    return _cb


def load_pipeline():
    """Load the ZImage pipeline with MPS acceleration (lazy loading)"""
    global pipeline, zimage_base_pipeline

    if pipeline is not None:
        return pipeline

    with pipeline_lock:
        # Double-check after acquiring lock
        if pipeline is not None:
            return pipeline

        if torch.backends.mps.is_available():
            torch.mps.synchronize()

        # Unload Z-Image Base if loaded
        if zimage_base_pipeline is not None:
            print(f"[{datetime.now().isoformat()}] Unloading Z-Image Base to load Z-Image Turbo...")
            zimage_base_pipeline.to("cpu")
            del zimage_base_pipeline
            zimage_base_pipeline = None

        import gc
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        from diffusers import ZImagePipeline

        print(f"[{datetime.now().isoformat()}] Loading Z-Image Pipeline...")
        start = time.time()

        pipeline = ZImagePipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )

        # MPS + attention slicing for M4 Max
        pipeline.to("mps")
        pipeline.enable_attention_slicing()

        print(f"[{datetime.now().isoformat()}] Pipeline loaded in {time.time() - start:.1f}s")
        return pipeline


def load_img2img_pipeline():
    """Load the ZImage img2img pipeline with MPS acceleration (lazy loading)"""
    global img2img_pipeline, zimage_base_pipeline

    if img2img_pipeline is not None:
        return img2img_pipeline

    with pipeline_lock:
        # Double-check after acquiring lock
        if img2img_pipeline is not None:
            return img2img_pipeline

        if torch.backends.mps.is_available():
            torch.mps.synchronize()

        # Unload Z-Image Base if loaded
        if zimage_base_pipeline is not None:
            print(f"[{datetime.now().isoformat()}] Unloading Z-Image Base to load Z-Image Turbo img2img...")
            zimage_base_pipeline.to("cpu")
            del zimage_base_pipeline
            zimage_base_pipeline = None

        import gc
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        from diffusers import ZImageImg2ImgPipeline

        print(f"[{datetime.now().isoformat()}] Loading Z-Image Img2Img Pipeline...")
        start = time.time()

        img2img_pipeline = ZImageImg2ImgPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )

        # MPS + attention slicing for M4 Max
        img2img_pipeline.to("mps")
        img2img_pipeline.enable_attention_slicing()

        print(f"[{datetime.now().isoformat()}] Img2Img Pipeline loaded in {time.time() - start:.1f}s")
        return img2img_pipeline


def load_zimage_base_pipeline():
    """Load Z-Image Base pipeline (non-distilled, supports CFG and negative prompts)"""
    global zimage_base_pipeline, pipeline, img2img_pipeline

    if zimage_base_pipeline is not None:
        return zimage_base_pipeline

    with pipeline_lock:
        if zimage_base_pipeline is not None:
            return zimage_base_pipeline

        # Synchronize MPS before pipeline swap
        if torch.backends.mps.is_available():
            torch.mps.synchronize()

        # Must unload other pipelines first (can't fit multiple in memory)
        if pipeline is not None:
            print(f"[{datetime.now().isoformat()}] Unloading Z-Image Turbo text2img for Z-Image Base...")
            pipeline.to("cpu")
            del pipeline
            pipeline = None

        if img2img_pipeline is not None:
            print(f"[{datetime.now().isoformat()}] Unloading Z-Image Turbo img2img for Z-Image Base...")
            img2img_pipeline.to("cpu")
            del img2img_pipeline
            img2img_pipeline = None

        import gc
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        from diffusers import ZImagePipeline

        print(f"[{datetime.now().isoformat()}] Loading Z-Image Base Pipeline...")
        start = time.time()

        zimage_base_pipeline = ZImagePipeline.from_pretrained(
            ZIMAGE_BASE_MODEL_ID,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )

        zimage_base_pipeline.to("mps")
        zimage_base_pipeline.enable_attention_slicing()

        print(f"[{datetime.now().isoformat()}] Z-Image Base Pipeline loaded in {time.time() - start:.1f}s")
        return zimage_base_pipeline


def generate_images_worker(job_id: str, prompt: str, width: int, height: int,
                           seed: int, num_outputs: int, filename_base: str):
    """Background worker for image generation"""
    _begin_generation()
    generation_semaphore.acquire()
    print(f"[{datetime.now().isoformat()}] Job {job_id}: GPU acquired (text2img)")
    try:
        if job_id in cancelled_jobs:
            raise JobCancelled(f"Job {job_id} cancelled while queued")
        jobs[job_id]["status"] = "processing"
        jobs[job_id]["stage"] = "loading"

        # Load pipeline (will be instant if already loaded)
        pipe = load_pipeline()
        jobs[job_id]["model_loaded"] = True

        generated_images = []
        job_dir = OUTPUT_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        for i in range(num_outputs):
            # Check cancellation before starting each image
            if job_id in cancelled_jobs:
                raise JobCancelled(f"Job {job_id} cancelled by user")

            # Update progress
            jobs[job_id]["status"] = "processing"
            jobs[job_id]["progress"] = f"{i + 1}/{num_outputs}"
            jobs[job_id]["stage"] = "inference"

            # Use seed + i for multiple outputs
            current_seed = seed + i
            generator = torch.Generator(device="cpu").manual_seed(current_seed)

            print(f"[{datetime.now().isoformat()}] Job {job_id}: Generating image {i + 1}/{num_outputs} (seed={current_seed})")
            start = time.time()

            result = pipe(
                prompt=prompt,
                height=height,
                width=width,
                num_inference_steps=DEFAULT_STEPS,
                guidance_scale=GUIDANCE_SCALE,
                generator=generator,
                callback_on_step_end=make_progress_callback(job_id, DEFAULT_STEPS),
            )

            # Synchronize MPS to ensure GPU work is complete
            if torch.backends.mps.is_available():
                torch.mps.synchronize()

            elapsed = time.time() - start

            # Generate filename
            if filename_base:
                if num_outputs == 1:
                    image_filename = f"{filename_base}.png"
                else:
                    image_filename = f"{filename_base}_{i + 1}.png"
            else:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                image_filename = f"gen_{timestamp}_{i + 1}.png"

            image_path = job_dir / image_filename
            # Update stage to saving
            jobs[job_id]["stage"] = "saving"

            result.images[0].save(image_path)

            # Save prompt metadata
            prompt_path = image_path.with_suffix('.txt')
            with open(prompt_path, 'w') as f:
                f.write(f"Job ID: {job_id}\n")
                f.write(f"Model: Z-Image-Turbo\n")
                f.write(f"Seed: {current_seed}\n")
                f.write(f"Size: {width}x{height}\n")
                f.write(f"Steps: {DEFAULT_STEPS}\n")
                f.write(f"Generation Time: {elapsed:.1f}s\n")
                f.write(f"Generated: {datetime.now().isoformat()}\n\n")
                f.write(prompt)

            generated_images.append(str(image_path))
            print(f"[{datetime.now().isoformat()}] Job {job_id}: Saved {image_path} ({elapsed:.1f}s)")

            # Free intermediate tensors between images
            del result
            _cleanup_mps()

        # Mark job as completed
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["stage"] = "completed"
        jobs[job_id]["images"] = generated_images
        jobs[job_id]["completed_at"] = datetime.now().isoformat()
        print(f"[{datetime.now().isoformat()}] Job {job_id}: Completed - {len(generated_images)} images")

    except JobCancelled:
        print(f"[{datetime.now().isoformat()}] Job {job_id}: Cancelled by user")
        jobs[job_id]["status"] = "cancelled"
        jobs[job_id]["error"] = "Cancelled by user"
    except Exception as e:
        print(f"[{datetime.now().isoformat()}] Job {job_id}: Failed - {str(e)}")
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)
    finally:
        generation_semaphore.release()
        cancelled_jobs.discard(job_id)
        _end_generation()
        _cleanup_mps()


def load_zimage_base_img2img_pipeline():
    """Load Z-Image Base img2img pipeline (supports CFG and negative prompts)"""
    global zimage_base_pipeline, pipeline, img2img_pipeline

    # Z-Image Base uses ZImageImg2ImgPipeline from the base model
    # We reuse zimage_base_pipeline variable but need to check if it's the right type
    if zimage_base_pipeline is not None:
        # Check if it's already an img2img pipeline by checking for expected method
        if hasattr(zimage_base_pipeline, 'image_processor'):
            return zimage_base_pipeline

    with pipeline_lock:
        if zimage_base_pipeline is not None and hasattr(zimage_base_pipeline, 'image_processor'):
            return zimage_base_pipeline

        if torch.backends.mps.is_available():
            torch.mps.synchronize()

        # Unload other pipelines
        if pipeline is not None:
            print(f"[{datetime.now().isoformat()}] Unloading Z-Image Turbo text2img for Z-Image Base img2img...")
            pipeline.to("cpu")
            del pipeline
            pipeline = None

        if img2img_pipeline is not None:
            print(f"[{datetime.now().isoformat()}] Unloading Z-Image Turbo img2img for Z-Image Base img2img...")
            img2img_pipeline.to("cpu")
            del img2img_pipeline
            img2img_pipeline = None

        if zimage_base_pipeline is not None:
            print(f"[{datetime.now().isoformat()}] Unloading Z-Image Base text2img for img2img...")
            zimage_base_pipeline.to("cpu")
            del zimage_base_pipeline
            zimage_base_pipeline = None

        import gc
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        from diffusers import ZImageImg2ImgPipeline

        print(f"[{datetime.now().isoformat()}] Loading Z-Image Base Img2Img Pipeline...")
        start = time.time()

        zimage_base_pipeline = ZImageImg2ImgPipeline.from_pretrained(
            ZIMAGE_BASE_MODEL_ID,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )

        zimage_base_pipeline.to("mps")
        zimage_base_pipeline.enable_attention_slicing()

        print(f"[{datetime.now().isoformat()}] Z-Image Base Img2Img Pipeline loaded in {time.time() - start:.1f}s")
        return zimage_base_pipeline


def generate_img2img_worker(job_id: str, prompt: str, image_path: str, width: int, height: int,
                             seed: int, num_outputs: int, strength: float,
                             guidance_scale: float, filename_base: str,
                             steps: int = IMG2IMG_STEPS):
    """Background worker for image-to-image generation (Z-Image Turbo)"""
    _begin_generation()
    generation_semaphore.acquire()
    print(f"[{datetime.now().isoformat()}] Job {job_id}: GPU acquired (img2img)")
    try:
        if job_id in cancelled_jobs:
            raise JobCancelled(f"Job {job_id} cancelled while queued")
        jobs[job_id]["status"] = "processing"
        jobs[job_id]["stage"] = "loading"

        # Load img2img pipeline
        pipe = load_img2img_pipeline()
        jobs[job_id]["model_loaded"] = True

        # Load source image
        source_image = Image.open(image_path).convert("RGB")

        # Resize source image to match output dimensions
        source_image = source_image.resize((width, height), Image.Resampling.LANCZOS)

        generated_images = []
        job_dir = OUTPUT_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        for i in range(num_outputs):
            # Check cancellation before starting each image
            if job_id in cancelled_jobs:
                raise JobCancelled(f"Job {job_id} cancelled by user")

            # Update progress
            jobs[job_id]["status"] = "processing"
            jobs[job_id]["progress"] = f"{i + 1}/{num_outputs}"
            jobs[job_id]["stage"] = "inference"

            # Use seed + i for multiple outputs
            current_seed = seed + i
            generator = torch.Generator(device="cpu").manual_seed(current_seed)

            print(f"[{datetime.now().isoformat()}] Job {job_id}: Img2Img {i + 1}/{num_outputs} (seed={current_seed}, strength={strength}, guidance={guidance_scale})")
            start = time.time()

            result = pipe(
                prompt=prompt,
                image=source_image,
                strength=strength,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=generator,
                callback_on_step_end=make_progress_callback(job_id, steps),
            )

            # Synchronize MPS to ensure GPU work is complete
            if torch.backends.mps.is_available():
                torch.mps.synchronize()

            elapsed = time.time() - start

            # Generate filename
            if filename_base:
                if num_outputs == 1:
                    image_filename = f"{filename_base}_img2img.png"
                else:
                    image_filename = f"{filename_base}_img2img_{i + 1}.png"
            else:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                image_filename = f"img2img_{timestamp}_{i + 1}.png"

            image_path_out = job_dir / image_filename
            result.images[0].save(image_path_out)

            # Save prompt metadata
            prompt_path = image_path_out.with_suffix('.txt')
            with open(prompt_path, 'w') as f:
                f.write(f"Job ID: {job_id}\n")
                f.write(f"Type: img2img\n")
                f.write(f"Model: Z-Image-Turbo\n")
                f.write(f"Seed: {current_seed}\n")
                f.write(f"Size: {width}x{height}\n")
                f.write(f"Strength: {strength}\n")
                f.write(f"Steps: {steps}\n")
                f.write(f"Generation Time: {elapsed:.1f}s\n")
                f.write(f"Generated: {datetime.now().isoformat()}\n\n")
                f.write(prompt)

            generated_images.append(str(image_path_out))
            print(f"[{datetime.now().isoformat()}] Job {job_id}: Saved {image_path_out} ({elapsed:.1f}s)")

            # Free intermediate tensors between images
            del result
            _cleanup_mps()

        # Mark job as completed
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["images"] = generated_images
        jobs[job_id]["completed_at"] = datetime.now().isoformat()
        print(f"[{datetime.now().isoformat()}] Job {job_id}: Img2Img Completed - {len(generated_images)} images")

    except JobCancelled:
        print(f"[{datetime.now().isoformat()}] Job {job_id}: Img2Img Cancelled by user")
        jobs[job_id]["status"] = "cancelled"
        jobs[job_id]["error"] = "Cancelled by user"
    except Exception as e:
        print(f"[{datetime.now().isoformat()}] Job {job_id}: Img2Img Failed - {str(e)}")
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)
    finally:
        generation_semaphore.release()
        cancelled_jobs.discard(job_id)
        _end_generation()
        _cleanup_mps()


def generate_img2img_base_worker(job_id: str, prompt: str, negative_prompt: str,
                                  image_path: str, width: int, height: int,
                                  seed: int, num_outputs: int, strength: float,
                                  steps: int, guidance_scale: float, filename_base: str):
    """Background worker for Z-Image Base image-to-image generation (supports CFG + negative prompts)"""
    _begin_generation()
    generation_semaphore.acquire()
    print(f"[{datetime.now().isoformat()}] Job {job_id}: GPU acquired (img2img-base)")
    try:
        if job_id in cancelled_jobs:
            raise JobCancelled(f"Job {job_id} cancelled while queued")
        jobs[job_id]["status"] = "processing"
        jobs[job_id]["stage"] = "loading"

        # Load Z-Image Base img2img pipeline
        pipe = load_zimage_base_img2img_pipeline()
        jobs[job_id]["model_loaded"] = True

        # Load source image
        source_image = Image.open(image_path).convert("RGB")
        source_image = source_image.resize((width, height), Image.Resampling.LANCZOS)

        generated_images = []
        job_dir = OUTPUT_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        for i in range(num_outputs):
            if job_id in cancelled_jobs:
                raise JobCancelled(f"Job {job_id} cancelled by user")

            jobs[job_id]["status"] = "processing"
            jobs[job_id]["progress"] = f"{i + 1}/{num_outputs}"
            jobs[job_id]["stage"] = "inference"

            current_seed = seed + i
            generator = torch.Generator(device="cpu").manual_seed(current_seed)

            # Calculate actual steps based on strength
            actual_steps = max(1, int(steps * strength))

            print(f"[{datetime.now().isoformat()}] Job {job_id}: Z-Image Base Img2Img {i + 1}/{num_outputs} (seed={current_seed}, strength={strength}, cfg={guidance_scale}, steps={actual_steps})")
            start = time.time()

            result = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt if negative_prompt else None,
                image=source_image,
                strength=strength,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=generator,
                callback_on_step_end=make_progress_callback(job_id, actual_steps),
            )

            if torch.backends.mps.is_available():
                torch.mps.synchronize()

            elapsed = time.time() - start

            if filename_base:
                if num_outputs == 1:
                    image_filename = f"{filename_base}_img2img.png"
                else:
                    image_filename = f"{filename_base}_img2img_{i + 1}.png"
            else:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                image_filename = f"zbase_img2img_{timestamp}_{i + 1}.png"

            image_path_out = job_dir / image_filename
            result.images[0].save(image_path_out)

            prompt_path = image_path_out.with_suffix('.txt')
            with open(prompt_path, 'w') as f:
                f.write(f"Job ID: {job_id}\n")
                f.write(f"Type: img2img\n")
                f.write(f"Model: Z-Image-Base\n")
                f.write(f"Seed: {current_seed}\n")
                f.write(f"Size: {width}x{height}\n")
                f.write(f"Strength: {strength}\n")
                f.write(f"Steps: {steps}\n")
                f.write(f"Guidance Scale: {guidance_scale}\n")
                f.write(f"Generation Time: {elapsed:.1f}s\n")
                f.write(f"Generated: {datetime.now().isoformat()}\n")
                if negative_prompt:
                    f.write(f"Negative Prompt: {negative_prompt}\n")
                f.write(f"\n{prompt}")

            generated_images.append(str(image_path_out))
            print(f"[{datetime.now().isoformat()}] Job {job_id}: Saved {image_path_out} ({elapsed:.1f}s)")

            del result
            _cleanup_mps()

        jobs[job_id]["status"] = "completed"
        jobs[job_id]["images"] = generated_images
        jobs[job_id]["completed_at"] = datetime.now().isoformat()
        print(f"[{datetime.now().isoformat()}] Job {job_id}: Z-Image Base Img2Img Completed - {len(generated_images)} images")

    except JobCancelled:
        print(f"[{datetime.now().isoformat()}] Job {job_id}: Z-Image Base Img2Img Cancelled by user")
        jobs[job_id]["status"] = "cancelled"
        jobs[job_id]["error"] = "Cancelled by user"
    except Exception as e:
        print(f"[{datetime.now().isoformat()}] Job {job_id}: Z-Image Base Img2Img Failed - {str(e)}")
        import traceback
        traceback.print_exc()
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)
    finally:
        generation_semaphore.release()
        cancelled_jobs.discard(job_id)
        _end_generation()
        _cleanup_mps()


def generate_zimage_base_worker(job_id: str, prompt: str, negative_prompt: str,
                                 width: int, height: int, seed: int, num_outputs: int,
                                 steps: int, guidance_scale: float, filename_base: str):
    """Background worker for Z-Image Base generation (supports CFG and negative prompts)"""
    _begin_generation()
    generation_semaphore.acquire()
    print(f"[{datetime.now().isoformat()}] Job {job_id}: GPU acquired (zimage-base)")
    try:
        if job_id in cancelled_jobs:
            raise JobCancelled(f"Job {job_id} cancelled while queued")
        jobs[job_id]["status"] = "processing"
        jobs[job_id]["stage"] = "loading"

        pipe = load_zimage_base_pipeline()
        jobs[job_id]["model_loaded"] = True

        generated_images = []
        job_dir = OUTPUT_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        for i in range(num_outputs):
            # Check cancellation before starting each image
            if job_id in cancelled_jobs:
                raise JobCancelled(f"Job {job_id} cancelled by user")

            jobs[job_id]["status"] = "processing"
            jobs[job_id]["progress"] = f"{i + 1}/{num_outputs}"
            jobs[job_id]["stage"] = "inference"

            current_seed = seed + i
            generator = torch.Generator(device="cpu").manual_seed(current_seed)

            print(f"[{datetime.now().isoformat()}] Job {job_id}: Z-Image Base generating {i + 1}/{num_outputs} (seed={current_seed}, steps={steps}, cfg={guidance_scale})")
            start = time.time()

            result = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt if negative_prompt else None,
                height=height,
                width=width,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=generator,
                callback_on_step_end=make_progress_callback(job_id, steps),
            )

            # Synchronize MPS to ensure GPU work is complete
            if torch.backends.mps.is_available():
                torch.mps.synchronize()

            elapsed = time.time() - start

            if filename_base:
                if num_outputs == 1:
                    image_filename = f"{filename_base}.png"
                else:
                    image_filename = f"{filename_base}_{i + 1}.png"
            else:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                image_filename = f"zimage_base_{timestamp}_{i + 1}.png"

            image_path = job_dir / image_filename
            result.images[0].save(image_path)

            # Save metadata
            prompt_path = image_path.with_suffix('.txt')
            with open(prompt_path, 'w') as f:
                f.write(f"Job ID: {job_id}\n")
                f.write(f"Model: Z-Image Base\n")
                f.write(f"Seed: {current_seed}\n")
                f.write(f"Size: {width}x{height}\n")
                f.write(f"Steps: {steps}\n")
                f.write(f"Guidance Scale: {guidance_scale}\n")
                f.write(f"Generation Time: {elapsed:.1f}s\n")
                f.write(f"Generated: {datetime.now().isoformat()}\n")
                if negative_prompt:
                    f.write(f"Negative Prompt: {negative_prompt}\n")
                f.write(f"\n{prompt}")

            generated_images.append(str(image_path))
            print(f"[{datetime.now().isoformat()}] Job {job_id}: Saved {image_path} ({elapsed:.1f}s)")

            # Free intermediate tensors between images
            del result
            _cleanup_mps()

        jobs[job_id]["status"] = "completed"
        jobs[job_id]["images"] = generated_images
        jobs[job_id]["completed_at"] = datetime.now().isoformat()
        print(f"[{datetime.now().isoformat()}] Job {job_id}: Z-Image Base Completed - {len(generated_images)} images")

    except JobCancelled:
        print(f"[{datetime.now().isoformat()}] Job {job_id}: Z-Image Base Cancelled by user")
        jobs[job_id]["status"] = "cancelled"
        jobs[job_id]["error"] = "Cancelled by user"
    except Exception as e:
        print(f"[{datetime.now().isoformat()}] Job {job_id}: Z-Image Base Failed - {str(e)}")
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)
    finally:
        generation_semaphore.release()
        cancelled_jobs.discard(job_id)
        _end_generation()
        _cleanup_mps()


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "ok",
        "text2img_pipeline_loaded": pipeline is not None,
        "img2img_pipeline_loaded": img2img_pipeline is not None,
        "zimage_base_pipeline_loaded": zimage_base_pipeline is not None,
        "active_jobs": sum(1 for j in jobs.values() if j["status"] == "processing"),
        "active_generations": _active_generations,
        "total_jobs": len(jobs),
    })


@app.route('/generate', methods=['POST'])
def generate():
    """Submit a generation job"""
    try:
        data = request.get_json()

        if not data:
            return jsonify({"error": "No JSON data provided"}), 400

        # Extract and validate parameters
        prompt = data.get("prompt")
        if not prompt or not isinstance(prompt, str) or not prompt.strip():
            return jsonify({"error": "prompt is required and must be a non-empty string"}), 400

        prompt = prompt.strip()

        width = data.get("width", 1024)
        height = data.get("height", 1024)
        seed = data.get("seed")
        num_outputs = data.get("num_outputs", 1)
        filename = data.get("filename")

        # Validate dimensions
        try:
            width = int(width)
            height = int(height)
            if width < 256 or width > 2048 or height < 256 or height > 2048:
                return jsonify({"error": "width and height must be between 256 and 2048"}), 400
        except (ValueError, TypeError):
            return jsonify({"error": "width and height must be integers"}), 400

        # Validate num_outputs
        try:
            num_outputs = int(num_outputs)
            if num_outputs < 1 or num_outputs > MAX_OUTPUTS:
                return jsonify({"error": f"num_outputs must be between 1 and {MAX_OUTPUTS}"}), 400
        except (ValueError, TypeError):
            return jsonify({"error": "num_outputs must be an integer"}), 400

        # Generate seed if not provided
        if seed is None:
            seed = random.randint(0, 2**31 - 1)  # Capped seed range for model compatibility
        else:
            try:
                seed = int(seed)
            except (ValueError, TypeError):
                return jsonify({"error": "seed must be an integer"}), 400

        # Clean filename if provided
        if filename:
            # Remove extension if provided, we'll add .png
            filename = Path(filename).stem
            # Sanitize: keep only alphanumeric, underscore, hyphen
            filename = "".join(c if c.isalnum() or c in "_-" else "_" for c in filename)

        # Create job
        job_id = str(uuid.uuid4())
        jobs[job_id] = {
            "status": "queued",
            "progress": "0/{}".format(num_outputs),
            "images": [],
            "error": None,
            "created_at": datetime.now().isoformat(),
            "prompt": prompt[:200],  # Store truncated prompt for reference
            "seed": seed,
            "width": width,
            "height": height,
            "num_outputs": num_outputs,
        }

        print(f"[{datetime.now().isoformat()}] Job {job_id}: Queued - {num_outputs} image(s), {width}x{height}, seed={seed}")

        # Start generation in background thread
        thread = threading.Thread(
            target=generate_images_worker,
            args=(job_id, prompt, width, height, seed, num_outputs, filename),
            daemon=True
        )
        thread.start()

        return jsonify({
            "job_id": job_id,
            "status": "queued",
            "seed": seed,
        })

    except Exception as e:
        print(f"[{datetime.now().isoformat()}] Error in /generate: {str(e)}")
        return jsonify({"error": str(e)}), 500


@app.route('/generate-img2img', methods=['POST'])
def generate_img2img():
    """Submit an image-to-image generation job"""
    try:
        # Check for multipart form data with image
        if 'image' not in request.files:
            return jsonify({"error": "No image file provided"}), 400

        image_file = request.files['image']
        if image_file.filename == '':
            return jsonify({"error": "No image selected"}), 400

        # Get form data
        prompt = request.form.get("prompt")
        if not prompt or not prompt.strip():
            return jsonify({"error": "prompt is required"}), 400

        prompt = prompt.strip()

        width = int(request.form.get("width", 1024))
        height = int(request.form.get("height", 1024))
        seed = request.form.get("seed")
        num_outputs = int(request.form.get("num_outputs", 1))
        strength = float(request.form.get("strength", DEFAULT_IMG2IMG_STRENGTH))
        guidance_scale_raw = request.form.get("guidance_scale")
        guidance_scale = float(guidance_scale_raw) if guidance_scale_raw is not None else IMG2IMG_GUIDANCE_SCALE
        steps = int(request.form.get("steps", IMG2IMG_STEPS))
        filename = request.form.get("filename")

        # Validate dimensions
        if width < 256 or width > 2048 or height < 256 or height > 2048:
            return jsonify({"error": "width and height must be between 256 and 2048"}), 400

        # Validate num_outputs
        if num_outputs < 1 or num_outputs > MAX_OUTPUTS:
            return jsonify({"error": f"num_outputs must be between 1 and {MAX_OUTPUTS}"}), 400

        # Validate strength
        if strength < 0.1 or strength > 1.0:
            return jsonify({"error": "strength must be between 0.1 and 1.0"}), 400

        # Generate seed if not provided
        if seed is None or seed == '':
            seed = random.randint(0, 2**31 - 1)  # Capped seed range for model compatibility
        else:
            seed = int(seed)

        # Clean filename if provided
        if filename:
            filename = Path(filename).stem
            filename = "".join(c if c.isalnum() or c in "_-" else "_" for c in filename)

        # Save uploaded image
        job_id = str(uuid.uuid4())
        upload_dir = UPLOADS_DIR / job_id
        upload_dir.mkdir(parents=True, exist_ok=True)

        # Determine file extension
        original_filename = image_file.filename
        ext = Path(original_filename).suffix.lower() or '.png'
        if ext not in ['.png', '.jpg', '.jpeg', '.webp']:
            ext = '.png'

        image_path = upload_dir / f"source{ext}"
        image_file.save(str(image_path))

        # Create job
        jobs[job_id] = {
            "status": "queued",
            "progress": "0/{}".format(num_outputs),
            "images": [],
            "error": None,
            "created_at": datetime.now().isoformat(),
            "prompt": prompt[:200],
            "seed": seed,
            "width": width,
            "height": height,
            "num_outputs": num_outputs,
            "type": "img2img",
            "strength": strength,
            "source_image": str(image_path),
        }

        print(f"[{datetime.now().isoformat()}] Job {job_id}: Img2Img Queued - {num_outputs} image(s), {width}x{height}, strength={strength}, guidance={guidance_scale}, seed={seed}")

        # Start generation in background thread
        thread = threading.Thread(
            target=generate_img2img_worker,
            args=(job_id, prompt, str(image_path), width, height, seed, num_outputs, strength, guidance_scale, filename, steps),
            daemon=True
        )
        thread.start()

        return jsonify({
            "job_id": job_id,
            "status": "queued",
            "seed": seed,
            "type": "img2img",
        })

    except Exception as e:
        print(f"[{datetime.now().isoformat()}] Error in /generate-img2img: {str(e)}")
        return jsonify({"error": str(e)}), 500


@app.route('/generate-img2img-base', methods=['POST'])
def generate_img2img_base():
    """Submit a Z-Image Base image-to-image generation job (supports CFG + negative prompts)"""
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image file provided"}), 400

        image_file = request.files['image']
        if image_file.filename == '':
            return jsonify({"error": "No image selected"}), 400

        prompt = request.form.get("prompt")
        if not prompt or not prompt.strip():
            return jsonify({"error": "prompt is required"}), 400
        prompt = prompt.strip()

        negative_prompt = request.form.get("negative_prompt", "")
        if negative_prompt:
            negative_prompt = negative_prompt.strip()

        width = int(request.form.get("width", 1024))
        height = int(request.form.get("height", 1024))
        seed = request.form.get("seed")
        num_outputs = int(request.form.get("num_outputs", 1))
        strength = float(request.form.get("strength", 0.75))
        steps = int(request.form.get("steps", ZIMAGE_BASE_DEFAULT_STEPS))
        guidance_scale = float(request.form.get("guidance_scale", ZIMAGE_BASE_GUIDANCE_SCALE))
        filename = request.form.get("filename")

        # Validate dimensions
        if width < 256 or width > 2048 or height < 256 or height > 2048:
            return jsonify({"error": "width and height must be between 256 and 2048"}), 400

        if num_outputs < 1 or num_outputs > MAX_OUTPUTS:
            return jsonify({"error": f"num_outputs must be between 1 and {MAX_OUTPUTS}"}), 400

        if strength < 0.1 or strength > 1.0:
            return jsonify({"error": "strength must be between 0.1 and 1.0"}), 400

        if steps < 10 or steps > 100:
            return jsonify({"error": "steps must be between 10 and 100"}), 400

        if guidance_scale < 1.0 or guidance_scale > 10.0:
            return jsonify({"error": "guidance_scale must be between 1.0 and 10.0"}), 400

        if seed is None or seed == '':
            seed = random.randint(0, 2**31 - 1)
        else:
            seed = int(seed)

        if filename:
            filename = Path(filename).stem
            filename = "".join(c if c.isalnum() or c in "_-" else "_" for c in filename)

        # Save uploaded image
        job_id = str(uuid.uuid4())
        upload_dir = UPLOADS_DIR / job_id
        upload_dir.mkdir(parents=True, exist_ok=True)

        original_filename = image_file.filename
        ext = Path(original_filename).suffix.lower() or '.png'
        if ext not in ['.png', '.jpg', '.jpeg', '.webp']:
            ext = '.png'

        image_path = upload_dir / f"source{ext}"
        image_file.save(str(image_path))

        jobs[job_id] = {
            "status": "queued",
            "progress": f"0/{num_outputs}",
            "images": [],
            "error": None,
            "created_at": datetime.now().isoformat(),
            "prompt": prompt[:200],
            "negative_prompt": negative_prompt[:200] if negative_prompt else None,
            "seed": seed,
            "width": width,
            "height": height,
            "num_outputs": num_outputs,
            "type": "img2img",
            "model": "zimage-base",
            "strength": strength,
            "steps": steps,
            "guidance_scale": guidance_scale,
            "source_image": str(image_path),
        }

        print(f"[{datetime.now().isoformat()}] Job {job_id}: Z-Image Base Img2Img Queued - {num_outputs} image(s), {width}x{height}, strength={strength}, cfg={guidance_scale}, steps={steps}")

        thread = threading.Thread(
            target=generate_img2img_base_worker,
            args=(job_id, prompt, negative_prompt, str(image_path), width, height, seed, num_outputs, strength, steps, guidance_scale, filename),
            daemon=True
        )
        thread.start()

        return jsonify({
            "job_id": job_id,
            "status": "queued",
            "seed": seed,
            "type": "img2img",
            "model": "zimage-base",
        })

    except Exception as e:
        print(f"[{datetime.now().isoformat()}] Error in /generate-img2img-base: {str(e)}")
        return jsonify({"error": str(e)}), 500


@app.route('/generate-zimage-base', methods=['POST'])
def generate_zimage_base():
    """Submit a Z-Image Base generation job (supports CFG and negative prompts)"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400

        prompt = data.get("prompt")
        if not prompt or not isinstance(prompt, str) or not prompt.strip():
            return jsonify({"error": "prompt is required"}), 400

        prompt = prompt.strip()
        negative_prompt = data.get("negative_prompt", "")
        if negative_prompt:
            negative_prompt = negative_prompt.strip()

        width = int(data.get("width", 1024))
        height = int(data.get("height", 1024))
        seed = data.get("seed")
        num_outputs = int(data.get("num_outputs", 1))
        steps = int(data.get("steps", ZIMAGE_BASE_DEFAULT_STEPS))
        guidance_scale = float(data.get("guidance_scale", ZIMAGE_BASE_GUIDANCE_SCALE))
        filename = data.get("filename")

        # Validate dimensions
        if width < 256 or width > 2048 or height < 256 or height > 2048:
            return jsonify({"error": "width and height must be between 256 and 2048"}), 400

        if num_outputs < 1 or num_outputs > MAX_OUTPUTS:
            return jsonify({"error": f"num_outputs must be between 1 and {MAX_OUTPUTS}"}), 400

        # Validate steps (28-50 recommended for base model)
        if steps < 10 or steps > 100:
            return jsonify({"error": "steps must be between 10 and 100 (recommended: 28-50)"}), 400

        # Validate guidance_scale (3.0-5.0 recommended)
        if guidance_scale < 1.0 or guidance_scale > 10.0:
            return jsonify({"error": "guidance_scale must be between 1.0 and 10.0 (recommended: 3.0-5.0)"}), 400

        if seed is None:
            seed = random.randint(0, 2**31 - 1)  # Capped seed range for model compatibility
        else:
            seed = int(seed)

        if filename:
            filename = Path(filename).stem
            filename = "".join(c if c.isalnum() or c in "_-" else "_" for c in filename)

        job_id = str(uuid.uuid4())
        jobs[job_id] = {
            "status": "queued",
            "progress": f"0/{num_outputs}",
            "images": [],
            "error": None,
            "created_at": datetime.now().isoformat(),
            "prompt": prompt[:200],
            "negative_prompt": negative_prompt[:200] if negative_prompt else None,
            "seed": seed,
            "width": width,
            "height": height,
            "num_outputs": num_outputs,
            "steps": steps,
            "guidance_scale": guidance_scale,
            "model": "zimage-base",
        }

        print(f"[{datetime.now().isoformat()}] Job {job_id}: Z-Image Base Queued - {num_outputs} image(s), {width}x{height}, steps={steps}, cfg={guidance_scale}, seed={seed}")

        thread = threading.Thread(
            target=generate_zimage_base_worker,
            args=(job_id, prompt, negative_prompt, width, height, seed, num_outputs, steps, guidance_scale, filename),
            daemon=True
        )
        thread.start()

        return jsonify({
            "job_id": job_id,
            "status": "queued",
            "seed": seed,
            "model": "zimage-base",
            "steps": steps,
            "guidance_scale": guidance_scale,
        })

    except Exception as e:
        print(f"[{datetime.now().isoformat()}] Error in /generate-zimage-base: {str(e)}")
        return jsonify({"error": str(e)}), 500


@app.route('/jobs/<job_id>', methods=['GET'])
def get_job(job_id):
    """Get job status and results"""
    if job_id not in jobs:
        return jsonify({"error": "Job not found"}), 404

    job = jobs[job_id]

    response = {
        "job_id": job_id,
        "status": job["status"],
        "created_at": job["created_at"],
    }

    if job["status"] == "processing":
        response["progress"] = job["progress"]
        # Include step-level progress if available
        if "step_progress" in job:
            response["step_progress"] = job["step_progress"]
            response["step"] = job.get("step", 0)
            response["total_steps"] = job.get("total_steps", 0)
        if "stage" in job:
            response["stage"] = job["stage"]
        response["model_loaded"] = job.get("model_loaded", False)
    elif job["status"] == "completed":
        response["images"] = job["images"]
        response["completed_at"] = job.get("completed_at")
        response["stage"] = "completed"
    elif job["status"] == "failed":
        response["error"] = job["error"]
        response["stage"] = "failed"
    elif job["status"] == "cancelled":
        response["error"] = job.get("error", "Cancelled by user")
        response["stage"] = "cancelled"
    elif job["status"] == "queued":
        response["progress"] = job["progress"]
        response["stage"] = job.get("stage", "queued")

    # Include generation parameters
    response["params"] = {
        "seed": job.get("seed"),
        "width": job.get("width"),
        "height": job.get("height"),
        "num_outputs": job.get("num_outputs"),
    }

    # Include model info if available
    if "model" in job:
        response["model"] = job["model"]

    return jsonify(response)


@app.route('/jobs/<job_id>/image', methods=['GET'])
@app.route('/jobs/<job_id>/image/<int:index>', methods=['GET'])
def get_job_image(job_id, index=0):
    """Download generated image from a completed job.

    Args:
        job_id: The job ID
        index: Image index for multi-output jobs (default 0)

    Returns:
        PNG image bytes with content-type image/png
    """
    if job_id not in jobs:
        return jsonify({"error": "Job not found"}), 404

    job = jobs[job_id]

    if job["status"] != "completed":
        return jsonify({
            "error": f"Job not completed yet (status: {job['status']})"
        }), 400

    images = job.get("images", [])
    if not images:
        return jsonify({"error": "No images in job"}), 404

    if index < 0 or index >= len(images):
        return jsonify({
            "error": f"Image index {index} out of range (0-{len(images)-1})"
        }), 400

    image_path = images[index]

    if not os.path.exists(image_path):
        return jsonify({"error": f"Image file not found: {image_path}"}), 404

    # Read and return the image
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    return Response(image_bytes, mimetype="image/png")


@app.route('/jobs', methods=['GET'])
def list_jobs():
    """List all jobs (optional endpoint for debugging)"""
    job_list = []
    for job_id, job in jobs.items():
        job_list.append({
            "job_id": job_id,
            "status": job["status"],
            "created_at": job["created_at"],
            "num_outputs": job.get("num_outputs", 1),
        })

    # Sort by created_at descending
    job_list.sort(key=lambda x: x["created_at"], reverse=True)

    return jsonify({
        "jobs": job_list[:50],  # Limit to 50 most recent
        "total": len(jobs),
    })


@app.route('/queue-status', methods=['GET'])
def queue_status():
    """Get current GPU queue depth"""
    queued = [jid for jid, j in jobs.items() if j["status"] == "queued"]
    active = [jid for jid, j in jobs.items() if j["status"] == "processing"]
    return jsonify({
        "queue_depth": len(queued),
        "active_jobs": len(active),
        "queued_job_ids": queued,
    })


@app.route('/cancel/<job_id>', methods=['POST'])
def cancel_job(job_id):
    """Cancel a running or pending job"""
    if job_id not in jobs:
        return jsonify({"error": "Job not found"}), 404

    job = jobs[job_id]
    if job["status"] in ("completed", "failed", "cancelled"):
        return jsonify({"error": f"Job already {job['status']}"}), 400

    # Add to cancellation set — the worker callback will pick this up
    cancelled_jobs.add(job_id)
    print(f"[{datetime.now().isoformat()}] Job {job_id}: Cancel requested")

    # If still queued (not yet started), mark immediately
    # Note: do NOT discard from cancelled_jobs here — the worker thread
    # needs the flag when it acquires the GPU semaphore
    if job["status"] == "queued":
        job["status"] = "cancelled"
        job["error"] = "Cancelled by user"

    return jsonify({"status": "cancelling", "job_id": job_id})


@app.route('/upscale', methods=['POST'])
def upscale_image():
    """Upscale an image using Real-ESRGAN (if available)"""
    try:
        from realesrgan import RealESRGANer
        from basicsr.archs.rrdbnet_arch import RRDBNet
    except ImportError:
        return jsonify({"error": "Real-ESRGAN not installed. Run: pip install realesrgan basicsr"}), 501

    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    image_file = request.files['image']
    scale = float(request.form.get("scale", 2.0))

    if scale < 1.5 or scale > 2.5:
        return jsonify({"error": "Scale must be between 1.5 and 2.5"}), 400

    try:
        # Load image
        import numpy as np
        image_data = image_file.read()
        img = Image.open(io.BytesIO(image_data)).convert("RGB")
        img_np = np.array(img)

        # Initialize upscaler (lazy, could be cached)
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
        model_path = os.path.join(os.path.dirname(__file__), "RealESRGAN_x2plus.pth")

        if not os.path.exists(model_path):
            return jsonify({"error": f"Model weights not found at {model_path}. Download RealESRGAN_x2plus.pth"}), 501

        upsampler = RealESRGANer(
            scale=2,
            model_path=model_path,
            model=model,
            device=torch.device("mps"),
            tile=512,
            half=False  # MPS doesn't reliably support FP16 for this
        )

        output, _ = upsampler.enhance(img_np, outscale=scale)

        # Save result
        output_img = Image.fromarray(output)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = OUTPUT_DIR / f"upscaled_{timestamp}.png"
        output_img.save(output_path)

        return jsonify({
            "status": "completed",
            "path": str(output_path),
            "original_size": f"{img.width}x{img.height}",
            "upscaled_size": f"{output_img.width}x{output_img.height}",
            "scale": scale,
        })

    except Exception as e:
        print(f"[{datetime.now().isoformat()}] Upscale error: {str(e)}")
        return jsonify({"error": str(e)}), 500


@app.route('/preload', methods=['POST'])
def preload():
    """Preload the pipeline without generating (optional endpoint)"""
    try:
        if pipeline is not None:
            return jsonify({"status": "already_loaded"})

        print(f"[{datetime.now().isoformat()}] Preloading pipeline...")
        start = time.time()
        load_pipeline()
        elapsed = time.time() - start

        return jsonify({
            "status": "loaded",
            "load_time_seconds": round(elapsed, 1),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/unload', methods=['POST'])
def unload():
    """Unload all pipelines to free GPU memory"""
    global pipeline, img2img_pipeline, zimage_base_pipeline

    # Refuse to unload while generations are in progress
    if _active_generations > 0:
        return jsonify({
            "error": f"Cannot unload: {_active_generations} generation(s) in progress",
            "active_generations": _active_generations,
        }), 409

    with pipeline_lock:
        unloaded = []

        try:
            # Synchronize MPS before moving models off GPU
            if torch.backends.mps.is_available():
                torch.mps.synchronize()

            if pipeline is not None:
                print(f"[{datetime.now().isoformat()}] Unloading text2img pipeline...")
                pipeline.to("cpu")
                del pipeline
                pipeline = None
                unloaded.append("text2img")

            if img2img_pipeline is not None:
                print(f"[{datetime.now().isoformat()}] Unloading img2img pipeline...")
                img2img_pipeline.to("cpu")
                del img2img_pipeline
                img2img_pipeline = None
                unloaded.append("img2img")

            if zimage_base_pipeline is not None:
                print(f"[{datetime.now().isoformat()}] Unloading Z-Image Base pipeline...")
                zimage_base_pipeline.to("cpu")
                del zimage_base_pipeline
                zimage_base_pipeline = None
                unloaded.append("zimage_base")

            if not unloaded:
                return jsonify({"status": "not_loaded"})

            # Force garbage collection
            import gc
            gc.collect()

            # Clear MPS cache if available
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

            print(f"[{datetime.now().isoformat()}] Pipelines unloaded: {unloaded}, GPU memory freed")
            return jsonify({"status": "unloaded", "pipelines": unloaded})

        except Exception as e:
            print(f"[{datetime.now().isoformat()}] Error unloading: {str(e)}")
            return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("=" * 60)
    print("Local Generator Service")
    print("=" * 60)
    print(f"Host: {HOST}")
    print(f"Port: {PORT}")
    print(f"Output Directory: {OUTPUT_DIR}")
    print(f"Z-Image Turbo Model: {MODEL_ID}")
    print(f"Z-Image Base Model: {ZIMAGE_BASE_MODEL_ID}")
    print()
    print("Endpoints:")
    print(f"  GET  http://{HOST}:{PORT}/health")
    print(f"  POST http://{HOST}:{PORT}/generate               (Z-Image Turbo text2img)")
    print(f"  POST http://{HOST}:{PORT}/generate-img2img       (Z-Image Turbo img2img)")
    print(f"  POST http://{HOST}:{PORT}/generate-zimage-base   (Z-Image Base text2img)")
    print(f"  POST http://{HOST}:{PORT}/generate-img2img-base  (Z-Image Base img2img)")
    print(f"  POST http://{HOST}:{PORT}/upscale                (Real-ESRGAN)")
    print(f"  GET  http://{HOST}:{PORT}/jobs/<job_id>")
    print(f"  GET  http://{HOST}:{PORT}/jobs")
    print(f"  POST http://{HOST}:{PORT}/cancel/<job_id>        (cancel running job)")
    print(f"  POST http://{HOST}:{PORT}/preload")
    print(f"  POST http://{HOST}:{PORT}/unload")
    print()
    print("Pipelines will be loaded on first generation request.")
    print("Note: Models are mutually exclusive in memory (auto-swapped).")
    print("=" * 60)

    app.run(host=HOST, port=PORT, debug=False, threaded=True)
