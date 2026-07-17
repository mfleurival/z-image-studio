"""
Z-Image Web Services

This package contains the service layer for the Z-Image web application.
Services handle business logic for LLM enhancement, image generation,
and job management.
"""

from .llm_enhancer import (
    LLMEnhancer,
    EnhancementMode,
    get_enhancer,
)

from .image_processor import (
    preprocess_image,
    get_image_dimensions,
    validate_image,
    round_to_alignment,
    calculate_output_dimensions,
    save_uploaded_image,
)

from .local_generator import (
    LocalGenerator,
    JobStatus as LocalJobStatus,
    GenerationResult,
    StatusResult,
    get_local_generator,
)

from .job_manager import (
    JobManager,
    Job,
    JobStatus,
    GeneratorType,
    CreateJobRequest,
    get_job_manager,
)

from .post_processor import (
    PostProcessor,
    PostProcessConfig,
    get_post_processor,
)

from .runtime_settings import (
    RuntimeSettings,
    get_runtime_settings,
)

from .device_distribution import (
    DeviceDistributionService,
    DeviceTarget,
    GenerationTask,
    get_device_distribution_service,
    get_local_generation_queue,
    get_remote_http_generation_queue,
    get_generation_queue,
)

from .generation_tasks import (
    poll_for_completion,
    run_local_txt2img_task,
    run_zimage_base_task,
    run_local_img2img_task,
    run_img2img_base_task,
    run_remote_http_task,
    run_remote_img2img_task,
)

from .database import (
    DatabaseService,
    get_database,
    hash_prompt,
)

from .ratings_store import (
    RatingsStore,
    get_ratings_store,
)

__all__ = [
    # LLM Enhancer
    "LLMEnhancer",
    "EnhancementMode",
    "get_enhancer",

    # Image Processor
    "preprocess_image",
    "get_image_dimensions",
    "validate_image",
    "round_to_alignment",
    "calculate_output_dimensions",
    "save_uploaded_image",

    # Local Generator
    "LocalGenerator",
    "LocalJobStatus",
    "GenerationResult",
    "StatusResult",
    "get_local_generator",

    # Job Manager
    "JobManager",
    "Job",
    "JobStatus",
    "GeneratorType",
    "CreateJobRequest",
    "get_job_manager",

    # Post Processor
    "PostProcessor",
    "PostProcessConfig",
    "get_post_processor",

    # Runtime Settings
    "RuntimeSettings",
    "get_runtime_settings",

    # Device Distribution + queues
    "DeviceDistributionService",
    "DeviceTarget",
    "GenerationTask",
    "get_device_distribution_service",
    "get_local_generation_queue",
    "get_remote_http_generation_queue",
    "get_generation_queue",

    # Generation Tasks
    "poll_for_completion",
    "run_local_txt2img_task",
    "run_zimage_base_task",
    "run_local_img2img_task",
    "run_img2img_base_task",
    "run_remote_http_task",
    "run_remote_img2img_task",

    # Database
    "DatabaseService",
    "get_database",
    "hash_prompt",

    # Ratings Store (legacy)
    "RatingsStore",
    "get_ratings_store",
]
