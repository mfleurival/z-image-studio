"""
Pydantic models for Z-Image Web application.
Defines request/response schemas and data models.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class JobStatus(str, Enum):
    """Status states for image generation jobs."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class LLMProvider(str, Enum):
    """Available LLM providers for prompt enhancement."""
    QWEN = "qwen"
    GEMINI = "gemini"


class TargetDevice(str, Enum):
    """Target device for image generation."""
    LOCAL = "local"
    REMOTE = "remote"


class GenerationRequest(BaseModel):
    """Request model for image generation."""

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="The prompt describing the image to generate"
    )
    target: TargetDevice = Field(
        default=TargetDevice.LOCAL,
        description="Target device: 'local' for local GPU or 'remote' for cloud API"
    )
    aspect_ratio: str = Field(
        default="1:1",
        description="Aspect ratio for the generated image (e.g., '16:9', '1:1', '9:16')"
    )
    seed: Optional[int] = Field(
        default=None,
        ge=0,
        description="Random seed for reproducible generation. None for random seed."
    )
    num_outputs: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Number of images to generate (1-10)"
    )
    strength: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Generation strength/guidance scale (0.0-1.0)"
    )
    filename: Optional[str] = Field(
        default=None,
        max_length=255,
        description="Optional custom filename for the generated image"
    )

    @field_validator("aspect_ratio")
    @classmethod
    def validate_aspect_ratio(cls, v: str) -> str:
        """Validate aspect ratio format."""
        valid_ratios = [
            # Large (1280px max)
            "1:1", "16:9", "9:16", "4:3", "3:4", "5:4", "4:5", "3:2", "2:3", "21:9", "9:21", "32:9", "9:32",
            # Medium (1024px max)
            "1:1_md", "16:9_md", "9:16_md", "4:3_md", "3:4_md", "5:4_md", "4:5_md",
            # Small (768px max)
            "1:1_sm", "16:9_sm", "9:16_sm",
        ]
        if v not in valid_ratios:
            raise ValueError(
                f"Invalid aspect ratio: {v}. Must be one of: {valid_ratios}"
            )
        return v

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, v: Optional[str]) -> Optional[str]:
        """Validate filename doesn't contain path separators."""
        if v is not None:
            if "/" in v or "\\" in v:
                raise ValueError("Filename cannot contain path separators")
            # Remove any potentially dangerous characters
            dangerous_chars = ["<", ">", ":", '"', "|", "?", "*"]
            for char in dangerous_chars:
                if char in v:
                    raise ValueError(f"Filename cannot contain '{char}'")
        return v


class EnhanceRequest(BaseModel):
    """Request model for prompt enhancement using LLM."""

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="The prompt to enhance"
    )
    llm_provider: LLMProvider = Field(
        default=LLMProvider.QWEN,
        description="LLM provider to use: 'qwen' (local) or 'gemini' (cloud)"
    )


class EnhanceResponse(BaseModel):
    """Response model for prompt enhancement."""

    original_prompt: str = Field(description="The original input prompt")
    enhanced_prompt: str = Field(description="The enhanced prompt")
    provider: str = Field(description="The LLM provider used")


class Job(BaseModel):
    """Model representing an image generation job."""

    id: str = Field(
        ...,
        description="Unique job identifier (UUID)"
    )
    status: JobStatus = Field(
        default=JobStatus.PENDING,
        description="Current status of the job"
    )
    prompt: str = Field(
        ...,
        description="The generation prompt"
    )
    target: TargetDevice = Field(
        ...,
        description="Target device for generation"
    )
    settings: Dict[str, Any] = Field(
        default_factory=dict,
        description="Generation settings (aspect_ratio, seed, num_outputs, strength, etc.)"
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Timestamp when the job was created"
    )
    completed_at: Optional[datetime] = Field(
        default=None,
        description="Timestamp when the job completed (success or failure)"
    )
    result_paths: List[str] = Field(
        default_factory=list,
        description="List of paths to generated images"
    )
    error: Optional[str] = Field(
        default=None,
        description="Error message if the job failed"
    )

    def mark_processing(self) -> None:
        """Mark the job as processing."""
        self.status = JobStatus.PROCESSING

    def mark_completed(self, result_paths: List[str]) -> None:
        """Mark the job as completed with results."""
        self.status = JobStatus.COMPLETED
        self.result_paths = result_paths
        self.completed_at = datetime.utcnow()

    def mark_failed(self, error: str) -> None:
        """Mark the job as failed with error message."""
        self.status = JobStatus.FAILED
        self.error = error
        self.completed_at = datetime.utcnow()

    @property
    def is_terminal(self) -> bool:
        """Check if job is in a terminal state (completed or failed)."""
        return self.status in (JobStatus.COMPLETED, JobStatus.FAILED)

    @property
    def duration_seconds(self) -> Optional[float]:
        """Calculate job duration in seconds if completed."""
        if self.completed_at is None:
            return None
        return (self.completed_at - self.created_at).total_seconds()


class JobResponse(BaseModel):
    """Response model for job creation/status."""

    job: Job
    message: str = Field(default="", description="Optional status message")


class JobListResponse(BaseModel):
    """Response model for listing jobs."""

    jobs: List[Job]
    total: int = Field(description="Total number of jobs")


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""

    status: str = Field(default="healthy")
    app_name: str
    version: str = Field(default="1.0.0")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class AspectRatioInfo(BaseModel):
    """Information about an aspect ratio."""

    ratio: str
    width: int
    height: int


class AspectRatiosResponse(BaseModel):
    """Response model for aspect ratios endpoint."""

    m4: List[AspectRatioInfo]
    m2: List[AspectRatioInfo]
