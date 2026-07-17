"""
Local Image Generator Service

HTTP client for communicating with the native MPS (Metal Performance Shaders)
image generation service running outside Docker on the host machine.
"""

import httpx
from typing import Any
from dataclasses import dataclass
from enum import Enum


class JobStatus(str, Enum):
    """Status values for generation jobs."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class GenerationResult:
    """Result from a generation request."""
    job_id: str
    status: JobStatus
    message: str | None = None


@dataclass
class StatusResult:
    """Result from a status check."""
    job_id: str
    status: JobStatus
    progress: float | None = None
    result_paths: list[str] | None = None
    error: str | None = None
    metadata: dict[str, Any] | None = None


class LocalGenerator:
    """
    HTTP client for the native MPS image generation service.

    The MPS service runs on the host machine (outside Docker) and provides
    GPU-accelerated image generation using Apple's Metal Performance Shaders.

    Base URL uses host.docker.internal to reach the host from within Docker.
    """

    # Base URL for the native MPS service
    # host.docker.internal resolves to the Docker host machine
    BASE_URL = "http://host.docker.internal:8056"

    # Timeout configuration
    TIMEOUT_CONNECT = 10.0  # Connection timeout
    TIMEOUT_READ = 300.0    # Read timeout (5 min for long generations)

    def __init__(self, base_url: str | None = None):
        """
        Initialize the local generator client.

        Args:
            base_url: Optional override for the service URL
        """
        self.base_url = base_url or self.BASE_URL
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(
                    connect=self.TIMEOUT_CONNECT,
                    read=self.TIMEOUT_READ,
                    write=30.0,
                    pool=10.0
                )
            )
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def generate(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
        num_outputs: int = 1
    ) -> str:
        """
        Submit a new image generation request.

        Args:
            prompt: The text prompt for image generation
            width: Image width in pixels (default 1024)
            height: Image height in pixels (default 1024)
            seed: Random seed for reproducibility (optional)
            num_outputs: Number of images to generate (default 1)

        Returns:
            The job ID for tracking the generation

        Raises:
            RuntimeError: If the request fails
        """
        client = await self._get_client()

        payload = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "num_outputs": num_outputs
        }

        # Only include seed if provided
        if seed is not None:
            payload["seed"] = seed

        try:
            response = await client.post(
                "/generate",
                json=payload,
                headers={"Content-Type": "application/json"}
            )
            response.raise_for_status()

            data = response.json()
            job_id = data.get("job_id")

            if not job_id:
                raise RuntimeError("No job_id in response")

            return job_id

        except httpx.TimeoutException:
            raise RuntimeError(
                f"Connection to MPS service timed out. "
                f"Ensure the service is running at {self.base_url}"
            )
        except httpx.ConnectError:
            raise RuntimeError(
                f"Cannot connect to MPS service at {self.base_url}. "
                f"Ensure the service is running."
            )
        except httpx.HTTPStatusError as e:
            error_detail = ""
            try:
                error_detail = e.response.json().get("detail", e.response.text)
            except Exception:
                error_detail = e.response.text
            raise RuntimeError(
                f"MPS service error ({e.response.status_code}): {error_detail}"
            )

    async def check_status(self, job_id: str) -> dict[str, Any]:
        """
        Check the status of a generation job.

        Args:
            job_id: The job ID to check

        Returns:
            Status dictionary containing:
            - job_id: The job identifier
            - status: Current status (pending/processing/completed/failed)
            - progress: Optional progress percentage (0-100)
            - result_paths: List of generated image paths (if completed)
            - error: Error message (if failed)
            - metadata: Additional job metadata

        Raises:
            RuntimeError: If the status check fails
        """
        client = await self._get_client()

        try:
            response = await client.get(f"/jobs/{job_id}")
            response.raise_for_status()

            data = response.json()

            # Get image paths and convert to web-accessible URLs
            raw_paths = data.get("images", [])
            web_paths = []
            for path in raw_paths:
                # Convert absolute path to web URL
                # /Users/.../outputs/web_jobs/... -> /outputs/web_jobs/...
                if "/outputs/" in path:
                    web_path = "/outputs/" + path.split("/outputs/")[1]
                    web_paths.append(web_path)
                else:
                    web_paths.append(path)

            # Normalize the response
            return {
                "job_id": data.get("job_id", job_id),
                "status": data.get("status", "unknown"),
                "progress": data.get("progress"),
                "result_paths": web_paths,
                "error": data.get("error"),
                "metadata": data.get("params", {}),
                # Step-level progress fields for UI display
                "step": data.get("step"),
                "total_steps": data.get("total_steps"),
                "step_progress": data.get("step_progress"),
                "stage": data.get("stage"),
                "model_loaded": data.get("model_loaded", False),
            }

        except httpx.TimeoutException:
            raise RuntimeError(f"Status check timed out for job {job_id}")
        except httpx.ConnectError:
            raise RuntimeError(
                f"Cannot connect to MPS service at {self.base_url}"
            )
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                raise RuntimeError(f"Job not found: {job_id}")
            raise RuntimeError(
                f"Status check failed ({e.response.status_code}): {e.response.text}"
            )

    async def cancel_job(self, job_id: str) -> bool:
        """
        Attempt to cancel a pending or processing job.

        Args:
            job_id: The job ID to cancel

        Returns:
            True if cancellation was successful

        Raises:
            RuntimeError: If the cancellation fails
        """
        client = await self._get_client()

        try:
            response = await client.post(f"/cancel/{job_id}")
            response.raise_for_status()
            return True

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                raise RuntimeError(f"Job not found: {job_id}")
            raise RuntimeError(
                f"Cancellation failed ({e.response.status_code}): {e.response.text}"
            )

    async def health_check(self) -> dict[str, Any]:
        """
        Check if the MPS service is healthy and responsive.

        Returns:
            Health status dictionary
        """
        client = await self._get_client()

        try:
            response = await client.get("/health", timeout=5.0)
            response.raise_for_status()
            return response.json()

        except Exception as e:
            return {
                "healthy": False,
                "error": str(e)
            }

    async def get_service_info(self) -> dict[str, Any]:
        """
        Get information about the MPS service capabilities.

        Returns:
            Service info dictionary with supported models, limits, etc.
        """
        client = await self._get_client()

        try:
            response = await client.get("/info")
            response.raise_for_status()
            return response.json()

        except Exception:
            # Return default info if endpoint not available
            return {
                "service": "z-image-mps",
                "max_width": 2048,
                "max_height": 2048,
                "max_outputs": 4
            }

    async def unload_model(self) -> bool:
        """
        Unload the Z-Image model to free GPU memory.

        Returns:
            True if unload was successful
        """
        client = await self._get_client()

        try:
            response = await client.post("/unload", timeout=30.0)
            response.raise_for_status()
            return True
        except Exception:
            return False

    async def preload_model(self) -> dict[str, Any]:
        """
        Preload the default pipeline to warm up GPU.

        Returns:
            Dict with status and load time, or error details
        """
        client = await self._get_client()

        try:
            response = await client.post("/preload", timeout=120.0)
            response.raise_for_status()
            return response.json()
        except httpx.TimeoutException:
            return {"status": "error", "error": "Preload timed out"}
        except httpx.ConnectError:
            return {"status": "error", "error": f"Cannot connect to MPS service at {self.base_url}"}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    async def get_queue_status(self) -> dict[str, Any]:
        """
        Get current GPU queue status.

        Returns:
            Dict with queue_depth, active_jobs, and queued_job_ids
        """
        client = await self._get_client()

        try:
            response = await client.get("/queue-status", timeout=5.0)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            return {"queue_depth": 0, "active_jobs": 0, "queued_job_ids": [], "error": str(e)}

    async def generate_img2img(
        self,
        prompt: str,
        image_data: bytes,
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
        num_outputs: int = 1,
        strength: float = 0.75,
        guidance_scale: float | None = None,
        filename: str | None = None
    ) -> str:
        """
        Submit a new image-to-image generation request.

        Args:
            prompt: The text prompt for image generation
            image_data: Source image as bytes
            width: Output width in pixels (default 1024)
            height: Output height in pixels (default 1024)
            seed: Random seed for reproducibility (optional)
            num_outputs: Number of images to generate (default 1)
            strength: Transformation strength 0.0-1.0 (default 0.75)
            guidance_scale: Prompt influence (optional, backend default 3.5)
            filename: Optional filename prefix

        Returns:
            The job ID for tracking the generation

        Raises:
            RuntimeError: If the request fails
        """
        import base64
        client = await self._get_client()

        # Prepare multipart form data
        files = {
            'image': ('source.png', image_data, 'image/png')
        }

        data = {
            'prompt': prompt,
            'width': str(width),
            'height': str(height),
            'num_outputs': str(num_outputs),
            'strength': str(strength)
        }

        if seed is not None:
            data['seed'] = str(seed)

        if guidance_scale is not None:
            data['guidance_scale'] = str(guidance_scale)

        if filename:
            data['filename'] = filename

        try:
            response = await client.post(
                "/generate-img2img",
                files=files,
                data=data
            )
            response.raise_for_status()

            result = response.json()
            job_id = result.get("job_id")

            if not job_id:
                raise RuntimeError("No job_id in response")

            return job_id

        except httpx.TimeoutException:
            raise RuntimeError(
                f"Connection to MPS service timed out. "
                f"Ensure the service is running at {self.base_url}"
            )
        except httpx.ConnectError:
            raise RuntimeError(
                f"Cannot connect to MPS service at {self.base_url}. "
                f"Ensure the service is running."
            )
        except httpx.HTTPStatusError as e:
            error_detail = ""
            try:
                error_detail = e.response.json().get("detail", e.response.text)
            except Exception:
                error_detail = e.response.text
            raise RuntimeError(
                f"MPS service error ({e.response.status_code}): {error_detail}"
            )

    async def generate_zimage_base(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
        num_outputs: int = 1,
        negative_prompt: str | None = None,
        steps: int = 28,
        guidance_scale: float = 4.0,
        filename: str | None = None,
    ) -> str:
        """
        Submit a Z-Image Base generation request (supports CFG and negative prompts).

        Args:
            prompt: The text prompt for image generation
            width: Image width (default 1024)
            height: Image height (default 1024)
            seed: Random seed for reproducibility
            num_outputs: Number of images to generate
            negative_prompt: What to avoid in the image
            steps: Inference steps (28-50 recommended)
            guidance_scale: CFG scale (3.0-5.0 recommended)
            filename: Optional filename prefix

        Returns:
            The job ID for tracking the generation
        """
        client = await self._get_client()

        payload = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "num_outputs": num_outputs,
            "steps": steps,
            "guidance_scale": guidance_scale,
        }

        if seed is not None:
            payload["seed"] = seed
        if negative_prompt:
            payload["negative_prompt"] = negative_prompt
        if filename:
            payload["filename"] = filename

        try:
            response = await client.post(
                "/generate-zimage-base",
                json=payload,
                headers={"Content-Type": "application/json"}
            )
            response.raise_for_status()

            data = response.json()
            job_id = data.get("job_id")

            if not job_id:
                raise RuntimeError("No job_id in response")

            return job_id

        except httpx.TimeoutException:
            raise RuntimeError(
                f"Connection to MPS service timed out. "
                f"Ensure the service is running at {self.base_url}"
            )
        except httpx.ConnectError:
            raise RuntimeError(
                f"Cannot connect to MPS service at {self.base_url}. "
                f"Ensure the service is running."
            )
        except httpx.HTTPStatusError as e:
            error_detail = ""
            try:
                error_detail = e.response.json().get("detail", e.response.text)
            except Exception:
                error_detail = e.response.text
            raise RuntimeError(
                f"MPS service error ({e.response.status_code}): {error_detail}"
            )

    async def generate_img2img_base(
        self,
        prompt: str,
        image_data: bytes,
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
        num_outputs: int = 1,
        strength: float = 0.75,
        negative_prompt: str | None = None,
        steps: int = 28,
        guidance_scale: float = 4.0,
        filename: str | None = None,
    ) -> str:
        """
        Submit a Z-Image Base img2img request (supports CFG and negative prompts).

        Args:
            prompt: The text prompt for image generation
            image_data: Source image as bytes
            width: Output width in pixels
            height: Output height in pixels
            seed: Random seed for reproducibility
            num_outputs: Number of images to generate
            strength: Transformation strength 0.1-1.0
            negative_prompt: What to avoid in the image
            steps: Inference steps (28-50 recommended)
            guidance_scale: CFG scale (3.0-5.0 recommended)
            filename: Optional filename prefix

        Returns:
            The job ID for tracking the generation
        """
        client = await self._get_client()

        files = {
            'image': ('source.png', image_data, 'image/png')
        }

        data = {
            'prompt': prompt,
            'width': str(width),
            'height': str(height),
            'num_outputs': str(num_outputs),
            'strength': str(strength),
            'steps': str(steps),
            'guidance_scale': str(guidance_scale),
        }

        if seed is not None:
            data['seed'] = str(seed)
        if negative_prompt:
            data['negative_prompt'] = negative_prompt
        if filename:
            data['filename'] = filename

        try:
            response = await client.post(
                "/generate-img2img-base",
                files=files,
                data=data
            )
            response.raise_for_status()

            result = response.json()
            job_id = result.get("job_id")

            if not job_id:
                raise RuntimeError("No job_id in response")

            return job_id

        except httpx.TimeoutException:
            raise RuntimeError(
                f"Connection to MPS service timed out. "
                f"Ensure the service is running at {self.base_url}"
            )
        except httpx.ConnectError:
            raise RuntimeError(
                f"Cannot connect to MPS service at {self.base_url}. "
                f"Ensure the service is running."
            )
        except httpx.HTTPStatusError as e:
            error_detail = ""
            try:
                error_detail = e.response.json().get("detail", e.response.text)
            except Exception:
                error_detail = e.response.text
            raise RuntimeError(
                f"MPS service error ({e.response.status_code}): {error_detail}"
            )

    async def upscale_image(
        self,
        image_data: bytes,
        scale: float = 2.0
    ) -> dict[str, Any]:
        """
        Submit an image for AI upscaling via Real-ESRGAN.

        Args:
            image_data: Image file bytes
            scale: Upscale factor (1.5-2.5)

        Returns:
            Dict with status, path, original_size, upscaled_size, scale
        """
        client = await self._get_client()

        files = {
            'image': ('input.png', image_data, 'image/png')
        }
        data = {
            'scale': str(scale)
        }

        try:
            response = await client.post(
                "/upscale",
                files=files,
                data=data
            )
            response.raise_for_status()

            result = response.json()

            # Convert path to web URL if needed
            if result.get("path") and "/outputs/" in result["path"]:
                result["web_path"] = "/outputs/" + result["path"].split("/outputs/")[1]

            return result

        except httpx.TimeoutException:
            raise RuntimeError("Upscale request timed out")
        except httpx.ConnectError:
            raise RuntimeError(
                f"Cannot connect to MPS service at {self.base_url}"
            )
        except httpx.HTTPStatusError as e:
            error_detail = ""
            try:
                error_detail = e.response.json().get("error", e.response.text)
            except Exception:
                error_detail = e.response.text
            raise RuntimeError(f"Upscale error ({e.response.status_code}): {error_detail}")


# Module-level singleton
_generator: LocalGenerator | None = None


def get_local_generator() -> LocalGenerator:
    """Get or create the singleton LocalGenerator instance."""
    global _generator
    if _generator is None:
        _generator = LocalGenerator()
    return _generator
