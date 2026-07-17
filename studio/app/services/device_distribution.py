"""
Device Distribution Service

Central service for device selection and queue management for image generation tasks.
Provides a shared service that both the API router and startup wiring can use to
route jobs to this machine (local) or to remote HTTP generation engines.
"""

import asyncio
import logging
import threading
from dataclasses import dataclass, field
from typing import Callable, Any

from .runtime_settings import get_runtime_settings

logger = logging.getLogger(__name__)


@dataclass
class GenerationTask:
    """A generation job queued for sequential processing."""
    job_id: str
    task_fn: Callable
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class DeviceTarget:
    """Target device information for routing a generation task."""
    target_type: str      # "local" | "remote_http"
    device_id: str | None = None  # None for local
    queue_name: str = "local"     # "local" | "remote_http"

    @property
    def is_local(self) -> bool:
        return self.target_type == "local"

    @property
    def is_remote_http(self) -> bool:
        return self.target_type == "remote_http"


class DeviceDistributionService:
    """
    Central service for device selection and queue management.

    Provides:
    - Device selection logic (auto, round-robin, specific device)
    - Queue management for local and remote HTTP generation
    - Thread-safe round-robin counter for load distribution
    """

    def __init__(self):
        """Initialize the device distribution service."""
        # Lazy-initialized queues
        self._local_queue: asyncio.Queue | None = None
        self._remote_http_queue: asyncio.Queue | None = None

        # Thread-safe round-robin counter
        self._device_counter: int = 0
        self._lock = threading.Lock()

    def get_local_queue(self) -> asyncio.Queue:
        """Get the queue for local (this machine) generation tasks."""
        if self._local_queue is None:
            self._local_queue = asyncio.Queue()
        return self._local_queue

    def get_remote_http_queue(self) -> asyncio.Queue:
        """Get the queue for remote HTTP generation tasks."""
        if self._remote_http_queue is None:
            self._remote_http_queue = asyncio.Queue()
        return self._remote_http_queue

    def get_queue(self, device_target: DeviceTarget) -> asyncio.Queue:
        """Get the appropriate queue for a device target."""
        if device_target.target_type == "remote_http":
            return self.get_remote_http_queue()
        return self.get_local_queue()

    def select_device(self, target_spec: str) -> DeviceTarget:
        """
        Select a device based on the target specification.

        Args:
            target_spec: Target device specification. Options:
                - "local" or "local_m4": Use this machine
                - "auto": Round-robin across local + all enabled remote devices
                - "remote_only": Round-robin across remote devices only
                - "remote:<device_id>": Specific remote HTTP device
                - "remote_multi:<id1>,<id2>,...": Round-robin across specific devices
                - "auto_selected:<id1>,<id2>,...": Round-robin across selected devices (may include "local")

        Returns:
            DeviceTarget with routing information
        """
        if target_spec in ("local", "local_m4"):
            return DeviceTarget(
                target_type="local",
                device_id=None,
                queue_name="local"
            )

        if target_spec == "auto":
            target_type, device_id = self._select_auto_device(include_local=True)
            return DeviceTarget(
                target_type=target_type,
                device_id=device_id,
                queue_name="remote_http" if target_type == "remote_http" else "local"
            )

        if target_spec == "remote_only":
            target_type, device_id = self._select_auto_device(include_local=False)
            return DeviceTarget(
                target_type=target_type,
                device_id=device_id,
                queue_name="remote_http" if target_type == "remote_http" else "local"
            )

        if target_spec.startswith("remote:"):
            device_id = target_spec.split(":", 1)[1]
            return DeviceTarget(
                target_type="remote_http",
                device_id=device_id,
                queue_name="remote_http"
            )

        if target_spec.startswith("remote_multi:"):
            selected_ids = target_spec.split(":", 1)[1].split(",")
            target_type, device_id = self._select_from_device_list(selected_ids, include_local=False)
            return DeviceTarget(
                target_type=target_type,
                device_id=device_id,
                queue_name="remote_http" if target_type == "remote_http" else "local"
            )

        if target_spec.startswith("auto_selected:"):
            selected_ids = target_spec.split(":", 1)[1].split(",")
            include_local = "local" in selected_ids
            remote_ids = [d for d in selected_ids if d != "local"]
            target_type, device_id = self._select_from_device_list(remote_ids, include_local=include_local)
            return DeviceTarget(
                target_type=target_type,
                device_id=device_id,
                queue_name="remote_http" if target_type == "remote_http" else "local"
            )

        # Unknown spec: default to local (this machine)
        return DeviceTarget(
            target_type="local",
            device_id=None,
            queue_name="local"
        )

    def _select_auto_device(self, include_local: bool = True) -> tuple[str, str | None]:
        """
        Select next device in round-robin for auto distribution.

        Args:
            include_local: If True, includes this machine in rotation.
                          If False, only rotates across remote devices.

        Returns:
            (target_type, device_id) tuple
        """
        # Get all enabled HTTP devices
        devices = get_runtime_settings().get_enabled_devices(device_type="http")

        # Build list of options
        options = []
        if include_local:
            options.append(("local", None))  # Local is first when included

        for device in devices:
            options.append(("remote_http", device["id"]))

        # Fallback: if no remote devices and remote-only mode, use local
        if len(options) == 0:
            return "local", None

        # If only one option, just return it
        if len(options) == 1:
            return options[0]

        with self._lock:
            self._device_counter += 1
            idx = self._device_counter % len(options)

        return options[idx]

    def _select_from_device_list(self, device_ids: list[str], include_local: bool = False) -> tuple[str, str | None]:
        """
        Select next device in round-robin from a SPECIFIC list of device IDs.

        This respects user's checkbox selections rather than using all enabled devices.

        Args:
            device_ids: List of remote device IDs to rotate through (user-selected)
            include_local: If True, includes this machine in rotation.

        Returns:
            (target_type, device_id) tuple
        """
        # Build list of options from user-selected devices only
        options = []
        if include_local:
            options.append(("local", None))

        # Only add remote devices that are in the user's selection AND are enabled
        enabled_devices = get_runtime_settings().get_enabled_devices(device_type="http")
        enabled_ids = {d["id"] for d in enabled_devices}

        for device_id in device_ids:
            if device_id in enabled_ids:
                options.append(("remote_http", device_id))

        # Fallback: if no valid devices, use local
        if len(options) == 0:
            logger.warning(f"No valid devices in selection {device_ids}, falling back to local")
            return "local", None

        # If only one option, just return it
        if len(options) == 1:
            return options[0]

        with self._lock:
            self._device_counter += 1
            idx = self._device_counter % len(options)

        return options[idx]

    async def enqueue_task(
        self,
        job_id: str,
        task_fn: Callable,
        kwargs: dict[str, Any],
        device_target: DeviceTarget
    ) -> None:
        """
        Enqueue a generation task to the appropriate queue.

        Args:
            job_id: The job ID
            task_fn: The async function to execute
            kwargs: Arguments to pass to the task function
            device_target: Target device information

        Returns:
            None
        """
        queue = self.get_queue(device_target)
        task = GenerationTask(
            job_id=job_id,
            task_fn=task_fn,
            kwargs=kwargs
        )

        logger.info(
            f"Enqueueing job {job_id} to {device_target.queue_name} queue "
            f"(device: {device_target.device_id or 'local'}, queue size before: {queue.qsize()})"
        )

        await queue.put(task)

        logger.info(
            f"Job {job_id} added to {device_target.queue_name} queue "
            f"(queue size after: {queue.qsize()})"
        )


# Module-level singleton
_service: DeviceDistributionService | None = None


def get_device_distribution_service() -> DeviceDistributionService:
    """Get or create the singleton DeviceDistributionService instance."""
    global _service
    if _service is None:
        _service = DeviceDistributionService()
    return _service


# Convenience functions for backwards compatibility

def get_local_generation_queue() -> asyncio.Queue:
    """Get the queue for local (this machine) generation tasks."""
    return get_device_distribution_service().get_local_queue()


def get_remote_http_generation_queue() -> asyncio.Queue:
    """Get the queue for remote HTTP generation tasks."""
    return get_device_distribution_service().get_remote_http_queue()


def get_generation_queue() -> asyncio.Queue:
    """Legacy function - returns local queue for backwards compatibility."""
    return get_local_generation_queue()
