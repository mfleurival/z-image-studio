#!/usr/bin/env python3
"""
Validation tests for the device distribution refactoring.
Run with: python test_refactoring.py
"""

import asyncio
import sys
from unittest.mock import MagicMock, AsyncMock, patch

# Add the app directory to the path
sys.path.insert(0, '.')


def test_device_distribution_imports():
    """Test that device distribution module imports correctly."""
    print("Testing device_distribution imports...", end=" ")
    from app.services.device_distribution import (
        DeviceDistributionService,
        DeviceTarget,
        GenerationTask,
        get_device_distribution_service,
        get_local_generation_queue,
        get_remote_http_generation_queue,
        get_generation_queue,
    )
    assert DeviceDistributionService is not None
    assert DeviceTarget is not None
    assert GenerationTask is not None
    print("OK")


def test_generation_tasks_imports():
    """Test that generation tasks module imports correctly."""
    print("Testing generation_tasks imports...", end=" ")
    from app.services.generation_tasks import (
        poll_for_completion,
        run_local_txt2img_task,
        run_zimage_base_task,
        run_flux_task,
        run_local_img2img_task,
        run_local_inpaint_task,
        run_local_outpaint_task,
        run_remote_http_task,
        run_remote_obsidian_task,
    )
    assert callable(poll_for_completion)
    assert callable(run_local_txt2img_task)
    assert callable(run_zimage_base_task)
    print("OK")


def test_services_init_exports():
    """Test that services __init__ exports all new symbols."""
    print("Testing services/__init__.py exports...", end=" ")
    from app.services import (
        DeviceDistributionService,
        DeviceTarget,
        GenerationTask,
        get_device_distribution_service,
        get_local_generation_queue,
        get_remote_http_generation_queue,
        get_generation_queue,
        run_local_txt2img_task,
        run_zimage_base_task,
        run_local_img2img_task,
        run_local_inpaint_task,
        run_local_outpaint_task,
        run_remote_http_task,
        run_remote_obsidian_task,
    )
    print("OK")


def test_workflow_models_target_device():
    """Test that WorkflowRunInputs has target_device field."""
    print("Testing WorkflowRunInputs.target_device...", end=" ")
    from app.services.workflow_models import WorkflowRunInputs

    # Test default value
    inputs = WorkflowRunInputs()
    assert inputs.target_device == "local", f"Expected 'local', got '{inputs.target_device}'"

    # Test custom value
    inputs2 = WorkflowRunInputs(target_device="auto")
    assert inputs2.target_device == "auto"

    # Test serialization
    data = inputs2.to_dict()
    assert "target_device" in data
    assert data["target_device"] == "auto"

    # Test deserialization
    inputs3 = WorkflowRunInputs.from_dict({"target_device": "remote:m3"})
    assert inputs3.target_device == "remote:m3"
    print("OK")


def test_device_distribution_service_singleton():
    """Test that device distribution service is a singleton."""
    print("Testing DeviceDistributionService singleton...", end=" ")
    from app.services.device_distribution import get_device_distribution_service

    service1 = get_device_distribution_service()
    service2 = get_device_distribution_service()
    assert service1 is service2, "Service should be a singleton"
    print("OK")


def test_device_target_dataclass():
    """Test DeviceTarget dataclass properties."""
    print("Testing DeviceTarget properties...", end=" ")
    from app.services.device_distribution import DeviceTarget

    # Local target
    local = DeviceTarget(target_type="local", device_id=None, queue_name="local")
    assert local.is_local is True
    assert local.is_remote_http is False

    # Remote HTTP target
    remote = DeviceTarget(target_type="remote_http", device_id="m3", queue_name="remote_http")
    assert remote.is_local is False
    assert remote.is_remote_http is True
    print("OK")


def test_device_selection_local():
    """Test device selection for local target."""
    print("Testing device selection (local)...", end=" ")
    from app.services.device_distribution import get_device_distribution_service

    service = get_device_distribution_service()
    target = service.select_device("local")

    assert target.target_type == "local"
    assert target.device_id is None
    assert target.queue_name == "local"
    print("OK")


def test_device_selection_local_m4():
    """Test device selection for local_m4 target."""
    print("Testing device selection (local_m4)...", end=" ")
    from app.services.device_distribution import get_device_distribution_service

    service = get_device_distribution_service()
    target = service.select_device("local_m4")

    assert target.target_type == "local"
    assert target.device_id is None
    print("OK")


def test_device_selection_remote_specific():
    """Test device selection for specific remote device."""
    print("Testing device selection (remote:device_id)...", end=" ")
    from app.services.device_distribution import get_device_distribution_service

    service = get_device_distribution_service()
    target = service.select_device("remote:my_device")

    assert target.target_type == "remote_http"
    assert target.device_id == "my_device"
    assert target.queue_name == "remote_http"
    print("OK")


def test_generation_task_dataclass():
    """Test GenerationTask dataclass."""
    print("Testing GenerationTask dataclass...", end=" ")
    from app.services.device_distribution import GenerationTask

    async def dummy_task(**kwargs):
        pass

    task = GenerationTask(
        job_id="test_123",
        task_fn=dummy_task,
        kwargs={"prompt": "test", "width": 512}
    )

    assert task.job_id == "test_123"
    assert task.task_fn is dummy_task
    assert task.kwargs == {"prompt": "test", "width": 512}
    print("OK")


def test_queue_retrieval():
    """Test queue retrieval functions."""
    print("Testing queue retrieval...", end=" ")
    from app.services.device_distribution import (
        get_device_distribution_service,
        get_local_generation_queue,
        get_remote_http_generation_queue,
        get_generation_queue,
    )
    import asyncio

    # Get queues
    local_queue = get_local_generation_queue()
    remote_queue = get_remote_http_generation_queue()
    legacy_queue = get_generation_queue()

    assert local_queue is not None
    assert remote_queue is not None
    assert legacy_queue is local_queue, "Legacy queue should be same as local queue"

    # Test service queue retrieval
    service = get_device_distribution_service()
    assert service.get_local_queue() is local_queue
    assert service.get_remote_http_queue() is remote_queue
    print("OK")


def test_workflow_manager_no_api_import():
    """Test that workflow_manager doesn't import from api.py anymore."""
    print("Testing workflow_manager imports...", end=" ")
    import ast

    with open("app/services/workflow_manager.py", "r") as f:
        source = f.read()

    tree = ast.parse(source)

    # Check all imports
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module and "routers.api" in node.module:
                raise AssertionError(f"workflow_manager.py still imports from routers.api: {node.module}")

    print("OK")


def test_api_imports_from_services():
    """Test that api.py imports from services."""
    print("Testing api.py service imports...", end=" ")
    # This will fail if imports are broken
    from app.routers.api import (
        get_device_distribution_service,
        get_local_generation_queue,
        GenerationTask,
        run_zimage_base_task,
        run_local_img2img_task,
        run_local_inpaint_task,
        run_local_outpaint_task,
        run_remote_http_task,
    )
    print("OK")


async def test_enqueue_task():
    """Test enqueueing a task."""
    print("Testing enqueue_task...", end=" ")
    from app.services.device_distribution import (
        get_device_distribution_service,
        DeviceTarget,
    )

    service = get_device_distribution_service()

    # Create a mock task function
    mock_fn = AsyncMock()

    # Enqueue to local queue
    device_target = DeviceTarget(target_type="local", device_id=None, queue_name="local")
    await service.enqueue_task(
        job_id="test_job_1",
        task_fn=mock_fn,
        kwargs={"test": "value"},
        device_target=device_target
    )

    # Check queue has the task
    queue = service.get_local_queue()
    assert queue.qsize() >= 1, f"Queue should have at least 1 task, has {queue.qsize()}"

    # Retrieve and verify the task
    task = await asyncio.wait_for(queue.get(), timeout=1.0)
    assert task.job_id == "test_job_1"
    assert task.kwargs == {"test": "value"}
    queue.task_done()

    print("OK")


def run_tests():
    """Run all tests."""
    print("\n" + "="*60)
    print("Running refactoring validation tests...")
    print("="*60 + "\n")

    tests = [
        test_device_distribution_imports,
        test_generation_tasks_imports,
        test_services_init_exports,
        test_workflow_models_target_device,
        test_device_distribution_service_singleton,
        test_device_target_dataclass,
        test_device_selection_local,
        test_device_selection_local_m4,
        test_device_selection_remote_specific,
        test_generation_task_dataclass,
        test_queue_retrieval,
        test_workflow_manager_no_api_import,
        test_api_imports_from_services,
    ]

    async_tests = [
        test_enqueue_task,
    ]

    passed = 0
    failed = 0

    # Run sync tests
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"FAILED: {e}")
            failed += 1

    # Run async tests
    for test in async_tests:
        try:
            asyncio.run(test())
            passed += 1
        except Exception as e:
            print(f"FAILED: {e}")
            failed += 1

    print("\n" + "="*60)
    print(f"Results: {passed} passed, {failed} failed")
    print("="*60)

    return failed == 0


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
