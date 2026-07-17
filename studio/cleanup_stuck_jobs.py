#!/usr/bin/env python3
"""
Quick script to clean up stuck jobs in the queue.
Run this if jobs are stuck after server restart.

Usage: python cleanup_stuck_jobs.py
"""

import sys
from pathlib import Path

# Add the app to the path
sys.path.insert(0, str(Path(__file__).parent))

from app.services.job_manager import get_job_manager, JobStatus

def main():
    job_manager = get_job_manager()

    active_statuses = {
        JobStatus.PENDING,
        JobStatus.PROCESSING,
        JobStatus.QUEUED,
        JobStatus.ENHANCING,
    }

    # Get all jobs in active states
    stuck_jobs = []
    for status in active_statuses:
        stuck_jobs.extend(job_manager.list_jobs(status=status))

    if not stuck_jobs:
        print("No stuck jobs found!")
        return

    print(f"Found {len(stuck_jobs)} stuck job(s):")
    print("-" * 60)

    for job in stuck_jobs:
        prompt_preview = job.original_prompt[:60] + "..." if job.original_prompt and len(job.original_prompt) > 60 else job.original_prompt
        print(f"  {job.id}: {job.status.value} - {prompt_preview}")

    print("-" * 60)
    response = input(f"Mark all {len(stuck_jobs)} jobs as FAILED? [y/N]: ")

    if response.lower() != 'y':
        print("Cancelled.")
        return

    cleaned_count = 0
    for job in stuck_jobs:
        job_manager.update_job(
            job.id,
            status=JobStatus.FAILED,
            error="Marked as failed during queue cleanup"
        )
        cleaned_count += 1
        print(f"  Marked {job.id} as FAILED")

    print(f"\nDone! Marked {cleaned_count} job(s) as failed.")
    print("You can now restart the server and the jobs page will show them as failed.")
    print("Use the 'Restart' button on any job to re-run it.")

if __name__ == "__main__":
    main()
