"""
Ratings Store Service

Persists per-image and per-prompt ratings to a JSON file.
"""

import hashlib
import json
import logging
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

RATINGS_FILE = Path("/data/ratings.json")
RATINGS_FILE_LOCAL = Path(__file__).parent.parent.parent / "data" / "ratings.json"


def hash_prompt(prompt: str) -> str:
    """Create a stable hash for a prompt string."""
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()


class RatingsStore:
    """
    Thread-safe ratings store that persists to disk.

    Structure:
    {
        "images": {
            "<image_path>": {"image_rating": 4, "favorite": true, "retry": false, ...}
        },
        "prompts": {
            "<prompt_hash>": {"prompt_rating": 5, ...}
        }
    }
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ratings: dict[str, Any] = {"images": {}, "prompts": {}}
        self._path = self._get_ratings_path()
        self._load()

    def _get_ratings_path(self) -> Path:
        if RATINGS_FILE.parent.exists():
            return RATINGS_FILE
        RATINGS_FILE_LOCAL.parent.mkdir(parents=True, exist_ok=True)
        return RATINGS_FILE_LOCAL

    def _load(self) -> None:
        path = self._path
        try:
            if path.exists():
                with open(path, "r") as f:
                    self._ratings = json.load(f)
                logger.info(f"Loaded ratings from {path}")
            else:
                self._ratings = {"images": {}, "prompts": {}}
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"Failed to load ratings from {path}: {e}")
            self._ratings = {"images": {}, "prompts": {}}

    def _save(self) -> None:
        path = self._get_ratings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
            try:
                with open(fd, "w") as f:
                    json.dump(self._ratings, f, indent=2)
                Path(tmp_path).replace(path)
            except Exception:
                Path(tmp_path).unlink(missing_ok=True)
                raise
        except OSError as e:
            logger.error(f"Failed to save ratings to {path}: {e}")
            raise

    def get_image(self, image_path: str) -> dict[str, Any]:
        with self._lock:
            return dict(self._ratings.get("images", {}).get(image_path, {}))

    def get_prompt(self, prompt_hash: str) -> dict[str, Any]:
        with self._lock:
            return dict(self._ratings.get("prompts", {}).get(prompt_hash, {}))

    def set_image(
        self,
        image_path: str,
        image_rating: Optional[int] = None,
        favorite: Optional[bool] = None,
        retry: Optional[bool] = None,
        tags: Optional[list[str]] = None,
        notes: Optional[str] = None,
    ) -> dict[str, Any]:
        with self._lock:
            entry = dict(self._ratings.get("images", {}).get(image_path, {}))
            if image_rating is not None:
                entry["image_rating"] = image_rating
            if favorite is not None:
                entry["favorite"] = favorite
            if retry is not None:
                entry["retry"] = retry
            if tags is not None:
                entry["tags"] = tags
            if notes is not None:
                entry["notes"] = notes
            entry["updated_at"] = datetime.utcnow().isoformat()
            self._ratings.setdefault("images", {})[image_path] = entry
            self._save()
            return dict(entry)

    def set_prompt(
        self,
        prompt_hash: str,
        prompt_rating: Optional[int] = None,
        tags: Optional[list[str]] = None,
        notes: Optional[str] = None,
        prompt_text: Optional[str] = None,
    ) -> dict[str, Any]:
        with self._lock:
            entry = dict(self._ratings.get("prompts", {}).get(prompt_hash, {}))
            if prompt_rating is not None:
                entry["prompt_rating"] = prompt_rating
            if tags is not None:
                entry["tags"] = tags
            if notes is not None:
                entry["notes"] = notes
            if prompt_text:
                entry["prompt"] = prompt_text
            entry["updated_at"] = datetime.utcnow().isoformat()
            self._ratings.setdefault("prompts", {})[prompt_hash] = entry
            self._save()
            return dict(entry)


_ratings_store: Optional[RatingsStore] = None


def get_ratings_store() -> RatingsStore:
    global _ratings_store
    if _ratings_store is None:
        _ratings_store = RatingsStore()
    return _ratings_store
