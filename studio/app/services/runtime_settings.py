"""
Runtime Settings Service

Provides runtime-configurable settings that persist to /data/settings.json.
Falls back to config.py defaults when no override exists.
"""

import json
import logging
import tempfile
import threading
from pathlib import Path
from urllib.parse import urlparse

from ..config import settings as app_settings

logger = logging.getLogger(__name__)

SETTINGS_FILE = Path("/data/settings.json")
# Fallback for local development (outside Docker)
SETTINGS_FILE_LOCAL = Path(__file__).parent.parent.parent / "data" / "settings.json"


class RuntimeSettings:
    """
    Thread-safe runtime settings that persist to disk.

    Reads/writes /data/settings.json. Falls back to config.py defaults
    if the file doesn't exist or a key is missing.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._settings: dict = {}
        self._load()

    def _get_settings_path(self) -> Path:
        """Return the settings file path, preferring the container path."""
        if SETTINGS_FILE.parent.exists():
            return SETTINGS_FILE
        # Ensure local dev directory exists
        SETTINGS_FILE_LOCAL.parent.mkdir(parents=True, exist_ok=True)
        return SETTINGS_FILE_LOCAL

    def _load(self) -> None:
        """Load settings from disk."""
        path = self._get_settings_path()
        try:
            if path.exists():
                with open(path, "r") as f:
                    self._settings = json.load(f)
                logger.info(f"Loaded runtime settings from {path}")
            else:
                self._settings = {}
                logger.info("No runtime settings file found, using defaults")
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"Failed to load settings from {path}: {e}")
            self._settings = {}

    def _save(self) -> None:
        """Atomically write settings to disk."""
        path = self._get_settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Write to temp file then rename for atomic operation
            fd, tmp_path = tempfile.mkstemp(
                dir=str(path.parent), suffix=".tmp"
            )
            try:
                with open(fd, "w") as f:
                    json.dump(self._settings, f, indent=2)
                Path(tmp_path).replace(path)
            except Exception:
                Path(tmp_path).unlink(missing_ok=True)
                raise
            logger.info(f"Saved runtime settings to {path}")
        except OSError as e:
            logger.error(f"Failed to save settings to {path}: {e}")
            raise

    @property
    def lmstudio_url(self) -> str:
        """Get the LM Studio base URL (e.g. 'http://host.docker.internal:1234')."""
        with self._lock:
            return self._settings.get("lmstudio_url", app_settings.LMSTUDIO_API_BASE)

    @lmstudio_url.setter
    def lmstudio_url(self, value: str) -> None:
        with self._lock:
            self._settings["lmstudio_url"] = value
            self._save()

    def get_lmstudio_host(self) -> str:
        """
        Get the LM Studio host:port string for the lmstudio SDK.
        Strips the scheme (http://) since the SDK expects just host:port.
        """
        url = self.lmstudio_url
        parsed = urlparse(url)
        if parsed.hostname:
            port = parsed.port or 1234
            return f"{parsed.hostname}:{port}"
        # Already in host:port format
        return url.replace("http://", "").replace("https://", "")

    def get_lmstudio_base_url(self) -> str:
        """Get the full LM Studio base URL with scheme."""
        url = self.lmstudio_url
        if not url.startswith("http"):
            return f"http://{url}"
        return url

    def get_all(self) -> dict:
        """Return all current settings."""
        with self._lock:
            return {
                "lmstudio_url": self._settings.get(
                    "lmstudio_url", app_settings.LMSTUDIO_API_BASE
                ),
            }

    def update(self, **kwargs) -> None:
        """Update one or more settings and persist."""
        with self._lock:
            for key, value in kwargs.items():
                if value is not None:
                    self._settings[key] = value
            self._save()


# Module-level singleton
_runtime_settings: RuntimeSettings | None = None
_singleton_lock = threading.Lock()


def get_runtime_settings() -> RuntimeSettings:
    """Get or create the singleton RuntimeSettings instance."""
    global _runtime_settings
    if _runtime_settings is None:
        with _singleton_lock:
            if _runtime_settings is None:
                _runtime_settings = RuntimeSettings()
    return _runtime_settings
