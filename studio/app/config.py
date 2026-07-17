"""
Configuration settings for Z-Image Web application.
Uses pydantic-settings for environment variable management.
"""

from functools import lru_cache
from typing import Dict, Tuple
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # API Endpoints
    LMSTUDIO_API_BASE: str = "http://host.docker.internal:1234"
    GEMINI_API_KEY: str = ""
    LOCAL_GENERATOR_URL: str = "http://host.docker.internal:8056"

    # File Paths
    OUTPUT_DIR: str = "/outputs"

    # Application Settings
    APP_NAME: str = "Z-Image Web"
    DEBUG: bool = False

    @property
    def aspect_ratios_m4(self) -> Dict[str, Tuple[int, int]]:
        """
        Aspect ratios for M4 (Apple Silicon M4).
        All dimensions divisible by 32.
        Returns dict mapping ratio name to (width, height) tuple.
        """
        return {
            # 2K Ultra sizes (max 2048) - Z-Image Base only
            "1:1_2k": (2048, 2048),
            "16:9_2k": (2048, 1152),
            "9:16_2k": (1152, 2048),
            "4:3_2k": (2048, 1536),
            "3:4_2k": (1536, 2048),
            "2:1_2k": (2048, 1024),
            "1:2_2k": (1024, 2048),
            # Large sizes (max 1536) - NEW tier
            "1:1_lg": (1536, 1536),
            "16:9_lg": (1536, 864),
            "9:16_lg": (864, 1536),
            "4:3_lg": (1536, 1152),
            "3:4_lg": (1152, 1536),
            "2:1_lg": (1536, 768),
            "1:2_lg": (768, 1536),
            # Medium sizes (max 1280) - was Large
            "1:1_md": (1280, 1280),
            "16:9_md": (1280, 720),
            "9:16_md": (720, 1280),
            "4:3_md": (1280, 960),
            "3:4_md": (960, 1280),
            "5:4_md": (1280, 1024),
            "4:5_md": (1024, 1280),
            "3:2_md": (1248, 832),
            "2:3_md": (832, 1248),
            "2:1_md": (1280, 640),
            "1:2_md": (640, 1280),
            # Small sizes (max 1024) - was Medium
            "1:1_sm": (1024, 1024),
            "16:9_sm": (1024, 576),
            "9:16_sm": (576, 1024),
            "4:3_sm": (1024, 768),
            "3:4_sm": (768, 1024),
            "5:4_sm": (1024, 832),
            "4:5_sm": (832, 1024),
            "3:2_sm": (1024, 672),
            "2:3_sm": (672, 1024),
            "2:1_sm": (1024, 512),
            "1:2_sm": (512, 1024),
        }

    @property
    def aspect_ratios_m2(self) -> Dict[str, Tuple[int, int]]:
        """
        Aspect ratios for M2 (Apple Silicon M2) - max dimension 1024,
        to manage memory on M2 chips.
        All dimensions divisible by 32.
        Returns dict mapping ratio name to (width, height) tuple.
        """
        return {
            # 2K Ultra sizes (max 2048) - for remote devices that support it
            "1:1_2k": (2048, 2048),
            "16:9_2k": (2048, 1152),
            "9:16_2k": (1152, 2048),
            "4:3_2k": (2048, 1536),
            "3:4_2k": (1536, 2048),
            "2:1_2k": (2048, 1024),
            "1:2_2k": (1024, 2048),
            # Large sizes (max 1536)
            "1:1_lg": (1536, 1536),
            "16:9_lg": (1536, 864),
            "9:16_lg": (864, 1536),
            "4:3_lg": (1536, 1152),
            "3:4_lg": (1152, 1536),
            "2:1_lg": (1536, 768),
            "1:2_lg": (768, 1536),
            # Medium sizes (max 1280)
            "1:1_md": (1280, 1280),
            "16:9_md": (1280, 720),
            "9:16_md": (720, 1280),
            "4:3_md": (1280, 960),
            "3:4_md": (960, 1280),
            "5:4_md": (1280, 1024),
            "4:5_md": (1024, 1280),
            "3:2_md": (1248, 832),
            "2:3_md": (832, 1248),
            "2:1_md": (1280, 640),
            "1:2_md": (640, 1280),
            # Small sizes (max 1024)
            "1:1_sm": (1024, 1024),
            "16:9_sm": (1024, 576),
            "9:16_sm": (576, 1024),
            "4:3_sm": (1024, 768),
            "3:4_sm": (768, 1024),
            "5:4_sm": (1024, 832),
            "4:5_sm": (832, 1024),
            "3:2_sm": (1024, 672),
            "2:3_sm": (672, 1024),
            "2:1_sm": (1024, 512),
            "1:2_sm": (512, 1024),
        }

    # Alias properties for backward compatibility with existing routers
    @property
    def M4_ASPECT_RATIOS(self) -> Dict[str, Tuple[int, int]]:
        """Alias for aspect_ratios_m4 for backward compatibility."""
        return self.aspect_ratios_m4

    @property
    def M2_ASPECT_RATIOS(self) -> Dict[str, Tuple[int, int]]:
        """Alias for aspect_ratios_m2 for backward compatibility."""
        return self.aspect_ratios_m2

    def get_aspect_ratio_dimensions(
        self,
        ratio: str,
        chip: str = "m4"
    ) -> Tuple[int, int]:
        """
        Get dimensions for a given aspect ratio and chip type.

        Args:
            ratio: Aspect ratio string (e.g., "16:9", "1:1")
            chip: Chip type ("m4" or "m2")

        Returns:
            Tuple of (width, height)

        Raises:
            ValueError: If ratio or chip is not supported
        """
        ratios = self.aspect_ratios_m4 if chip.lower() == "m4" else self.aspect_ratios_m2

        if ratio not in ratios:
            raise ValueError(
                f"Unsupported aspect ratio: {ratio}. "
                f"Supported ratios: {list(ratios.keys())}"
            )

        return ratios[ratio]

    def get_all_aspect_ratios(self) -> Dict[str, Dict[str, Tuple[int, int]]]:
        """
        Get all aspect ratios for both chip types.

        Returns:
            Dict with 'm4' and 'm2' keys containing their respective ratios
        """
        return {
            "m4": self.aspect_ratios_m4,
            "m2": self.aspect_ratios_m2,
        }


@lru_cache
def get_settings() -> Settings:
    """
    Get cached settings instance.
    Uses lru_cache to ensure settings are only loaded once.
    """
    return Settings()


# Convenience export for direct import
settings = get_settings()
