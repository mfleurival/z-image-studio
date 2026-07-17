"""
Post-Processing Effects Module (Feature 4.1)

Applies photographic and cinematic post-processing effects to generated images.
Pipeline order follows photography/game engine standards:

    Input Image -> Upscale -> Barrel Distortion -> Chromatic Aberration ->
    Vignette -> Lens Flare -> Sharpening -> Film Grain/Noise

Each effect is independently toggleable and parameterized through PostProcessConfig.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
from PIL import Image, ImageFilter

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class PostProcessConfig:
    """JSON-serializable configuration for the post-processing pipeline.

    Every effect has an ``<effect>_enabled`` boolean gate.  When disabled the
    corresponding processing step is skipped entirely, so there is zero cost
    for unused effects.

    Intensity / parameter ranges are documented inline.  Values outside the
    documented range are clamped internally so callers never need to
    pre-validate.
    """

    # -- Upscale (Lanczos) ---------------------------------------------------
    upscale_enabled: bool = False
    upscale_factor: float = 2.0  # 1.5 - 4.0

    # -- Sharpening ----------------------------------------------------------
    sharpen_enabled: bool = False
    sharpen_intensity: float = 0.5  # 0.0 - 1.0

    # -- Digital Noise -------------------------------------------------------
    noise_enabled: bool = False
    noise_intensity: float = 0.3  # 0.0 - 1.0
    noise_monochrome: bool = False

    # -- Film Grain ----------------------------------------------------------
    grain_enabled: bool = False
    grain_intensity: float = 0.4  # 0.0 - 1.0
    grain_size: int = 2  # 1, 2, or 3
    grain_color_amount: float = 0.3  # 0.0 - 1.0

    # -- Chromatic Aberration ------------------------------------------------
    chromatic_aberration_enabled: bool = False
    chromatic_aberration_intensity: float = 0.5  # 0.0 - 1.0  (legacy / master)
    ca_red_shift: float = 0.0    # -1.0 to 1.0, positive = outward
    ca_green_shift: float = 0.0  # -1.0 to 1.0
    ca_blue_shift: float = 0.0   # -1.0 to 1.0

    # -- Vignette ------------------------------------------------------------
    vignette_enabled: bool = False
    vignette_intensity: float = 0.5  # 0.0 - 1.0
    vignette_radius: float = 0.8  # 0.3 - 1.2
    vignette_softness: float = 0.5  # 0.1 - 1.0

    # -- Barrel Distortion ---------------------------------------------------
    barrel_distortion_enabled: bool = False
    barrel_distortion_strength: float = 0.0  # -1.0 to 1.0

    # -- Lens Flare ----------------------------------------------------------
    lens_flare_enabled: bool = False
    lens_flare_intensity: float = 0.5  # 0.0 - 1.0
    lens_flare_x: float = 0.7  # 0.0 - 1.0 normalised X position
    lens_flare_y: float = 0.3  # 0.0 - 1.0 normalised Y position

    # -- Serialisation helpers -----------------------------------------------

    def to_dict(self) -> dict:
        """Return a plain ``dict`` suitable for JSON serialisation."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PostProcessConfig":
        """Construct a config from a ``dict``, silently ignoring unknown keys."""
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)

    @property
    def has_any_effect(self) -> bool:
        """Return ``True`` if at least one effect is enabled."""
        return any(
            [
                self.upscale_enabled,
                self.sharpen_enabled,
                self.noise_enabled,
                self.grain_enabled,
                self.chromatic_aberration_enabled,
                self.vignette_enabled,
                self.barrel_distortion_enabled,
                self.lens_flare_enabled,
            ]
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clamp(value: float, lo: float, hi: float) -> float:
    """Clamp *value* to the closed interval [lo, hi]."""
    return max(lo, min(hi, value))


def _ensure_rgb(image: Image.Image) -> Image.Image:
    """Convert to RGB if the image is not already in that mode."""
    if image.mode != "RGB":
        return image.convert("RGB")
    return image


# ---------------------------------------------------------------------------
# Post-Processor
# ---------------------------------------------------------------------------


class PostProcessor:
    """Stateless processor that applies the full post-processing pipeline.

    Usage::

        processor = PostProcessor()
        result = processor.apply(image, config)
    """

    # ---- public entry point ------------------------------------------------

    def apply(
        self,
        image: Image.Image,
        config: PostProcessConfig,
        preview: bool = False,
    ) -> Image.Image:
        """Apply the full pipeline to *image*.

        Parameters
        ----------
        image:
            Source PIL image (any mode -- will be converted to RGB).
        config:
            A :class:`PostProcessConfig` controlling which effects run.
        preview:
            When ``True`` the image is processed at half resolution for speed,
            then scaled back up before returning.

        Returns
        -------
        Image.Image
            The processed RGB image.
        """
        if not config.has_any_effect:
            logger.debug("No post-processing effects enabled -- returning original.")
            return image

        image = _ensure_rgb(image)
        original_size: Optional[tuple[int, int]] = None

        # Preview mode: work at half resolution
        if preview:
            original_size = image.size
            half_w = max(1, image.width // 2)
            half_h = max(1, image.height // 2)
            image = image.resize((half_w, half_h), Image.Resampling.LANCZOS)
            logger.debug("Preview mode: downscaled to %dx%d", half_w, half_h)

        # Pipeline order (photography / game-engine standard):
        #   Upscale -> Barrel Distortion -> Chromatic Aberration ->
        #   Vignette -> Lens Flare -> Sharpening -> Film Grain / Noise

        # 0. Upscale (Lanczos resampling)
        if config.upscale_enabled:
            factor = _clamp(config.upscale_factor, 1.5, 4.0)
            new_w = int(image.width * factor)
            new_h = int(image.height * factor)
            logger.debug("Applying upscale (factor=%.1f, %dx%d -> %dx%d)",
                         factor, image.width, image.height, new_w, new_h)
            image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

        # 1. Barrel Distortion
        if config.barrel_distortion_enabled:
            strength = _clamp(config.barrel_distortion_strength, -1.0, 1.0)
            if abs(strength) > 1e-6:
                logger.debug("Applying barrel distortion (strength=%.3f)", strength)
                image = self.apply_barrel_distortion(image, strength)

        # 2. Chromatic Aberration
        if config.chromatic_aberration_enabled:
            r_shift = _clamp(config.ca_red_shift, -1.0, 1.0)
            g_shift = _clamp(config.ca_green_shift, -1.0, 1.0)
            b_shift = _clamp(config.ca_blue_shift, -1.0, 1.0)
            # If no per-channel values set, fall back to legacy intensity
            if abs(r_shift) < 1e-6 and abs(g_shift) < 1e-6 and abs(b_shift) < 1e-6:
                intensity = _clamp(config.chromatic_aberration_intensity, 0.0, 1.0)
                r_shift = intensity
                b_shift = -intensity
            if abs(r_shift) > 1e-6 or abs(g_shift) > 1e-6 or abs(b_shift) > 1e-6:
                logger.debug("Applying chromatic aberration (R=%.3f, G=%.3f, B=%.3f)",
                             r_shift, g_shift, b_shift)
                image = self.apply_chromatic_aberration(image, r_shift, g_shift, b_shift)

        # 3. Vignette
        if config.vignette_enabled:
            intensity = _clamp(config.vignette_intensity, 0.0, 1.0)
            if intensity > 1e-6:
                logger.debug("Applying vignette (intensity=%.3f)", intensity)
                radius = _clamp(config.vignette_radius, 0.3, 1.2)
                softness = _clamp(config.vignette_softness, 0.1, 1.0)
                image = self.apply_vignette(image, intensity, radius, softness)

        # 4. Lens Flare
        if config.lens_flare_enabled:
            intensity = _clamp(config.lens_flare_intensity, 0.0, 1.0)
            if intensity > 1e-6:
                logger.debug("Applying lens flare (intensity=%.3f)", intensity)
                lf_x = _clamp(config.lens_flare_x, 0.0, 1.0)
                lf_y = _clamp(config.lens_flare_y, 0.0, 1.0)
                image = self.apply_lens_flare(image, intensity, lf_x, lf_y)

        # 5. Sharpening
        if config.sharpen_enabled:
            intensity = _clamp(config.sharpen_intensity, 0.0, 1.0)
            if intensity > 1e-6:
                logger.debug("Applying sharpening (intensity=%.3f)", intensity)
                image = self.apply_sharpening(image, intensity)

        # 6. Film Grain
        if config.grain_enabled:
            intensity = _clamp(config.grain_intensity, 0.0, 1.0)
            if intensity > 1e-6:
                logger.debug("Applying film grain (intensity=%.3f)", intensity)
                grain_size = max(1, min(3, config.grain_size))
                color_amount = _clamp(config.grain_color_amount, 0.0, 1.0)
                image = self.apply_film_grain(image, intensity, grain_size, color_amount)

        # 7. Digital Noise
        if config.noise_enabled:
            intensity = _clamp(config.noise_intensity, 0.0, 1.0)
            if intensity > 1e-6:
                logger.debug("Applying noise (intensity=%.3f, mono=%s)", intensity, config.noise_monochrome)
                image = self.apply_noise(image, intensity, config.noise_monochrome)

        # Restore original size if we were in preview mode
        if preview and original_size is not None:
            image = image.resize(original_size, Image.Resampling.LANCZOS)
            logger.debug("Preview mode: upscaled back to %dx%d", *original_size)

        return image

    # ---- individual effects ------------------------------------------------

    @staticmethod
    def apply_sharpening(image: Image.Image, intensity: float) -> Image.Image:
        """Apply unsharp-mask sharpening.

        Parameters
        ----------
        image:
            RGB PIL image.
        intensity:
            Sharpening strength in ``[0, 1]``.
        """
        percent = int(intensity * 150)
        if percent <= 0:
            return image
        return image.filter(
            ImageFilter.UnsharpMask(radius=2, percent=percent, threshold=3)
        )

    @staticmethod
    def apply_noise(
        image: Image.Image,
        intensity: float,
        monochrome: bool,
    ) -> Image.Image:
        """Add gaussian additive noise.

        Parameters
        ----------
        image:
            RGB PIL image.
        intensity:
            Noise amplitude in ``[0, 1]``.
        monochrome:
            If ``True`` the same noise value is used across all channels.
        """
        arr = np.array(image, dtype=np.float32)

        if monochrome:
            noise = np.random.normal(0, intensity * 25, arr.shape[:2])
            noise = np.stack([noise] * 3, axis=-1)
        else:
            noise = np.random.normal(0, intensity * 25, arr.shape)

        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, "RGB")

    @staticmethod
    def apply_film_grain(
        image: Image.Image,
        intensity: float,
        grain_size: int,
        color_amount: float,
    ) -> Image.Image:
        """Apply realistic film grain with luminance-weighted masking.

        Grain is generated at reduced resolution then up-scaled to create
        the characteristic *clumping* look of analogue film.

        Parameters
        ----------
        image:
            RGB PIL image.
        intensity:
            Grain strength in ``[0, 1]``.
        grain_size:
            Clump factor (1 = fine, 3 = coarse).
        color_amount:
            How much colour variation the grain carries (``0`` = fully
            monochrome grain, ``1`` = full per-channel variation).
        """
        w, h = image.size
        grain_w = max(1, w // grain_size)
        grain_h = max(1, h // grain_size)

        # Generate low-resolution grain pattern
        grain_raw = np.random.normal(0, 1, (grain_h, grain_w))
        grain_scaled = np.clip(grain_raw * 127.5 + 127.5, 0, 255).astype(np.uint8)
        grain_img = Image.fromarray(grain_scaled, "L")
        grain_img = grain_img.resize((w, h), Image.Resampling.BILINEAR)

        # Normalise grain to [-1, 1]
        grain_arr = (np.array(grain_img, dtype=np.float32) - 127.5) / 127.5

        # Luminance-weighted mask: peaks in midtones, falls off in
        # highlights and deep shadows -- mimics real film response.
        luminance = np.array(image.convert("L"), dtype=np.float32) / 255.0
        mask = 1.0 - np.abs(luminance - 0.5) * 2.0  # 0 at extremes, 1 at mid

        arr = np.array(image, dtype=np.float32)
        for c in range(3):
            # First channel (red / luma reference) gets full intensity;
            # other channels are scaled by *color_amount*.
            channel_intensity = intensity * (1.0 if c == 0 else color_amount)
            arr[:, :, c] += grain_arr * mask * channel_intensity * 40.0

        arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, "RGB")

    @staticmethod
    def apply_chromatic_aberration(
        image: Image.Image,
        r_shift: float,
        g_shift: float,
        b_shift: float,
    ) -> Image.Image:
        """Simulate chromatic aberration with per-channel radial scaling.

        Each channel is independently scaled relative to the image centre.
        Positive values zoom the channel *in* (outward displacement at edges),
        negative values zoom *out* (inward displacement).  Edge pixels are
        replicated to avoid black border artifacts.

        Parameters
        ----------
        image:
            RGB PIL image.
        r_shift, g_shift, b_shift:
            Per-channel displacement in ``[-1, 1]``.  The actual scale factor
            applied is ``1 + shift * 0.015`` (up to ~1.5 % zoom at max).
        """
        arr = np.array(image, dtype=np.uint8)
        h, w = arr.shape[:2]
        result = np.empty_like(arr)

        for ch_idx, shift in enumerate((r_shift, g_shift, b_shift)):
            channel = arr[:, :, ch_idx]
            if abs(shift) < 1e-6:
                result[:, :, ch_idx] = channel
                continue

            scale = 1.0 + shift * 0.015
            # Pad the channel by replicating edge pixels so we never sample
            # outside the image bounds.
            pad = max(4, int(max(w, h) * abs(shift) * 0.02) + 2)
            padded = np.pad(channel, pad, mode="edge")

            # Build sampling coordinates that map back into the padded array.
            # Centre of the padded image:
            cx = (w - 1) / 2.0 + pad
            cy = (h - 1) / 2.0 + pad

            # Output pixel grid in padded coordinates
            oy = np.arange(h, dtype=np.float32) + pad
            ox = np.arange(w, dtype=np.float32) + pad

            # Scale coordinates from centre
            sy = cy + (oy - cy) * scale
            sx = cx + (ox - cx) * scale

            # Nearest-neighbour sampling (fast, artifact-free at this scale)
            iy = np.clip(np.round(sy).astype(np.int32), 0, padded.shape[0] - 1)
            ix = np.clip(np.round(sx).astype(np.int32), 0, padded.shape[1] - 1)

            result[:, :, ch_idx] = padded[np.ix_(iy, ix)]

        return Image.fromarray(result, "RGB")

    @staticmethod
    def apply_vignette(
        image: Image.Image,
        intensity: float,
        radius: float,
        softness: float,
    ) -> Image.Image:
        """Apply a smooth radial vignette darkening.

        Parameters
        ----------
        image:
            RGB PIL image.
        intensity:
            Maximum darkening at the edges in ``[0, 1]``.
        radius:
            Normalised radius controlling where fall-off starts.
        softness:
            Width of the fall-off transition.
        """
        w, h = image.size
        Y, X = np.ogrid[:h, :w]
        cx, cy = w / 2.0, h / 2.0

        # Elliptical distance normalised by radius
        dist = np.sqrt(
            (X - cx) ** 2 / (cx * radius) ** 2
            + (Y - cy) ** 2 / (cy * radius) ** 2
        )

        # Smooth ramp from 1 (centre) to (1 - intensity) (edges)
        falloff = np.clip((dist - (1.0 - softness)) / softness, 0.0, 1.0)
        vignette = 1.0 - falloff * intensity

        arr = np.array(image, dtype=np.float32)
        arr *= vignette[:, :, np.newaxis]
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, "RGB")

    @staticmethod
    def apply_barrel_distortion(
        image: Image.Image,
        strength: float,
    ) -> Image.Image:
        """Apply Brown-Conrady barrel / pincushion distortion.

        Parameters
        ----------
        image:
            RGB PIL image.
        strength:
            Distortion coefficient in ``[-1, 1]``.  Positive values produce
            barrel distortion; negative values produce pincushion.
        """
        try:
            from scipy.ndimage import map_coordinates
        except ImportError:
            logger.warning(
                "scipy is not installed -- skipping barrel distortion. "
                "Install it with: pip install scipy"
            )
            return image

        arr = np.array(image)
        h, w = arr.shape[:2]
        cx, cy = w / 2.0, h / 2.0

        Y, X = np.mgrid[:h, :w]
        X_norm = (X - cx) / cx
        Y_norm = (Y - cy) / cy
        r = np.sqrt(X_norm ** 2 + Y_norm ** 2)

        # Brown-Conrady: r_distorted = r * (1 + k1 * r^2)
        k1 = strength * 0.3
        r_dist = r * (1.0 + k1 * r ** 2)
        # Avoid division-by-zero at the exact centre pixel
        r_safe = np.where(r > 0, r, 1.0)
        scale = np.where(r > 0, r_dist / r_safe, 1.0)

        X_new = X_norm * scale * cx + cx
        Y_new = Y_norm * scale * cy + cy

        result = np.zeros_like(arr)
        for c in range(arr.shape[2]):
            result[:, :, c] = map_coordinates(
                arr[:, :, c],
                [Y_new, X_new],
                order=1,
                mode="reflect",
            )

        return Image.fromarray(result, "RGB")

    @staticmethod
    def apply_lens_flare(
        image: Image.Image,
        intensity: float,
        x: float,
        y: float,
    ) -> Image.Image:
        """Add a procedural lens flare with ghost reflections.

        Parameters
        ----------
        image:
            RGB PIL image.
        intensity:
            Flare brightness in ``[0, 1]``.
        x, y:
            Normalised light-source position (``0``--``1``).
        """
        arr = np.array(image, dtype=np.float32)
        h, w = arr.shape[:2]

        fx = int(x * w)
        fy = int(y * h)

        Y, X = np.ogrid[:h, :w]

        # Main glow centred on the flare position
        dist_main = np.sqrt(
            (X.astype(np.float64) - fx) ** 2
            + (Y.astype(np.float64) - fy) ** 2
        )
        sigma_main = w * 0.1
        glow = np.exp(-(dist_main ** 2) / (sigma_main ** 2)) * intensity * 200.0

        # Ghost reflection: reflected through the frame centre
        cx, cy = w // 2, h // 2
        ghost_x = 2 * cx - fx
        ghost_y = 2 * cy - fy
        dist_ghost = np.sqrt(
            (X.astype(np.float64) - ghost_x) ** 2
            + (Y.astype(np.float64) - ghost_y) ** 2
        )
        sigma_ghost = w * 0.05
        ghost = np.exp(-(dist_ghost ** 2) / (sigma_ghost ** 2)) * intensity * 80.0

        flare = glow + ghost  # combined additive light

        # Warm-tinted additive blend (R > G > B)
        arr[:, :, 0] += (flare * 1.0).astype(np.float32)
        arr[:, :, 1] += (flare * 0.9).astype(np.float32)
        arr[:, :, 2] += (flare * 0.7).astype(np.float32)

        arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, "RGB")


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_processor: PostProcessor | None = None


def get_post_processor() -> PostProcessor:
    """Return (and lazily create) the module-level :class:`PostProcessor`."""
    global _processor
    if _processor is None:
        _processor = PostProcessor()
    return _processor
