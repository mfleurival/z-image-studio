"""
Image Preprocessing Service

Provides image preprocessing functions for image-to-image generation.
Handles resizing, format conversion, and dimension validation.
"""

import io
import logging
from pathlib import Path
from typing import Tuple

from PIL import Image

logger = logging.getLogger(__name__)

# Default constraints
DEFAULT_MAX_DIMENSION = 1280
MIN_DIMENSION = 256
ALIGNMENT = 64  # DiT models require dimensions divisible by 64


def preprocess_image(
    image_data: bytes,
    max_dimension: int = DEFAULT_MAX_DIMENSION,
    target_size: Tuple[int, int] | None = None
) -> bytes:
    """
    Preprocess an image for image-to-image generation.

    Operations:
    1. Convert to RGB (removes alpha channel)
    2. Resize to fit within max_dimension (maintaining aspect ratio)
    3. Round dimensions to nearest multiple of 64 (DiT requirement)
    4. Return as PNG bytes

    Args:
        image_data: Raw image bytes (any format PIL can read)
        max_dimension: Maximum width or height (default 1280)
        target_size: Optional exact target size (width, height)

    Returns:
        Preprocessed image as PNG bytes
    """
    try:
        # Open image from bytes
        img = Image.open(io.BytesIO(image_data))
        original_size = img.size

        # Convert to RGB (removes alpha, handles various color modes)
        if img.mode != 'RGB':
            img = img.convert('RGB')

        # Handle EXIF orientation if present
        img = _fix_orientation(img)

        if target_size:
            # Use exact target size (rounded to alignment)
            new_width = round_to_alignment(target_size[0])
            new_height = round_to_alignment(target_size[1])
        else:
            # Calculate new dimensions maintaining aspect ratio
            new_width, new_height = _calculate_resize_dimensions(
                img.width, img.height, max_dimension
            )

        # Resize if dimensions changed
        if (new_width, new_height) != img.size:
            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            logger.info(f"Resized image from {original_size} to {img.size}")

        # Convert to PNG bytes
        buffer = io.BytesIO()
        img.save(buffer, format='PNG', optimize=True)
        return buffer.getvalue()

    except Exception as e:
        logger.error(f"Failed to preprocess image: {e}")
        raise ValueError(f"Image preprocessing failed: {e}")


def get_image_dimensions(image_data: bytes) -> Tuple[int, int]:
    """
    Get image dimensions without fully decoding the image.

    Args:
        image_data: Raw image bytes

    Returns:
        Tuple of (width, height)
    """
    try:
        img = Image.open(io.BytesIO(image_data))
        return img.size
    except Exception as e:
        logger.error(f"Failed to get image dimensions: {e}")
        raise ValueError(f"Cannot read image: {e}")


def validate_image(image_data: bytes) -> dict:
    """
    Validate an image and return its properties.

    Args:
        image_data: Raw image bytes

    Returns:
        Dictionary with image properties
    """
    try:
        img = Image.open(io.BytesIO(image_data))
        return {
            "valid": True,
            "width": img.width,
            "height": img.height,
            "format": img.format,
            "mode": img.mode,
            "size_bytes": len(image_data)
        }
    except Exception as e:
        return {
            "valid": False,
            "error": str(e)
        }


def round_to_alignment(value: int, alignment: int = ALIGNMENT) -> int:
    """
    Round a dimension to the nearest multiple of alignment.

    Args:
        value: Original dimension
        alignment: Required alignment (default 64 for DiT)

    Returns:
        Aligned dimension
    """
    return max(MIN_DIMENSION, ((value + alignment // 2) // alignment) * alignment)


def _calculate_resize_dimensions(
    width: int,
    height: int,
    max_dimension: int
) -> Tuple[int, int]:
    """
    Calculate new dimensions maintaining aspect ratio.

    Ensures both dimensions are within max_dimension and aligned.

    Args:
        width: Original width
        height: Original height
        max_dimension: Maximum allowed dimension

    Returns:
        Tuple of (new_width, new_height)
    """
    # Calculate scaling factor
    scale = min(max_dimension / width, max_dimension / height, 1.0)

    # Apply scale
    new_width = int(width * scale)
    new_height = int(height * scale)

    # Round to alignment
    new_width = round_to_alignment(new_width)
    new_height = round_to_alignment(new_height)

    return new_width, new_height


def _fix_orientation(img: Image.Image) -> Image.Image:
    """
    Fix image orientation based on EXIF data.

    Mobile devices often store images rotated with orientation metadata.

    Args:
        img: PIL Image object

    Returns:
        Correctly oriented image
    """
    try:
        from PIL import ExifTags

        # Get EXIF orientation tag
        for orientation in ExifTags.TAGS.keys():
            if ExifTags.TAGS[orientation] == 'Orientation':
                break

        exif = img._getexif()
        if exif is None:
            return img

        orientation_value = exif.get(orientation)

        if orientation_value == 2:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        elif orientation_value == 3:
            img = img.rotate(180)
        elif orientation_value == 4:
            img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        elif orientation_value == 5:
            img = img.rotate(-90, expand=True).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        elif orientation_value == 6:
            img = img.rotate(-90, expand=True)
        elif orientation_value == 7:
            img = img.rotate(90, expand=True).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        elif orientation_value == 8:
            img = img.rotate(90, expand=True)

        return img
    except Exception:
        # If EXIF processing fails, return original image
        return img


def calculate_output_dimensions(
    source_width: int,
    source_height: int,
    target_aspect_ratio: str | None = None,
    max_dimension: int = DEFAULT_MAX_DIMENSION
) -> Tuple[int, int]:
    """
    Calculate output dimensions for img2img based on source and target settings.

    If target_aspect_ratio is provided, uses that ratio.
    Otherwise, maintains source aspect ratio.

    Args:
        source_width: Source image width
        source_height: Source image height
        target_aspect_ratio: Target aspect ratio (e.g., "16:9", "1:1")
        max_dimension: Maximum allowed dimension

    Returns:
        Tuple of (output_width, output_height)
    """
    if target_aspect_ratio:
        # Parse aspect ratio
        try:
            w_ratio, h_ratio = map(int, target_aspect_ratio.split(':'))
            aspect = w_ratio / h_ratio
        except (ValueError, ZeroDivisionError):
            logger.warning(f"Invalid aspect ratio '{target_aspect_ratio}', using source")
            aspect = source_width / source_height
    else:
        aspect = source_width / source_height

    # Calculate dimensions that fit within max_dimension
    if aspect >= 1:
        # Landscape or square
        output_width = min(max_dimension, source_width)
        output_height = int(output_width / aspect)
    else:
        # Portrait
        output_height = min(max_dimension, source_height)
        output_width = int(output_height * aspect)

    # Ensure within max_dimension
    if output_width > max_dimension:
        output_width = max_dimension
        output_height = int(output_width / aspect)
    if output_height > max_dimension:
        output_height = max_dimension
        output_width = int(output_height * aspect)

    # Round to alignment
    output_width = round_to_alignment(output_width)
    output_height = round_to_alignment(output_height)

    return output_width, output_height


async def save_uploaded_image(
    image_data: bytes,
    save_path: Path,
    preprocess: bool = True,
    max_dimension: int = DEFAULT_MAX_DIMENSION
) -> Path:
    """
    Save an uploaded image, optionally preprocessing it.

    Args:
        image_data: Raw image bytes
        save_path: Path to save the image
        preprocess: Whether to preprocess the image
        max_dimension: Maximum dimension if preprocessing

    Returns:
        Path to the saved image
    """
    if preprocess:
        image_data = preprocess_image(image_data, max_dimension)

    # Ensure directory exists
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Save the image
    with open(save_path, 'wb') as f:
        f.write(image_data)

    logger.info(f"Saved uploaded image to {save_path}")
    return save_path
