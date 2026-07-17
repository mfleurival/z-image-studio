"""
LLM Prompt Enhancement Service

Provides prompt enhancement capabilities using either Qwen (local) or Gemini (cloud).
Enhances user prompts for optimal Z-Image-Turbo generation with specialized modes.
"""

import asyncio
import logging
import os
from enum import Enum
from pathlib import Path
from typing import Literal

import lmstudio as lms

logger = logging.getLogger(__name__)


class EnhancementMode(str, Enum):
    """Enhancement modes for specialized prompt optimization."""
    GENERAL = "general"
    PORTRAIT = "portrait"
    LANDSCAPE = "landscape"
    STREET = "street"
    STUDIO = "studio"
    ILLUSTRATION = "illustration"
    INFOGRAPHIC = "infographic"
    TRANSFORM = "transform"

# Optional: Gemini support
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

from .runtime_settings import get_runtime_settings


class LLMEnhancer:
    """
    Enhances prompts using LLM services for better image generation results.

    Supports two providers:
    - Qwen: Local LLM via lmstudio SDK (URL configured in runtime settings)
    - Gemini: Google's Gemini 2.0 Flash model via google-generativeai

    Supports multiple enhancement modes:
    - general: Balanced enhancement (default)
    - portrait: Portrait photography focus
    - landscape: Landscape/nature photography focus
    - street: Street photography focus
    - illustration: Art/illustration style
    - infographic: Text rendering and infographics
    """

    GEMINI_MODEL = "gemini-2.0-flash"

    # Default model to use in LMStudio (matches downloaded model)
    QWEN_MODEL_ID = "qwen3-coder-reap-25b-a3b_moe"

    # Vision model for image-aware prompt enhancement
    QWEN_VL_MODEL_ID = "qwen3-vl-reap-24b-a3b"

    # Auto-unload delay in seconds (handled by SDK TTL, kept for reference)
    UNLOAD_DELAY_SECONDS = 30

    # Paths for system prompts
    PROMPTS_DIR_CONTAINER = Path("/app/prompts")
    PROMPTS_DIR_LOCAL = Path(__file__).parent.parent.parent / "prompts"

    # Mode to filename mapping
    MODE_PROMPT_FILES = {
        EnhancementMode.GENERAL: "system_prompt.txt",
        EnhancementMode.PORTRAIT: "mode_portrait.txt",
        EnhancementMode.LANDSCAPE: "mode_landscape.txt",
        EnhancementMode.STREET: "mode_street.txt",
        EnhancementMode.STUDIO: "mode_studio.txt",
        EnhancementMode.ILLUSTRATION: "mode_illustration.txt",
        EnhancementMode.INFOGRAPHIC: "mode_infographic.txt",
        EnhancementMode.TRANSFORM: "mode_transform.txt",
    }

    # Track lmstudio default client configuration (SDK only allows one call)
    _lms_configured_host: str | None = None

    def __init__(self):
        """Initialize the LLM enhancer."""
        self._system_prompts: dict[EnhancementMode, str] = {}
        self._gemini_models: dict[EnhancementMode, any] = {}

    def _ensure_lms_default_client(self) -> None:
        """Configure the lmstudio default client exactly once.

        The lmstudio SDK raises an error if configure_default_client() is
        called more than once. This method guards against that by tracking
        whether the client has already been configured. Uses try/except as
        a secondary guard against thread race conditions.
        """
        host = self._get_lmstudio_host()
        if LLMEnhancer._lms_configured_host is None:
            try:
                lms.configure_default_client(host)
                LLMEnhancer._lms_configured_host = host
                logger.info(f"Configured lmstudio default client for {host}")
            except Exception:
                # Another thread already configured it between our check and call
                LLMEnhancer._lms_configured_host = host
        elif LLMEnhancer._lms_configured_host != host:
            logger.warning(
                f"LM Studio host changed from {LLMEnhancer._lms_configured_host} to {host}, "
                f"but the lmstudio SDK default client is already locked to the original host. "
                f"Restart the web server to apply the new host."
            )

    def get_system_prompt(self, mode: EnhancementMode = EnhancementMode.GENERAL) -> str:
        """Get the system prompt for a specific mode, loading and caching as needed."""
        if mode not in self._system_prompts:
            self._system_prompts[mode] = self._load_system_prompt(mode)
        return self._system_prompts[mode]

    @property
    def system_prompt(self) -> str:
        """Backward-compatible property for general mode system prompt."""
        return self.get_system_prompt(EnhancementMode.GENERAL)

    def _load_system_prompt(self, mode: EnhancementMode = EnhancementMode.GENERAL) -> str:
        """Load the system prompt from file for the specified mode."""
        filename = self.MODE_PROMPT_FILES.get(mode, "system_prompt.txt")

        # Try container path first
        container_path = self.PROMPTS_DIR_CONTAINER / filename
        if container_path.exists():
            return container_path.read_text().strip()

        # Fall back to local development path
        local_path = self.PROMPTS_DIR_LOCAL / filename
        if local_path.exists():
            return local_path.read_text().strip()

        # Fall back to general mode if specific mode file not found
        if mode != EnhancementMode.GENERAL:
            logger.warning(f"Mode prompt file not found for {mode}, falling back to general")
            return self._load_system_prompt(EnhancementMode.GENERAL)

        # Default system prompt if file not found
        return self._get_default_system_prompt()

    def _get_default_system_prompt(self) -> str:
        """Return the default system prompt for prompt enhancement."""
        return """You are an expert prompt engineer specializing in enhancing prompts for Z-Image-Turbo, a state-of-the-art image generation model.

Your task is to transform user prompts into detailed, optimized prompts that will produce the best possible images.

Guidelines for optimal prompts:
1. LENGTH: Aim for 600-1600 characters. This is the sweet spot for Z-Image-Turbo.
2. NATURAL LANGUAGE: Write in flowing, descriptive prose rather than comma-separated tags.
3. CAMERA DETAILS: Include specific camera settings when appropriate:
   - Lens type (wide-angle, telephoto, macro, fisheye)
   - Focal length (24mm, 50mm, 85mm, 200mm)
   - Aperture (f/1.4, f/2.8, f/8, f/16)
   - Camera model for style (Canon 5D, Sony A7, Hasselblad, etc.)
4. LIGHTING: Describe lighting conditions in detail:
   - Type (natural, studio, ambient, dramatic)
   - Direction (backlit, side-lit, front-lit, rim lighting)
   - Quality (soft, harsh, diffused, specular)
   - Time of day for natural light (golden hour, blue hour, midday)
5. COMPOSITION: Mention composition elements:
   - Framing (close-up, medium shot, wide shot)
   - Angle (eye-level, low angle, bird's eye view)
   - Depth of field (shallow, deep, selective focus)
6. STYLE & MOOD: Define the artistic style and emotional tone:
   - Art style (photorealistic, cinematic, painterly)
   - Mood (serene, dramatic, mysterious, joyful)
   - Color palette (warm, cool, muted, vibrant)
7. DETAILS: Add specific details that bring the image to life:
   - Textures (smooth, rough, glossy, matte)
   - Materials (fabric, metal, glass, organic)
   - Environmental elements (weather, particles, reflections)

IMPORTANT:
- Maintain the core intent and subject of the original prompt
- Do not add NSFW or inappropriate content
- Output ONLY the enhanced prompt, no explanations or preamble
- Keep the enhanced prompt as a single flowing paragraph"""

    async def enhance_prompt(
        self,
        prompt: str,
        provider: Literal["qwen", "gemini"] = "qwen",
        mode: EnhancementMode | str = EnhancementMode.GENERAL,
        image_data: bytes | None = None,
    ) -> str:
        """
        Enhance a prompt using the specified LLM provider and enhancement mode.

        Args:
            prompt: The original user prompt to enhance
            provider: Either "qwen" for local LLM or "gemini" for Google's API
            mode: Enhancement mode (general, portrait, landscape, street, illustration, infographic, transform)
            image_data: Optional source image bytes for vision-based enhancement (transform mode)

        Returns:
            The enhanced prompt string

        Raises:
            ValueError: If an invalid provider is specified
            RuntimeError: If the LLM request fails
        """
        # Convert string to enum if necessary
        if isinstance(mode, str):
            try:
                mode = EnhancementMode(mode.lower())
            except ValueError:
                logger.warning(f"Invalid mode '{mode}', falling back to general")
                mode = EnhancementMode.GENERAL

        # Use vision model when in transform mode with an image
        if mode == EnhancementMode.TRANSFORM and image_data is not None:
            return await self._enhance_with_vision(prompt, image_data)

        if provider == "qwen":
            return await self._enhance_with_qwen(prompt, mode)
        elif provider == "gemini":
            return await self._enhance_with_gemini(prompt, mode)
        else:
            raise ValueError(f"Invalid provider: {provider}. Must be 'qwen' or 'gemini'")

    async def modify_prompt(
        self,
        prompt: str,
        instruction: str,
        provider: Literal["qwen", "gemini"] = "qwen",
    ) -> str:
        """
        Modify a prompt according to a custom user instruction without enhancing it.

        This applies the user's specific change request (e.g., "change gender of subject",
        "make it nighttime", "replace the dog with a cat") to the prompt while preserving
        the rest of the prompt as-is.

        Args:
            prompt: The original prompt to modify
            instruction: The user's modification instruction
            provider: Either "qwen" for local LLM or "gemini" for Google's API

        Returns:
            The modified prompt string
        """
        system_prompt = (
            "You are a precise prompt editor. The user will give you an image generation prompt "
            "and an instruction describing how to change it. Apply ONLY the requested change. "
            "Do NOT enhance, expand, or add creative details. Do NOT add camera settings, "
            "lighting descriptions, or stylistic flourishes unless the instruction specifically asks for them. "
            "Keep the same length, structure, and style as the original prompt. "
            "When you add or adjust wording, describe the final visual result (avoid transformation phrasing like "
            "'transform to' or 'make it'), and use natural language rather than tag soup. "
            "If the instruction is about perspective/camera/viewpoint, preserve ALL character and scene details "
            "and change ONLY the viewpoint/composition (e.g., eye-level, low angle, high angle, top-down, "
            "over-the-shoulder, wide shot, close-up). Do not alter lighting, time of day, style, or identity. "
            "Avoid photography jargon like lens models or 'golden hour' unless the instruction explicitly asks for it. "
            "Output ONLY the modified prompt text, nothing else."
        )

        user_message = (
            f"Original prompt:\n{prompt}\n\n"
            f"Modification instruction:\n{instruction}"
        )

        if provider == "qwen":
            return await self._modify_with_qwen(system_prompt, user_message)
        elif provider == "gemini":
            return await self._modify_with_gemini(system_prompt, user_message)
        else:
            raise ValueError(f"Invalid provider: {provider}. Must be 'qwen' or 'gemini'")

    @staticmethod
    def _get_lmstudio_host() -> str:
        """Get the current LM Studio host:port from runtime settings."""
        return get_runtime_settings().get_lmstudio_host()

    async def _modify_with_qwen(self, system_prompt: str, user_message: str) -> str:
        """Run a custom modification through Qwen."""
        try:
            logger.info(f"Sending modification request to Qwen ({self.QWEN_MODEL_ID})")

            def _call_lmstudio():
                self._ensure_lms_default_client()
                model = lms.llm(self.QWEN_MODEL_ID, ttl=30)
                chat = lms.Chat(system_prompt)
                chat.add_user_message(user_message)
                result = model.respond(chat)
                return result

            result = await asyncio.to_thread(_call_lmstudio)
            return str(result).strip()

        except Exception as e:
            raise RuntimeError(f"Qwen modification failed: {e}")

    async def _modify_with_gemini(self, system_prompt: str, user_message: str) -> str:
        """Run a custom modification through Gemini."""
        if not GEMINI_AVAILABLE:
            raise RuntimeError(
                "Gemini support not available. Install google-generativeai: "
                "pip install google-generativeai"
            )

        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Gemini API key not found. Set GOOGLE_API_KEY or GEMINI_API_KEY environment variable"
            )

        genai.configure(api_key=api_key)

        try:
            model = genai.GenerativeModel(
                model_name=self.GEMINI_MODEL,
                system_instruction=system_prompt
            )
            response = await model.generate_content_async(
                user_message,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.3,
                    max_output_tokens=2000
                )
            )
            return response.text.strip()

        except Exception as e:
            raise RuntimeError(f"Gemini API error: {str(e)}")

    async def _enhance_with_qwen(self, prompt: str, mode: EnhancementMode = EnhancementMode.GENERAL) -> str:
        """
        Enhance prompt using Qwen via lmstudio SDK.

        The SDK handles model loading/unloading automatically. The ttl parameter
        tells LMStudio to auto-unload the model after 30 seconds of idle time,
        eliminating the need for manual unload logic.

        Args:
            prompt: The original prompt to enhance
            mode: Enhancement mode for specialized prompts

        Returns:
            Enhanced prompt string
        """
        system_prompt = self.get_system_prompt(mode)

        try:
            logger.info(f"Sending enhancement request to Qwen ({self.QWEN_MODEL_ID}) via lmstudio SDK")

            # lms.llm() and model.respond() are synchronous blocking calls;
            # wrap in asyncio.to_thread() to avoid blocking the event loop.
            def _call_lmstudio():
                self._ensure_lms_default_client()
                model = lms.llm(self.QWEN_MODEL_ID, ttl=30)
                chat = lms.Chat(system_prompt)
                chat.add_user_message(self._build_user_message(prompt, mode))
                result = model.respond(chat)
                return result

            result = await asyncio.to_thread(_call_lmstudio)

            # The SDK returns a PredictionResult; extract the text content
            enhanced = str(result).strip()

            logger.info("Enhancement complete. Model will auto-unload after 30s idle (TTL).")
            return enhanced

        except Exception as e:
            raise RuntimeError(f"Qwen enhancement failed via lmstudio SDK: {e}")

    async def _enhance_with_vision(self, prompt: str, image_data: bytes) -> str:
        """
        Enhance a transformation prompt using the vision model, which can see the actual source image.

        Args:
            prompt: The user's requested change (e.g., "change the car to red")
            image_data: The source image as bytes

        Returns:
            Enhanced prompt with accurate scene description + requested change
        """
        import tempfile

        system_prompt = self.get_system_prompt(EnhancementMode.TRANSFORM)

        logger.info(
            f"[VISION] Starting vision enhancement: model={self.QWEN_VL_MODEL_ID}, "
            f"image_size={len(image_data)} bytes, prompt='{prompt[:80]}...'"
        )

        def _call_vision():
            # Save image to temp file for the SDK
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp.write(image_data)
                tmp_path = tmp.name

            try:
                # Use explicit client for prepare_image, lms.llm for model loading
                host = self._get_lmstudio_host()
                self._ensure_lms_default_client()
                logger.info(f"[VISION] Creating client and loading model {self.QWEN_VL_MODEL_ID}...")
                client = lms.Client(api_host=host)
                model = lms.llm(self.QWEN_VL_MODEL_ID, ttl=60)
                logger.info(f"[VISION] Model loaded: {model}")

                logger.info(f"[VISION] Preparing image from {tmp_path}...")
                image_handle = client.prepare_image(src=tmp_path)
                logger.info(f"[VISION] Image prepared: {image_handle}")

                chat = lms.Chat(system_prompt)
                vision_text = (
                    f"I uploaded this source image. I want to apply this change via img2img transformation: {prompt}\n\n"
                    f"Look at the image carefully. Write a prompt that describes what you see in the image accurately, "
                    f"then specifies ONLY the requested change, with strong preservation language for everything else. "
                    f"Keep the prompt under 600 characters."
                )
                # LM Studio SDK vision message formats vary by version; try the common forms.
                try:
                    chat.add_user_message(vision_text, image_handle)
                except Exception:
                    try:
                        chat.add_user_message({"text": vision_text, "image": image_handle})
                    except Exception:
                        chat.add_user_message(vision_text)
                        chat.add_user_message(image_handle)

                logger.info("[VISION] Sending chat to vision model...")
                result = model.respond(chat)
                logger.info(f"[VISION] Got response: {str(result)[:120]}...")
                return str(result).strip()
            finally:
                import os
                os.unlink(tmp_path)

        try:
            result = await asyncio.to_thread(_call_vision)
            logger.info("[VISION] Vision enhancement complete.")
            return result
        except Exception as e:
            # Do NOT silently fall back — surface the error so we can diagnose
            logger.error(f"[VISION] Vision enhancement FAILED: {type(e).__name__}: {e}", exc_info=True)
            raise RuntimeError(f"Vision enhancement failed ({type(e).__name__}): {e}")

    async def _enhance_with_gemini(self, prompt: str, mode: EnhancementMode = EnhancementMode.GENERAL) -> str:
        """
        Enhance prompt using Google's Gemini API.

        Args:
            prompt: The original prompt to enhance
            mode: Enhancement mode for specialized prompts

        Returns:
            Enhanced prompt string
        """
        if not GEMINI_AVAILABLE:
            raise RuntimeError(
                "Gemini support not available. Install google-generativeai: "
                "pip install google-generativeai"
            )

        # Configure API key from environment
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Gemini API key not found. Set GOOGLE_API_KEY or GEMINI_API_KEY environment variable"
            )

        genai.configure(api_key=api_key)

        system_prompt = self.get_system_prompt(mode)

        # Get or create model for this mode
        if mode not in self._gemini_models:
            self._gemini_models[mode] = genai.GenerativeModel(
                model_name=self.GEMINI_MODEL,
                system_instruction=system_prompt
            )

        try:
            # Generate enhanced prompt
            response = await self._gemini_models[mode].generate_content_async(
                self._build_user_message(prompt, mode),
                generation_config=genai.types.GenerationConfig(
                    temperature=0.7,
                    max_output_tokens=1200  # ~1600 chars max to match system prompt limit
                )
            )

            return response.text.strip()

        except Exception as e:
            raise RuntimeError(f"Gemini API error: {str(e)}")

    def reload_system_prompt(self) -> None:
        """Force reload of all system prompts from files."""
        self._system_prompts.clear()
        # Clear cached Gemini models to use new system prompts
        self._gemini_models.clear()

    @staticmethod
    def _build_user_message(prompt: str, mode: EnhancementMode = EnhancementMode.GENERAL) -> str:
        """Build a length-aware user message to prevent prompt inflation on re-enhancement."""
        char_count = len(prompt)

        # Transform mode: user is describing a change to an existing image
        if mode == EnhancementMode.TRANSFORM:
            if char_count > 400:
                return (
                    f"Refine this image transformation prompt. Keep it under 600 characters. "
                    f"Strengthen preservation language and tighten the change description.\n\n{prompt}"
                )
            return (
                f"The user uploaded a source image and wants this change applied via img2img transformation. "
                f"Write a prompt that describes the change while maximizing preservation of the original image. "
                f"Keep output under 600 characters.\n\n"
                f"Requested change: {prompt}"
            )

        if char_count > 600:
            max_target = min(char_count + 100, 1600)
            return (
                f"Refine and improve this already-detailed image generation prompt. "
                f"It is {char_count} characters — do NOT make it longer. "
                f"Keep your output under {max_target} characters. "
                f"Improve word choices and tighten descriptions, but preserve the length.\n\n{prompt}"
            )
        elif char_count > 300:
            return (
                f"Enhance this image generation prompt. "
                f"Target 600-1200 characters — do not exceed 1600:\n\n{prompt}"
            )
        else:
            return f"Enhance this image generation prompt:\n\n{prompt}"

    def trigger_immediate_unload(self) -> None:
        """
        No-op: Model unloading is now handled automatically by lmstudio SDK TTL.

        This method is kept for backward compatibility with api.py, which calls
        it when starting image generation. With the SDK's ttl=30 parameter, the
        model auto-unloads 30 seconds after the last request, so no explicit
        unload is needed.
        """
        logger.debug("trigger_immediate_unload called (no-op: TTL handles auto-unload)")

    async def force_unload_llm(self) -> dict:
        """
        Force-unload the Qwen model from LMStudio immediately.

        Returns:
            dict with status and details
        """
        def _unload():
            try:
                host = self._get_lmstudio_host()
                client = lms.Client(api_host=host)
                model = client.llm.model(self.QWEN_MODEL_ID)
                model.unload()
                return {"status": "unloaded", "model": self.QWEN_MODEL_ID}
            except Exception as e:
                error_msg = str(e)
                if "not loaded" in error_msg.lower() or "not found" in error_msg.lower():
                    return {"status": "not_loaded", "model": self.QWEN_MODEL_ID}
                raise

        try:
            return await asyncio.to_thread(_unload)
        except Exception as e:
            logger.warning(f"Failed to unload LLM: {e}")
            return {"status": "error", "error": str(e)}

    async def get_llm_status(self) -> dict:
        """
        Check which models are loaded in LMStudio.

        Returns:
            dict with loaded model info
        """
        def _check():
            try:
                host = self._get_lmstudio_host()
                client = lms.Client(api_host=host)
                loaded = client.list_loaded_models()
                return {
                    "available": True,
                    "loaded_models": [str(m) for m in loaded],
                    "count": len(loaded),
                }
            except Exception as e:
                return {"available": False, "error": str(e), "loaded_models": [], "count": 0}

        try:
            return await asyncio.to_thread(_check)
        except Exception as e:
            return {"available": False, "error": str(e), "loaded_models": [], "count": 0}


# Module-level singleton for convenience
_enhancer: LLMEnhancer | None = None


def get_enhancer() -> LLMEnhancer:
    """Get or create the singleton LLMEnhancer instance."""
    global _enhancer
    if _enhancer is None:
        _enhancer = LLMEnhancer()
    return _enhancer
