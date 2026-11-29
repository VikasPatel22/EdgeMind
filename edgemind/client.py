"""
EdgeMind Client & Image Representation
High-level programmatic API for edge AI image generation.
"""

import os
import io
import time
import base64
from typing import Optional, List, Dict, Any, Union

try:
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
except ImportError:
    Image = None
    PngInfo = None

from edgemind.generator import synthesize_image, resolve_dimensions
from edgemind.model_manager import (
    current_model_info,
    load_diffusers_pipeline,
    unload_model,
    scan_models,
    find_hyper_sd_lora
)
from edgemind.telemetry import get_hardware_specs


class EdgeMindImage:
    """
    Rich image result returned by EdgeMind generation.
    Wraps the synthesized PIL Image with native metadata, save helpers, and binary formats.
    """
    def __init__(self, image: Any, metadata: Dict[str, Any], default_output_dir: Optional[str] = None):
        self._image = image
        self.metadata = metadata
        self._default_output_dir = default_output_dir or os.path.join(os.getcwd(), "outputs")
        self.saved_path: Optional[str] = None

        # Expose primary metadata fields as top-level attributes
        self.prompt: str = metadata.get("prompt", "")
        self.original_prompt: str = metadata.get("original_prompt", "")
        self.negative_prompt: str = metadata.get("negative_prompt", "")
        self.model: Optional[str] = metadata.get("model")
        self.seed: Optional[int] = metadata.get("seed")
        self.steps: int = metadata.get("steps", 1)
        self.cfg_scale: float = metadata.get("cfg_scale", 1.0)
        self.sampler: str = metadata.get("sampler", "Euler")
        self.width: int = metadata.get("width", getattr(image, "width", 512))
        self.height: int = metadata.get("height", getattr(image, "height", 512))
        self.elapsed_seconds: float = metadata.get("elapsed_seconds", 0.0)
        self.hyper_sd_active: bool = metadata.get("hyper_sd_active", False)

    @property
    def image(self) -> Any:
        """Returns the native PIL Image object."""
        return self._image

    @property
    def size(self) -> tuple:
        """Returns (width, height) tuple."""
        return (self.width, self.height)

    def save(self, filepath: Optional[str] = None) -> str:
        """
        Saves the synthesized image to disk with generation metadata embedded in PNG chunks.
        If filepath is omitted, auto-generates a filename in the configured output directory.
        """
        if filepath:
            target_path = os.path.abspath(filepath)
            os.makedirs(os.path.dirname(target_path), exist_ok=True)
        else:
            os.makedirs(self._default_output_dir, exist_ok=True)
            slug = "".join(c if c.isalnum() else "_" for c in self.original_prompt[:24]).strip("_") or "image"
            timestamp = int(time.time())
            filename = f"edgemind_{timestamp}_{self.seed}_{slug}.png"
            target_path = os.path.join(self._default_output_dir, filename)

        if hasattr(self._image, "info"):
            png_info = self._image.info.get("png_info")
            if png_info:
                self._image.save(target_path, "PNG", pnginfo=png_info)
            else:
                self._image.save(target_path, "PNG")
        elif hasattr(self._image, "save"):
            self._image.save(target_path)

        self.saved_path = target_path
        return target_path

    def show(self) -> None:
        """Opens the image immediately in the default OS image viewer."""
        if hasattr(self._image, "show"):
            self._image.show()

    @property
    def bytes(self) -> bytes:
        """Returns the image as raw PNG binary bytes."""
        buffer = io.BytesIO()
        if hasattr(self._image, "info"):
            png_info = self._image.info.get("png_info")
            if png_info:
                self._image.save(buffer, format="PNG", pnginfo=png_info)
            else:
                self._image.save(buffer, format="PNG")
        elif hasattr(self._image, "save"):
            self._image.save(buffer, format="PNG")
        return buffer.getvalue()

    @property
    def base64(self) -> str:
        """Returns data URI Base64 string for direct web/API embedding."""
        raw_b64 = base64.b64encode(self.bytes).decode("utf-8")
        return f"data:image/png;base64,{raw_b64}"

    def to_numpy(self):
        """Converts image to a NumPy array (compatible with OpenCV, PyTorch, Matplotlib)."""
        import numpy as np
        return np.array(self._image)

    def __repr__(self) -> str:
        return (f"<EdgeMindImage prompt='{self.prompt[:30]}...' "
                f"size={self.width}x{self.height} steps={self.steps} seed={self.seed}>")


class EdgeMind:
    """
    EdgeMind Inference Engine Client.
    Manages model loading, LoRA acceleration, settings, and generation tasks.
    """
    def __init__(
        self,
        model_path: Optional[str] = None,
        hyper_sd_path: Optional[str] = None,
        output_dir: Optional[str] = None,
        device: str = "auto",
        precision: str = "auto",
        cpu_offload: bool = True,
        vae_tiling: bool = True,
        attention_slicing: bool = True,
        preload: bool = False
    ):
        specs = get_hardware_specs()

        # Resolve device
        if device == "auto":
            self.device = specs["device"]
        else:
            self.device = device.lower()

        # Resolve precision
        if precision == "auto":
            self.precision = specs["rec_precision"]
        else:
            self.precision = precision.lower()

        self.cpu_offload = cpu_offload
        self.vae_tiling = vae_tiling
        self.attention_slicing = attention_slicing

        # Model and LoRA resolution
        self.model_path = model_path or self._auto_discover_model()
        self.hyper_sd_path = hyper_sd_path or find_hyper_sd_lora(self.model_path or "")
        self.output_dir = os.path.abspath(output_dir or os.path.join(os.getcwd(), "outputs"))

        # Default generation parameters
        self.default_negative_prompt: str = ""
        self.default_steps: Optional[int] = None
        self.default_cfg_scale: Optional[float] = None
        self.default_width: Optional[int] = None
        self.default_height: Optional[int] = None
        self.default_aspect_ratio: str = "1:1"
        self.default_sampler: str = "Euler"
        self.default_auto_enhance: bool = True
        self.default_quality_preset: str = "photorealistic"

        if preload and self.model_path:
            self.preload()

    def _auto_discover_model(self) -> Optional[str]:
        """Automatically discovers an available model checkpoint on the system."""
        models = scan_models()
        if models:
            return models[0]["path"]
        return None

    def configure(
        self,
        model_path: Optional[str] = None,
        hyper_sd_path: Optional[str] = None,
        output_dir: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        steps: Optional[int] = None,
        cfg_scale: Optional[float] = None,
        aspect_ratio: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        sampler: Optional[str] = None,
        quality_preset: Optional[str] = None,
        auto_enhance: Optional[bool] = None,
        precision: Optional[str] = None,
        cpu_offload: Optional[bool] = None,
        vae_tiling: Optional[bool] = None,
        attention_slicing: Optional[bool] = None
    ) -> "EdgeMind":
        """Fluent configuration method to update client defaults."""
        if model_path is not None:
            self.model_path = model_path
        if hyper_sd_path is not None:
            self.hyper_sd_path = hyper_sd_path
        if output_dir is not None:
            self.output_dir = os.path.abspath(output_dir)
        if negative_prompt is not None:
            self.default_negative_prompt = negative_prompt
        if steps is not None:
            self.default_steps = steps
        if cfg_scale is not None:
            self.default_cfg_scale = cfg_scale
        if aspect_ratio is not None:
            self.default_aspect_ratio = aspect_ratio
        if width is not None:
            self.default_width = width
        if height is not None:
            self.default_height = height
        if sampler is not None:
            self.default_sampler = sampler
        if quality_preset is not None:
            self.default_quality_preset = quality_preset
        if auto_enhance is not None:
            self.default_auto_enhance = auto_enhance
        if precision is not None:
            self.precision = precision
        if cpu_offload is not None:
            self.cpu_offload = cpu_offload
        if vae_tiling is not None:
            self.vae_tiling = vae_tiling
        if attention_slicing is not None:
            self.attention_slicing = attention_slicing

        return self

    def preload(self) -> bool:
        """Explicitly preloads the configured model into memory."""
        if not self.model_path:
            raise ValueError("No model_path configured to preload.")
        success, msg = load_diffusers_pipeline(
            model_path=self.model_path,
            hyper_sd_path=self.hyper_sd_path,
            precision=self.precision,
            device=self.device,
            cpu_offload=self.cpu_offload,
            vae_tiling=self.vae_tiling,
            attention_slicing=self.attention_slicing
        )
        if not success:
            raise RuntimeError(f"Preload failed: {msg}")
        return True

    def unload(self) -> None:
        """Explicitly unloads the loaded pipeline from memory and purges VRAM cache."""
        unload_model()

    def generate(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        steps: Optional[int] = None,
        cfg_scale: Optional[float] = None,
        aspect_ratio: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        sampler: Optional[str] = None,
        seed: Optional[int] = None,
        auto_enhance: Optional[bool] = None,
        quality_preset: Optional[str] = None,
        save: bool = False,
        output_path: Optional[str] = None
    ) -> EdgeMindImage:
        """
        Synthesizes an image from a text prompt using configured or overridden parameters.
        """
        final_negative = negative_prompt if negative_prompt is not None else self.default_negative_prompt
        final_steps = steps if steps is not None else self.default_steps
        final_cfg = cfg_scale if cfg_scale is not None else self.default_cfg_scale
        final_ar = aspect_ratio if aspect_ratio is not None else self.default_aspect_ratio
        final_w = width if width is not None else self.default_width
        final_h = height if height is not None else self.default_height
        final_sampler = sampler if sampler is not None else self.default_sampler
        final_enhance = auto_enhance if auto_enhance is not None else self.default_auto_enhance
        final_preset = quality_preset if quality_preset is not None else self.default_quality_preset

        image, metadata = synthesize_image(
            prompt=prompt,
            negative_prompt=final_negative,
            model_path=self.model_path,
            hyper_sd_path=self.hyper_sd_path,
            steps=final_steps,
            cfg_scale=final_cfg,
            width=final_w,
            height=final_h,
            aspect_ratio=final_ar,
            sampler=final_sampler,
            seed=seed,
            auto_enhance=final_enhance,
            quality_preset=final_preset,
            precision=self.precision,
            device=self.device,
            cpu_offload=self.cpu_offload,
            vae_tiling=self.vae_tiling,
            attention_slicing=self.attention_slicing
        )

        res = EdgeMindImage(image, metadata, default_output_dir=self.output_dir)
        if save or output_path:
            res.save(output_path)

        return res

    def generate_batch(
        self,
        prompts: List[str],
        save: bool = False,
        **kwargs
    ) -> List[EdgeMindImage]:
        """Generates multiple images sequentially."""
        results = []
        for p in prompts:
            results.append(self.generate(p, save=save, **kwargs))
        return results

    @property
    def models(self) -> List[Dict[str, Any]]:
        """Returns list of discovered models across local machine paths."""
        return scan_models()

    @property
    def hardware_info(self) -> Dict[str, Any]:
        """Returns live hardware telemetry and memory profiles."""
        return get_hardware_specs()

    @property
    def is_loaded(self) -> bool:
        """Returns True if a model pipeline is currently loaded in memory."""
        return current_model_info.get("loaded", False)

    def __repr__(self) -> str:
        loaded_str = "Loaded" if self.is_loaded else "Idle"
        model_name = os.path.basename(self.model_path) if self.model_path else "None"
        return f"<EdgeMind model='{model_name}' device='{self.device}' state='{loaded_str}'>"


# Module-level single instance cache
_default_client: Optional[EdgeMind] = None

def init(
    model_path: Optional[str] = None,
    hyper_sd_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    device: str = "auto",
    precision: str = "auto",
    cpu_offload: bool = True,
    vae_tiling: bool = True,
    attention_slicing: bool = True,
    preload: bool = False
) -> EdgeMind:
    """
    Initializes and returns an EdgeMind inference client.
    Sets the default client for module-level edgemind.generate(...) calls.
    """
    global _default_client
    client = EdgeMind(
        model_path=model_path,
        hyper_sd_path=hyper_sd_path,
        output_dir=output_dir,
        device=device,
        precision=precision,
        cpu_offload=cpu_offload,
        vae_tiling=vae_tiling,
        attention_slicing=attention_slicing,
        preload=preload
    )
    _default_client = client
    return client

def generate(prompt: str, **kwargs) -> EdgeMindImage:
    """
    One-liner module-level image generation function.
    Automatically initializes default EdgeMind client if not already initialized.
    """
    global _default_client
    if _default_client is None:
        _default_client = init()
    return _default_client.generate(prompt, **kwargs)

def unload() -> None:
    """Frees loaded pipeline from memory and purges VRAM cache."""
    global _default_client
    if _default_client:
        _default_client.unload()
    else:
        unload_model()
