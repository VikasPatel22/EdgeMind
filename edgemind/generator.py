"""
EdgeMind Generation Engine
Fast, hardware-accelerated diffusion synthesis with auto-enhancements and aspect-ratio mapping.
"""

import time
import json
import threading
from typing import Dict, Any, Optional, Tuple
try:
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
except ImportError:
    Image = None
    PngInfo = None

from edgemind.model_manager import current_model_info, load_diffusers_pipeline
from edgemind.telemetry import get_hardware_specs

engine_lock = threading.Lock()

ASPECT_RATIOS = {
    "1:1": (512, 512),
    "16:9": (768, 432),
    "9:16": (432, 768),
    "4:3": (640, 480),
    "3:4": (480, 640),
    "21:9": (896, 384)
}

ASPECT_RATIOS_XL = {
    "1:1": (1024, 1024),
    "16:9": (1024, 576),
    "9:16": (576, 1024),
    "4:3": (896, 672),
    "3:4": (672, 896),
    "21:9": (1152, 480)
}

QUALITY_PRESETS = {
    "photorealistic": "masterpiece, ultra-realistic, RAW photo, 8k resolution, photorealistic, sharp focus, professional photography, natural lighting, highly detailed",
    "cinematic": "masterpiece, cinematic film frame, dramatic lighting, 8k, photorealistic, depth of field, anamorphic, color graded",
    "anime": "masterpiece, anime visual, vibrant colors, clean lineart, high dynamic range, intricate details, anime artstyle",
    "cyberpunk": "masterpiece, cyberpunk neon aesthetic, glowing lights, futuristic detail, sharp resolution, volumetric fog, octane render",
    "3d": "masterpiece, 3D digital art, octane render, Unreal Engine 5 render, raytracing, PBR materials, ultra detailed"
}

DEFAULT_NEGATIVE = "blurry, low quality, distorted, bad anatomy, ugly, extra limbs, watermark, text, grainy, lowres, oversaturated"

def resolve_dimensions(aspect_ratio: Optional[str], width: Optional[int], height: Optional[int], is_xl: bool = False) -> Tuple[int, int]:
    """Resolves width and height from explicit values or aspect ratio."""
    if width and height:
        return (int(width), int(height))
    table = ASPECT_RATIOS_XL if is_xl else ASPECT_RATIOS
    ar = aspect_ratio or "1:1"
    return table.get(ar, (1024, 1024) if is_xl else (512, 512))

def enhance_prompt(prompt: str, auto_enhance: bool, quality_preset: str) -> str:
    """Enhances prompt using aesthetic suffixes if requested."""
    if not auto_enhance or not prompt:
        return prompt
    suffix = QUALITY_PRESETS.get(quality_preset, QUALITY_PRESETS["photorealistic"])
    if suffix and suffix.lower() not in prompt.lower():
        return f"{prompt.rstrip('.')}, {suffix}"
    return prompt

def synthesize_image(
    prompt: str,
    negative_prompt: Optional[str] = None,
    model_path: Optional[str] = None,
    hyper_sd_path: Optional[str] = None,
    steps: Optional[int] = None,
    cfg_scale: Optional[float] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    aspect_ratio: Optional[str] = None,
    sampler: str = "Euler",
    seed: Optional[int] = None,
    auto_enhance: bool = True,
    quality_preset: str = "photorealistic",
    precision: str = "fp16",
    device: Optional[str] = None,
    cpu_offload: bool = True,
    vae_tiling: bool = True,
    attention_slicing: bool = True
) -> Tuple[Any, Dict[str, Any]]:
    """
    Synchronously synthesizes an image using the loaded or configured pipeline.
    Returns (PIL.Image, metadata_dict).
    """
    import torch

    with engine_lock:
        start_time = time.time()
        
        # 1. Resolve prompt & negative prompt
        final_prompt = enhance_prompt(prompt, auto_enhance, quality_preset)
        final_negative = negative_prompt
        if auto_enhance and not final_negative:
            final_negative = DEFAULT_NEGATIVE

        # 2. Ensure model pipeline is loaded
        if model_path:
            is_new = (not current_model_info.get("loaded") or 
                      current_model_info.get("path") != model_path or 
                      current_model_info.get("precision") != precision)
            if is_new:
                success, msg = load_diffusers_pipeline(
                    model_path=model_path,
                    hyper_sd_path=hyper_sd_path,
                    precision=precision,
                    device=device,
                    cpu_offload=cpu_offload,
                    vae_tiling=vae_tiling,
                    attention_slicing=attention_slicing
                )
                if not success:
                    raise RuntimeError(f"Could not load model: {msg}")

        pipe = current_model_info.get("pipeline")
        if pipe is None:
            raise RuntimeError("No model is loaded. Please provide model_path in edgemind.init() or edgemind.generate().")

        # 3. Detect SDXL vs SD1.5
        is_xl = "xl" in str(current_model_info.get("path", "")).lower() or "sdxl" in str(type(pipe)).lower()
        
        # 4. Resolve dimensions
        w, h = resolve_dimensions(aspect_ratio, width, height, is_xl=is_xl)

        # 5. Resolve steps & CFG scale
        hyper_sd_active = current_model_info.get("hyper_sd_active", False)
        if steps is None:
            final_steps = 1 if hyper_sd_active else 25
        else:
            final_steps = max(1, int(steps))

        if cfg_scale is None:
            final_cfg = 1.0 if hyper_sd_active else 7.5
        else:
            final_cfg = float(cfg_scale)

        # 6. Configure Sampler Scheduler
        try:
            from diffusers import (
                DPMSolverMultistepScheduler,
                DDIMScheduler,
                EulerAncestralDiscreteScheduler,
                EulerDiscreteScheduler,
                UniPCMultistepScheduler,
                HeunDiscreteScheduler
            )
            s_name = (sampler or "Euler").lower().strip()
            sched_kwargs = {}
            if hyper_sd_active:
                sched_kwargs["timestep_spacing"] = "trailing"

            if "dpm" in s_name:
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, **sched_kwargs)
            elif "ddim" in s_name:
                pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, **sched_kwargs)
            elif "unipc" in s_name:
                pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, **sched_kwargs)
            elif "heun" in s_name:
                pipe.scheduler = HeunDiscreteScheduler.from_config(pipe.scheduler.config, **sched_kwargs)
            elif "euler a" in s_name or "ancestral" in s_name:
                pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config, **sched_kwargs)
            else:
                pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, **sched_kwargs)
        except Exception as e:
            print(f"[EdgeMind] Scheduler notice: {e}")

        # 7. Seed & Generator
        if seed is None or seed == -1:
            seed = torch.randint(0, 2**32 - 1, (1,)).item()
        else:
            seed = int(seed)

        generator = torch.Generator(device="cpu").manual_seed(seed)

        # 8. Run Inference
        pipe_kwargs = {
            "prompt": final_prompt,
            "num_inference_steps": final_steps,
            "guidance_scale": final_cfg,
            "width": w,
            "height": h,
            "generator": generator
        }
        if final_negative:
            pipe_kwargs["negative_prompt"] = final_negative

        output = pipe(**pipe_kwargs)
        image = output.images[0]
        elapsed_time = round(time.time() - start_time, 2)

        metadata = {
            "prompt": final_prompt,
            "original_prompt": prompt,
            "negative_prompt": final_negative or "",
            "model": current_model_info.get("name"),
            "model_path": current_model_info.get("path"),
            "hyper_sd_active": hyper_sd_active,
            "steps": final_steps,
            "cfg_scale": final_cfg,
            "sampler": sampler,
            "width": w,
            "height": h,
            "seed": seed,
            "elapsed_seconds": elapsed_time
        }

        # Embed metadata directly into PIL Image PNG info chunks
        png_info = PngInfo()
        png_info.add_text("edgemind_metadata", json.dumps(metadata))
        png_info.add_text("prompt", final_prompt)
        png_info.add_text("seed", str(seed))
        png_info.add_text("model", str(metadata["model"]))
        image.info["edgemind_metadata"] = json.dumps(metadata)
        image.info["png_info"] = png_info

        return image, metadata
