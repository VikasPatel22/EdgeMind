"""
EdgeMind Model Manager & Memory Lifecycle
Universal checkpoint scanner, Diffusers pipeline loader, and Hyper-SD 1-step accelerator.
"""

import os
import gc
import json
import traceback
from typing import Optional, List, Dict, Any, Tuple
from edgemind.telemetry import get_hardware_specs

# Global state for loaded pipeline in memory
current_model_info: Dict[str, Any] = {
    "path": None,
    "name": None,
    "precision": None,
    "device": None,
    "loaded": False,
    "pipeline": None,
    "profile": "Unknown",
    "hyper_sd_active": False,
    "hyper_sd_path": None
}

def find_hyper_sd_lora(model_path: str = "") -> Optional[str]:
    """
    Finds Hyper-SD 1-step LoRA safetensors file in models directory,
    environment variables, or adjacent paths.
    """
    candidates = []
    
    # 1. Environment variable check
    env_hyper = os.environ.get("HYPER_SD_LORA_PATH")
    if env_hyper and os.path.exists(env_hyper):
        candidates.append(env_hyper)

    # 2. Check local models directory relative to project or cwd
    search_dirs = [
        os.path.join(os.getcwd(), "models"),
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    ]
    for m_dir in search_dirs:
        if os.path.exists(m_dir):
            direct_candidate = os.path.join(m_dir, "Hyper-SD15-1step-lora.safetensors")
            if os.path.exists(direct_candidate):
                candidates.append(direct_candidate)

            for f in os.listdir(m_dir):
                if f.endswith(".safetensors") and ("hyper" in f.lower() or "1step" in f.lower()):
                    candidate_path = os.path.join(m_dir, f)
                    if candidate_path not in candidates:
                        candidates.append(candidate_path)
                
    # 3. Check custom models directory from environment
    custom_models_dir = os.environ.get("EDGEMIND_MODELS_DIR") or os.environ.get("MODELS_DIR")
    if custom_models_dir and os.path.exists(custom_models_dir):
        for f in os.listdir(custom_models_dir):
            if f.endswith(".safetensors") and ("hyper" in f.lower() or "1step" in f.lower()):
                candidate_path = os.path.join(custom_models_dir, f)
                if candidate_path not in candidates:
                    candidates.append(candidate_path)

    # 4. Check directory of current model_path if provided
    if model_path and os.path.isfile(model_path):
        model_dir = os.path.dirname(model_path)
        if os.path.exists(model_dir):
            for f in os.listdir(model_dir):
                if f.endswith(".safetensors") and ("hyper" in f.lower() or "1step" in f.lower()):
                    candidate_path = os.path.join(model_dir, f)
                    if candidate_path not in candidates:
                        candidates.append(candidate_path)

    # 5. Common cross-platform LoRA directories
    home_dir = os.path.expanduser("~")
    common_lora_dirs = [
        os.path.join(home_dir, "stable-diffusion-webui", "models", "Lora"),
        os.path.join(home_dir, "ComfyUI", "models", "loras"),
        os.path.join(home_dir, "Fooocus", "models", "loras"),
    ]
    for cld in common_lora_dirs:
        if os.path.exists(cld):
            for f in os.listdir(cld):
                if f.endswith(".safetensors") and ("hyper" in f.lower() or "1step" in f.lower()):
                    candidate_path = os.path.join(cld, f)
                    if candidate_path not in candidates:
                        candidates.append(candidate_path)

    return candidates[0] if candidates else None

def scan_models(models_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Scans local directories for downloaded image models (.safetensors, .ckpt, Diffusers format),
    excluding LoRA adapters and video generation models.
    """
    found_models = []
    seen_paths = set()
    scan_paths = []
    
    if models_dir and os.path.exists(models_dir):
        scan_paths.append(models_dir)

    # Current working directory ./models
    cwd_models = os.path.join(os.getcwd(), "models")
    if os.path.exists(cwd_models) and cwd_models not in scan_paths:
        scan_paths.append(cwd_models)

    # Project directory ./models
    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pkg_models = os.path.join(pkg_root, "models")
    if os.path.exists(pkg_models) and pkg_models not in scan_paths:
        scan_paths.append(pkg_models)

    # Environment variable custom directory
    custom_models_env = os.environ.get("EDGEMIND_MODELS_DIR") or os.environ.get("MODELS_DIR")
    if custom_models_env and os.path.exists(custom_models_env) and custom_models_env not in scan_paths:
        scan_paths.append(custom_models_env)
    
    # Hugging Face default cache
    hf_cache = os.path.expanduser("~/.cache/huggingface/hub")
    if os.path.exists(hf_cache) and hf_cache not in scan_paths:
        scan_paths.append(hf_cache)

    # Cross-platform common directories
    home_dir = os.path.expanduser("~")
    common_search_paths = [
        os.path.join(home_dir, "stable-diffusion-webui", "models", "Stable-diffusion"),
        os.path.join(home_dir, "Fooocus", "models", "checkpoints"),
        os.path.join(home_dir, "ComfyUI", "models", "checkpoints"),
        os.path.join(home_dir, "models"),
    ]

    # Windows dynamic drive letters
    if os.name == "nt":
        import string
        from ctypes import windll
        available_drives = []
        try:
            bitmask = windll.kernel32.GetLogicalDrives()
            for letter in string.ascii_uppercase:
                if bitmask & 1:
                    available_drives.append(f"{letter}:")
                bitmask >>= 1
        except Exception:
            available_drives = ["C:", "D:"]

        for drv in available_drives:
            common_search_paths.extend([
                os.path.join(drv, os.sep, "stable-diffusion-webui", "models", "Stable-diffusion"),
                os.path.join(drv, os.sep, "Fooocus", "models", "checkpoints"),
                os.path.join(drv, os.sep, "ComfyUI", "models", "checkpoints"),
                os.path.join(drv, os.sep, "AI_Models", "Checkpoints"),
                os.path.join(drv, os.sep, "models"),
            ])
    else:
        common_search_paths.extend([
            "/opt/stable-diffusion-webui/models/Stable-diffusion",
            "/opt/ComfyUI/models/checkpoints",
            "/opt/models",
            "/mnt/models"
        ])

    for p in common_search_paths:
        if os.path.exists(p) and p not in scan_paths:
            scan_paths.append(p)

    for base_path in scan_paths:
        if not os.path.exists(base_path):
            continue

        for root, dirs, files in os.walk(base_path):
            norm_root = root.replace("\\", "/").lower()
            if any(k in norm_root for k in ["video", "animatediff", "cogvideo", "hunyuanvideo", "ltx", "svd"]):
                dirs.clear()
                continue

            # Diffusers folder (contains model_index.json)
            if "model_index.json" in files:
                if root in seen_paths:
                    dirs.clear()
                    continue
                seen_paths.add(root)
                clean_name = os.path.basename(root)
                if "models--" in norm_root:
                    for p in norm_root.split("/"):
                        if p.startswith("models--"):
                            repo_parts = p.replace("models--", "").split("--")
                            clean_name = f"{repo_parts[0]}/{repo_parts[1]}" if len(repo_parts) >= 2 else repo_parts[0]
                            break

                found_models.append({
                    "name": clean_name,
                    "path": root,
                    "type": "Diffusers Folder",
                    "format": "diffusers"
                })
                dirs.clear()
                continue
            
            for file in files:
                file_lower = file.lower()
                if "lora" in file_lower or "hyper-sd" in file_lower or file_lower.endswith(".lora.safetensors"):
                    continue
                if any(k in file_lower for k in ["video", "animatediff", "cogvideo", "hunyuanvideo", "svd"]):
                    continue

                if file.endswith((".safetensors", ".ckpt")):
                    full_path = os.path.join(root, file)
                    if full_path in seen_paths:
                        continue
                    seen_paths.add(full_path)
                    
                    found_models.append({
                        "name": file,
                        "path": full_path,
                        "type": "Single File Checkpoint",
                        "format": "safetensors" if file.endswith(".safetensors") else "ckpt"
                    })

    return found_models

def unload_model() -> None:
    """Smart offloading: Frees GPU VRAM and clears CUDA / System memory."""
    global current_model_info
    if current_model_info["pipeline"] is not None:
        try:
            del current_model_info["pipeline"]
        except Exception:
            pass
    
    current_model_info["pipeline"] = None
    current_model_info["path"] = None
    current_model_info["name"] = None
    current_model_info["loaded"] = False
    current_model_info["hyper_sd_active"] = False
    current_model_info["hyper_sd_path"] = None
    
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass

def load_diffusers_pipeline(
    model_path: str,
    hyper_sd_path: Optional[str] = None,
    precision: str = "fp16",
    device: Optional[str] = None,
    cpu_offload: bool = True,
    vae_tiling: bool = True,
    attention_slicing: bool = True
) -> Tuple[bool, str]:
    """Loads a Diffusers pipeline with automated optimizations and Hyper-SD 1-step acceleration."""
    global current_model_info
    import torch

    unload_model()
    specs = get_hardware_specs()
    target_device = device or specs["device"]

    dtype = torch.float32
    if precision == "fp16" and target_device in ["cuda", "mps"]:
        dtype = torch.float16
    elif precision == "bf16" and target_device in ["cuda", "mps"]:
        dtype = torch.bfloat16

    try:
        from diffusers import AutoPipelineForText2Image, StableDiffusionPipeline, StableDiffusionXLPipeline

        if os.path.isfile(model_path):
            if "xl" in model_path.lower():
                pipe = StableDiffusionXLPipeline.from_single_file(
                    model_path, 
                    torch_dtype=dtype,
                    use_safetensors=model_path.endswith(".safetensors")
                )
            else:
                pipe = StableDiffusionPipeline.from_single_file(
                    model_path, 
                    torch_dtype=dtype,
                    use_safetensors=model_path.endswith(".safetensors")
                )
        else:
            try:
                pipe = AutoPipelineForText2Image.from_pretrained(
                    model_path,
                    torch_dtype=dtype,
                    use_safetensors=True
                )
            except Exception:
                pipe = AutoPipelineForText2Image.from_pretrained(
                    model_path,
                    torch_dtype=dtype
                )

        # Automatic Hyper-SD 1-Step LoRA integration for Lightning Fast Generation
        hyper_sd_active = False
        resolved_hyper_sd = hyper_sd_path or find_hyper_sd_lora(model_path)

        if resolved_hyper_sd and not ("xl" in model_path.lower() or "sdxl" in str(type(pipe)).lower()):
            try:
                pipe.load_lora_weights(resolved_hyper_sd)
                if hasattr(pipe, "fuse_lora"):
                    try:
                        pipe.fuse_lora(lora_scale=1.0)
                    except Exception:
                        pass

                from diffusers import EulerDiscreteScheduler
                pipe.scheduler = EulerDiscreteScheduler.from_config(
                    pipe.scheduler.config,
                    timestep_spacing="trailing"
                )
                hyper_sd_active = True
            except Exception as le:
                print(f"[EdgeMind] Notice: Could not apply Hyper-SD LoRA: {le}")

        if target_device == "cuda":
            if cpu_offload:
                try:
                    pipe.enable_model_cpu_offload()
                except Exception:
                    pipe.enable_sequential_cpu_offload()
            else:
                pipe = pipe.to("cuda")

            if vae_tiling and hasattr(pipe, "enable_vae_tiling"):
                pipe.enable_vae_tiling()
            
            if attention_slicing and hasattr(pipe, "enable_attention_slicing"):
                pipe.enable_attention_slicing()
        else:
            pipe = pipe.to(target_device)

        current_model_info["pipeline"] = pipe
        current_model_info["path"] = model_path
        current_model_info["name"] = os.path.basename(model_path)
        current_model_info["precision"] = precision
        current_model_info["device"] = target_device
        current_model_info["loaded"] = True
        current_model_info["profile"] = specs["profile"]
        current_model_info["hyper_sd_active"] = hyper_sd_active
        current_model_info["hyper_sd_path"] = resolved_hyper_sd if hyper_sd_active else None

        msg = "Model loaded successfully with Hyper-SD 1-Step Fast Generation!" if hyper_sd_active else "Model loaded successfully."
        return True, msg
    except Exception as e:
        err_msg = f"Failed to load model: {str(e)}\n{traceback.format_exc()}"
        unload_model()
        return False, err_msg
