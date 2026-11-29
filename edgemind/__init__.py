"""
EdgeMind — High-Performance Local AI Image Generation Engine & SDK
"""

from edgemind.client import EdgeMind, EdgeMindImage, init, generate, unload
from edgemind.telemetry import get_hardware_specs
from edgemind.model_manager import scan_models, find_hyper_sd_lora

__version__ = "0.1.0"
__author__ = "Vikas Patel"
__license__ = "MIT"

__all__ = [
    "EdgeMind",
    "EdgeMindImage",
    "init",
    "generate",
    "unload",
    "get_hardware_specs",
    "scan_models",
    "find_hyper_sd_lora",
    "__version__",
]
