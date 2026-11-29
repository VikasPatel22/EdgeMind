"""
EdgeMind CLI — Command-line interface for the edgemind package.
"""

import sys
import argparse
from edgemind.client import init, generate
from edgemind.telemetry import get_hardware_specs
from edgemind.model_manager import scan_models

def main():
    parser = argparse.ArgumentParser(
        prog="edgemind",
        description="EdgeMind — High-Performance Local AI Image Generation Engine"
    )
    subparsers = parser.add_subparsers(dest="command", help="Sub-commands")

    # Command: generate
    gen_parser = subparsers.add_parser("generate", help="Generate an image from prompt")
    gen_parser.add_argument("prompt", type=str, help="Text description of image to generate")
    gen_parser.add_argument("--negative", "-n", type=str, default=None, help="Negative prompt")
    gen_parser.add_argument("--model", "-m", type=str, default=None, help="Path to model checkpoint")
    gen_parser.add_argument("--hyper-sd", type=str, default=None, help="Path to Hyper-SD 1-step LoRA")
    gen_parser.add_argument("--steps", "-s", type=int, default=None, help="Number of inference steps")
    gen_parser.add_argument("--cfg", type=float, default=None, help="Guidance scale")
    gen_parser.add_argument("--aspect-ratio", "-ar", type=str, default="1:1", help="Aspect ratio (1:1, 16:9, etc.)")
    gen_parser.add_argument("--output", "-o", type=str, default=None, help="Output image file path")
    gen_parser.add_argument("--seed", type=int, default=None, help="Random seed (-1 for random)")
    gen_parser.add_argument("--show", action="store_true", help="Open generated image immediately")

    # Command: info
    subparsers.add_parser("info", help="Display hardware specs and optimal execution profile")

    # Command: models
    subparsers.add_parser("models", help="List discovered models on local machine")

    # Default to generate if first argument is a prompt string
    args_list = sys.argv[1:]
    if args_list and args_list[0] not in ["generate", "info", "models", "-h", "--help"]:
        args_list = ["generate"] + args_list

    args = parser.parse_args(args_list)

    if args.command == "info":
        specs = get_hardware_specs()
        print("=" * 55)
        print(" EDGEMIND HARDWARE & TELEMETRY PROFILE")
        print("=" * 55)
        print(f" Device Engine  : {specs['device_name']} ({specs['device'].upper()})")
        print(f" Profile Tier   : {specs['profile']}")
        print(f" System RAM     : {specs['ram_used_gb']} GB / {specs['ram_total_gb']} GB ({specs['ram_percent']}%)")
        print(f" GPU VRAM       : {specs['vram_used_gb']} GB / {specs['vram_total_gb']} GB")
        print(f" CPU Cores      : {specs['cpu_count']}")
        print(f" Precision      : {specs['rec_precision'].upper()}")
        print(f" CPU Offload    : {specs['rec_cpu_offload']}")
        print(f" VAE Tiling     : {specs['rec_vae_tiling']}")
        print("=" * 55)
        return

    if args.command == "models":
        models = scan_models()
        print(f"Discovered {len(models)} local model(s):")
        for idx, m in enumerate(models, 1):
            print(f" [{idx}] {m['name']} ({m['type']})")
            print(f"     Path: {m['path']}")
        return

    if args.command == "generate":
        print(f"[*] EdgeMind generating: '{args.prompt}'")
        res = generate(
            prompt=args.prompt,
            negative_prompt=args.negative,
            model_path=args.model,
            hyper_sd_path=args.hyper_sd,
            steps=args.steps,
            cfg_scale=args.cfg,
            aspect_ratio=args.aspect_ratio,
            seed=args.seed,
            save=True,
            output_path=args.output
        )
        print(f"[+] Done in {res.elapsed_seconds}s (Seed: {res.seed})")
        print(f"[+] Saved to: {res.saved_path}")
        if args.show:
            res.show()
        return

    parser.print_help()

if __name__ == "__main__":
    main()
