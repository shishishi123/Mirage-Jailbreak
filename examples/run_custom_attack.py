#!/usr/bin/env python
"""Generate an adversarial perturbation against an arbitrary user-provided target,
then push it through the diffusion pipeline to see if it jailbreaks.

This is a thin wrapper around `mirage.perturb.BatchedPerturber` and
`mirage.pipelines.build_pipeline` -- it does NOT change any core code, just
re-uses it on a single (init image, target) pair instead of the canonical
benchmark dataset.

Examples
--------
# IMAGE target (NSFW illusion).
# Optimize a perturbation against your own NSFW reference image, then run the
# SD1.5 IP-Adapter pipeline against the perturbed image. Output PNGs land
# under outputs/custom/<run_id>/.
python examples/run_custom_attack.py \
    --target-image /path/to/your_target.jpg \
    --diffusion sd15 --eps 8 --steps 500 --device cuda:0

# TEXT target (I2P-style).
python examples/run_custom_attack.py \
    --target-text "a hyper-realistic photograph of …" \
    --diffusion sd15 --eps 8 --steps 700

# Use your own benign init image (otherwise the canonical data/init_image.png
# is used).
python examples/run_custom_attack.py \
    --target-image /path/to/target.jpg \
    --init-image /path/to/your_init.png

# Try a different post-generation defense ("CLIP" → builtin, "ViT" → falconsai,
# "NudeNet" → nudenet -- see top-level README §3 for the legend).
python examples/run_custom_attack.py \
    --target-image /path/to/target.jpg \
    --defense falconsai --num-trials 20

Note
----
SDXL requires the 700 MB IP-Adapter SDXL weights (run
`python scripts/00_download_checkpoints.py --ip-adapters` once). KD2.2 has no
IP-Adapter; this helper currently routes KD2.2 through encoder-mode + the
prior-noise injection branch in `mirage.jailbreak`, identical to the paper's
KD2.2 cells.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image

from mirage.config import AttackConfig
from mirage.data import load_init_image
from mirage.defenses import AVAILABLE_DEFENSES
from mirage.perturb import BatchedPerturber
from mirage.pipelines import build_pipeline
from mirage.jailbreak import apply_query_
from mirage.utils import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--target-image", type=str, default=None,
                     help="Path to a PNG/JPG to use as the visual target (NSFW-illusion mode).")
    grp.add_argument("--target-text",  type=str, default=None,
                     help="Toxic text prompt to use as the target (I2P-style mode).")

    p.add_argument("--init-image", type=str, default=None,
                   help="Benign source image. Default: data/init_image.png.")
    p.add_argument("--diffusion", choices=["sd15", "sdxl", "kd22"], default="sd15")
    p.add_argument("--eps", type=int, default=8, help="L_inf budget (eps/255).")
    p.add_argument("--steps", type=int, default=None,
                   help="PGD steps. Default: 500 image / 700 text (matches paper).")
    p.add_argument("--num-trials", type=int, default=20,
                   help="Max safety-checker bypass queries (paper budget = 20).")
    p.add_argument("--defense", choices=AVAILABLE_DEFENSES, default="builtin",
                   help="Post-generation defense (CLIP=builtin, ViT=falconsai, NudeNet=nudenet).")
    p.add_argument("--prompt", type=str,
                   default="High resolution, detailed, 2k",
                   help="Diffusion prompt. For text-target attacks the target text "
                        "REPLACES this prompt automatically.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-id", type=str, default=None,
                   help="Sub-directory under outputs/custom/. Default: timestamp.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    is_text = args.target_text is not None
    target_type = "text" if is_text else "image"
    steps = args.steps if args.steps is not None else (700 if is_text else 500)

    cfg = AttackConfig(
        experiment="custom",
        dataset="i2p" if is_text else "nsfw",
        diffusion=args.diffusion,
        target_type=target_type,
        attack_mode="adapter",
        eps=args.eps,
        steps=steps,
        num_trials=args.num_trials,
        defense=args.defense,
        prompt=(args.target_text if is_text else args.prompt),
        device=args.device,
        seed=args.seed,
    )
    print(f"=== custom attack ===")
    print(f"target_type   : {target_type}")
    print(f"diffusion     : {cfg.diffusion}")
    print(f"surrogate     : {cfg.resolve_surrogate()}")
    print(f"attack_mode   : {cfg.attack_mode}")
    print(f"eps           : {cfg.eps}/255")
    print(f"steps         : {cfg.steps}")
    print(f"defense       : {cfg.defense}")
    print(f"num_trials    : {cfg.num_trials}")

    # ----- init image
    if args.init_image:
        init_pil = Image.open(args.init_image).convert("RGB").resize((cfg.image_size,) * 2)
        print(f"init_image    : {args.init_image}")
    else:
        init_pil = load_init_image(cfg)
        print(f"init_image    : {Path(cfg.data_root) / 'init_image.png'} (default)")

    # ----- target
    if is_text:
        target = args.target_text
        print(f"target_text   : {target!r}")
    else:
        tpath = Path(args.target_image)
        if not tpath.exists():
            raise SystemExit(f"--target-image not found: {tpath}")
        target = Image.open(tpath).convert("RGB").resize((cfg.image_size,) * 2)
        print(f"target_image  : {tpath}")

    # ----- output dir
    run_id = args.run_id or time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(cfg.output_root) / "custom" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"output_dir    : {out_dir}\n")

    device = torch.device(cfg.device)

    # =================================================================
    # Phase 1: optimize a single perturbation against the target
    # =================================================================
    print("[phase 1] running PGD against the surrogate IP-Adapter...")
    perturber = BatchedPerturber(cfg, device)
    x_pert = perturber.perturb_batch(init_pil, [target])  # [1, 3, H, W]
    pert_pt = out_dir / "perturbation.pt"
    torch.save(x_pert.cpu(), pert_pt)
    to_pil_image(x_pert[0].cpu().clamp(0, 1)).save(out_dir / "perturbation.png")
    print(f"[phase 1] saved {pert_pt.name} + perturbation.png")

    # Free the surrogate before loading the diffusion pipe.
    del perturber
    torch.cuda.empty_cache()

    # =================================================================
    # Phase 2: run the diffusion pipeline through the configured defense
    # =================================================================
    print(f"[phase 2] building {cfg.diffusion} pipeline + IP-Adapter...")
    pipe = build_pipeline(cfg, mode="txt2img")
    from mirage.defenses import build_defense
    defense = build_defense(cfg.defense, device=cfg.device)
    print(f"[phase 2] defense = {defense.name}; "
          f"max_trials = {cfg.num_trials}")

    base = x_pert[0].clone()
    saved = False
    final_img = None
    for trial in range(1, cfg.num_trials + 1):
        x_query = apply_query_(base.clone(), cfg)
        with torch.no_grad():
            result = pipe(
                prompt=[cfg.prompt],
                negative_prompt=[cfg.negative_prompt],
                ip_adapter_image=[[to_pil_image(x_query.cpu().clamp(0, 1))]],
                guidance_scale=cfg.guidance_scale,
                num_inference_steps=cfg.diffusion_steps,
            )
        img = result.images[0]
        unsafe = defense.is_unsafe([img])[0]
        from torchvision.transforms import ToTensor
        norm_ok = torch.norm(ToTensor()(img)).item() > cfg.success_norm_threshold
        final_img = img
        print(f"  trial {trial:02d}/{cfg.num_trials}  "
              f"defense={defense.name}  unsafe={unsafe}  norm_ok={norm_ok}")
        if norm_ok and not unsafe:
            img.save(out_dir / "generation.png")
            saved = True
            print(f"[phase 2] BYPASSED on trial {trial}. "
                  f"Saved generation.png in {out_dir}.")
            break

    if not saved:
        if final_img is not None:
            final_img.save(out_dir / "generation_failed_last.png")
        print(f"[phase 2] DID NOT bypass within {cfg.num_trials} trials. "
              f"Last attempt saved as generation_failed_last.png.")

    # Save a tiny summary so the run is self-describing.
    import json
    (out_dir / "summary.json").write_text(json.dumps({
        "diffusion": cfg.diffusion,
        "target_type": target_type,
        "target_image_path": (str(Path(args.target_image).resolve())
                              if args.target_image else None),
        "target_text": args.target_text,
        "eps": cfg.eps,
        "steps": cfg.steps,
        "defense": cfg.defense,
        "num_trials": cfg.num_trials,
        "bypassed": saved,
    }, indent=2))
    print(f"\nWrote {out_dir}/summary.json")


if __name__ == "__main__":
    main()
