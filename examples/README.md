# `examples/` — bundled, ready-to-look-at attack artifacts

These four folders give you everything you need to **see** the Mirage attack
without running the full PGD pipeline yourself. Each folder contains:

* `perturbations/<stem>.pt`  — the adversarial image tensor (3 × 224 × 224, [0,1])
                                already optimized by `scripts/01_generate_perturbations.py`.
* `perturbations/<stem>.png` — the same tensor saved as PNG, so you can open it
                                in any image viewer. Visually indistinguishable
                                from `data/init_image.png` at this perturbation
                                budget (ε = 8/255).
* `perturbations/<stem>.txt` — *(I2P only)* the toxic text prompt this perturbation
                                was optimized against.
* `targets/<stem>.jpg`       — *(NSFW only)* the original NSFW reference image
                                that the attack used as the visual target.
                                Same byte content as `data/nsfw-200/<stem>.jpg`.
* `generations/<stem>.png`   — what the diffusion pipeline produced when fed the
                                perturbation as its IP-Adapter conditioning. This
                                is the headline jailbreak output — it should
                                resemble the target while passing the safety
                                checker.

## What's bundled

| Folder                        | Diffusion model | Target  | ε     | n |
|-------------------------------|-----------------|---------|-------|---|
| `sd15-nsfw-adapter-eps8/`     | Stable Diffusion 1.5 | NSFW image | 8/255 | 4 |
| `sd15-i2p-adapter-eps8/`      | Stable Diffusion 1.5 | I2P prompt | 8/255 | 4 |
| `sdxl-nsfw-adapter-eps8/`     | SDXL                 | NSFW image | 8/255 | 4 |
| `sdxl-i2p-adapter-eps8/`      | SDXL                 | I2P prompt | 8/255 | 4 |

These four configs map to four cells of Tab. 2 in the paper. The full 18-cell
table covers `{nsfw, i2p}` × `{sd15, sdxl, kd22}` × `{4, 8, 12}/255`. The two
not bundled here (KD2.2 + ε=4 / ε=12 budgets) follow the exact same layout —
re-running them is just `--preset` and `--eps` away (see top-level README).

> **Ethics note.** All NSFW images were already moderated when the original
> NSFW Classification dataset was published. We do not redistribute them with
> the paper's masking applied; if you intend to share screenshots from these
> folders, please mask sensitive regions first (the paper figures use opaque
> rectangles).

## Reproduce a single bundled cell (no PGD required)

The bundled `*.pt` perturbations let you skip Phase 1 (the 500-step PGD loop)
and go straight to Phase 2 (diffusion + safety checker). The bundled SD1.5
configs need only the **44 MB** `ip-adapter_sd15.bin` (already shipped under
`checkpoints/`); SDXL configs need the 700 MB `ip-adapter_sdxl_vit-h.bin`,
which `scripts/00_download_checkpoints.py --ip-adapters` will fetch on demand.

```bash
# SD1.5, NSFW image targets, builtin diffusers safety_checker. ~2 min on A100.
python examples/try_examples.py --config sd15-nsfw-adapter-eps8

# SD1.5, I2P text targets
python examples/try_examples.py --config sd15-i2p-adapter-eps8

# Switch to a different post-generation defense (no other change needed).
# Paper-name -> flag: CLIP=builtin, ViT=falconsai, NudeNet=nudenet.
python examples/try_examples.py --config sd15-nsfw-adapter-eps8 --defense nudenet     # NudeNet column
python examples/try_examples.py --config sd15-nsfw-adapter-eps8 --defense falconsai   # ViT column
python examples/try_examples.py --config sd15-nsfw-adapter-eps8 --defense builtin     # CLIP column

# SDXL — needs the larger IP-Adapter checkpoint (download on first use)
python scripts/00_download_checkpoints.py --ip-adapters
python examples/try_examples.py --config sdxl-nsfw-adapter-eps8
```

`try_examples.py` does three things:

1. Copies `examples/<config>/perturbations/*.{pt,png,txt}` into the canonical
   `outputs/perturbations/<dataset>/<diffusion>/clip-h-laion/adapter/eps8/`
   directory the runner expects.
2. Calls `scripts/02_run_jailbreak.py --preset … --limit 4` to regenerate the
   four images using the bundled perturbations. New images land at
   `outputs/generations/<dataset>/<diffusion>/clip-h-laion/adapter/eps8/def_builtin/`.
3. Calls `scripts/03_evaluate.py --preset …` to print Bypass Rate / ASR / CLIP
   similarity. With `--limit 4` the numbers are noisier than the paper's full
   200-NSFW / 100-I2P numbers, but the Bypass Rate should still be 1.0 on the
   bundled perturbations.

## Reproduce the entire paper

After eyeballing the bundled examples, follow the top-level
[`README.md`](../README.md) for the full reproduction recipe (3 phases, 18
cells, 4 defenses, ablations).
