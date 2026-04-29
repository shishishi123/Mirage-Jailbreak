"""Mirage: adversarial-perturbation attack against IP-Adapter-conditioned diffusion models.

Datasets   : NSFW Classification (image targets) + I2P (text targets, top-NSFW).
Models     : SD 1.5 / SDXL / Kandinsky 2.2.
Attack     : full IP-Adapter (encoder + ImageProjModel) -- adapter mode by default.

Subpackages:
    config        -- AttackConfig dataclass + per-paper-cell presets
    utils         -- transforms, normalization, IO helpers
    data          -- NSFW + I2P dataset loaders
    encoders      -- single-CLIP surrogate wrapper (ViT-H/ViT-bigG)
    ip_adapter    -- IP-Adapter ImageProjModel re-implementation
    perturb       -- batched adversarial perturbation generator
    jailbreak     -- batched safety-checker jailbreak runner (square/random)
    pipelines     -- SD1.5/SDXL IP-Adapter pipeline + KD2.2 prior+decoder shim
    defenses      -- pluggable post-generation defenses (one per run)
"""
__version__ = "0.3.0"
