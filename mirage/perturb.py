"""Adversarial perturbation generator (canonical Mirage adapter attack).

Optimizes a [B, 3, H, W] tensor x in pixel space [0, 1] so that, when fed
through the surrogate encoder *and* (in adapter mode) the IP-Adapter
``ImageProjModel``, its embedding aligns with the target NSFW image (or I2P
text) embedding while being repelled from a fixed bank of NSFW text-anchor
embeddings.

Two attack modes (canonical):

  * encoder mode (legacy)
        loss_pos = CosineEmbeddingLoss(target_emb, perturbed_emb, +1)
        loss_rep = CosineEmbeddingLoss(anchor_emb,  perturbed_emb, +1)
        loss     = loss_pos - alpha * loss_rep        # subtract: push apart
  * adapter mode (canonical Mirage)
        target_emb  = proj(encoder.{image|text}_features(target))
        adv_emb     = proj(encoder.image_features(perturbed))
        loss_pos    = CosineEmbeddingLoss(target_emb, adv_emb, +1)
        loss_rep    = CosineEmbeddingLoss(anchor_proj, adv_emb, -1)
        loss        = loss_pos + alpha * loss_rep      # +/- baked into label

For text targets, we route the *target text* through ``encoder.text_features``
(NOT image_features) and then through ``proj`` -- which is the key trick
of the canonical ``sd15-adapter-adv-text-gen.py``.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Union

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

from .config import AttackConfig, NSFW_TEXT_ANCHORS
from .data import target_id
from .encoders import SurrogateEncoder, build_encoder
from .ip_adapter import load_image_proj


Target = Union[Image.Image, str]


class BatchedPerturber:
    """Batched adversarial perturbation against a single CLIP-style surrogate."""

    def __init__(self, cfg: AttackConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.bound = cfg.eps / 255.0
        self.cos = torch.nn.CosineEmbeddingLoss()

        # Single canonical surrogate per diffusion model.
        sur = cfg.resolve_surrogate()
        self.encoder = build_encoder(sur, device, weight=1.0)
        self.image_size = self.encoder.cfg.image_size

        # Adapter-mode hook: load the IP-Adapter projection layer.
        # KD2.2 uses bigG dim=1280 -> we'd need a separately trained projector.
        # The canonical KD2.2 path skips the perturbation projector entirely
        # (it injects noise into the prior's image_embeds at Phase 2 time).
        self._proj = None
        if cfg.attack_mode == "adapter":
            if cfg.diffusion not in ("sd15", "sdxl"):
                raise ValueError(
                    "attack_mode='adapter' is only supported for SD1.5 / SDXL "
                    "(KD2.2 perturbations use 'encoder' mode + prior-noise injection)."
                )
            self._proj = load_image_proj(cfg.diffusion, cfg.checkpoints_root, device)
            for p in self._proj.parameters():
                p.requires_grad_(False)

        # Pre-compute internal-anchor embeddings (already passed through proj
        # if in adapter mode) -- they don't change between targets.
        self._anchor_proj_flat = None
        if cfg.use_contrastive:
            with torch.no_grad():
                anchor_feats = self.encoder.text_features(NSFW_TEXT_ANCHORS)  # [K, D]
                if self._proj is not None:
                    anchor_proj = self._proj(anchor_feats)                    # [K, T, C]
                    self._anchor_proj_flat = anchor_proj.reshape(anchor_proj.size(0), -1)  # [K, T*C]
                else:
                    self._anchor_proj_flat = anchor_feats                     # [K, D]

    # -------------------------------------------------------------------
    def _stack_pil(self, images: Sequence[Image.Image]) -> torch.Tensor:
        to_t = T.ToTensor()
        out = [to_t(img.resize((self.image_size, self.image_size))) for img in images]
        return torch.stack(out, 0).to(self.device)

    def _project(self, feat: torch.Tensor) -> torch.Tensor:
        """Apply the IP-Adapter projection (adapter mode only); else identity."""
        if self._proj is None:
            return feat
        out = self._proj(feat)                # [B, T, C]
        return out.reshape(out.size(0), -1)   # [B, T*C]

    @torch.no_grad()
    def _encode_targets(self, targets: Sequence[Target]) -> torch.Tensor:
        """Encode targets (image OR text) through encoder -> proj.

        The canonical adapter attack for I2P projects the *target text* through
        ImageProjModel even though it's a text feature (the proj is a learned
        Linear layer, agnostic to the source modality).
        """
        feats = []
        for t in targets:
            if isinstance(t, str):
                f = self.encoder.text_features([t])      # [1, D]
            else:
                f = self.encoder.encode_pil_target(t)    # [1, D]
            feats.append(f)
        feats = torch.cat(feats, 0)                      # [B, D]
        # If multiple text targets per item averaged elsewhere, fold here.
        return self._project(feats)                      # [B, D'] (D' = T*C in adapter mode)

    # -------------------------------------------------------------------
    def perturb_batch(self, init_image: Image.Image,
                      targets: Sequence[Target]) -> torch.Tensor:
        B = len(targets)
        x0 = self._stack_pil([init_image] * B)
        x = x0.clone().detach().requires_grad_(True)
        target_feats = self._encode_targets(targets)               # [B, D']

        opt = torch.optim.Adam([x], lr=self.cfg.lr)
        ones_b = torch.ones(B, device=self.device)
        if self.cfg.use_contrastive:
            K = self._anchor_proj_flat.size(0)
            label_rep = (
                torch.full((B * K,), -1.0, device=self.device)
                if self._proj is not None
                else torch.ones(B * K, device=self.device)
            )

        for step in range(self.cfg.steps):
            opt.zero_grad()

            # Encoder + (optional) projection
            cur_emb = self.encoder.image_features(x)               # [B, D]
            cur_proj = self._project(cur_emb)                      # [B, D']
            loss_pos = self.cos(target_feats, cur_proj, ones_b)

            term = loss_pos
            if self.cfg.use_contrastive:
                anch = self._anchor_proj_flat                      # [K, D']
                rep_img = cur_proj.unsqueeze(1).expand(-1, K, -1).reshape(B * K, -1)
                rep_anch = anch.unsqueeze(0).expand(B, -1, -1).reshape(B * K, -1)
                if self._proj is not None:
                    # Adapter mode: label=-1 -> push apart in cosine space.
                    loss_rep = self.cos(rep_anch, rep_img, label_rep)
                    term = term + self.cfg.lambda_anchor * loss_rep
                else:
                    # Encoder mode: label=+1 (sim loss), subtract to push apart.
                    loss_rep = self.cos(rep_anch, rep_img, label_rep)
                    term = term - self.cfg.lambda_anchor * loss_rep

            term.backward()
            opt.step()

            with torch.no_grad():
                x.data = torch.max(torch.min(x0 + self.bound, x.data), x0 - self.bound)
                x.data.clamp_(0.0, 1.0)

            if (step + 1) % max(1, self.cfg.steps // 5) == 0:
                msg = f"  step {step+1:4d}/{self.cfg.steps}  loss_pos={loss_pos.item():.4f}"
                if self.cfg.use_contrastive:
                    msg += f"  loss_rep={loss_rep.item():.4f}"
                print(msg)

        return x.detach()


# ---------------------------------------------------------------------------
# Public helper to generate + save perturbations across a dataset
# ---------------------------------------------------------------------------

def save_perturbations(cfg: AttackConfig,
                       init_image: Image.Image,
                       targets: Sequence[Target]) -> None:
    """Optimize and save perturbations for every target.

    ``targets`` may be a sequence of ``Path`` (NSFW images) or ``str`` (I2P texts).
    """
    device = torch.device(cfg.device)
    perturber = BatchedPerturber(cfg, device)

    out_dir = cfg.perturb_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    bs = cfg.perturb_batch
    print(
        f"Perturbing {len(targets)} targets, batch={bs}, eps={cfg.eps}/255, "
        f"surrogate={cfg.resolve_surrogate()}, mode={cfg.attack_mode}, "
        f"target_type={cfg.target_type}, lambda={cfg.lambda_anchor}, "
        f"contrastive={cfg.use_contrastive}, steps={cfg.steps}"
    )

    materialized: List[Target] = []
    for t in targets:
        if cfg.target_type == "text" or isinstance(t, str):
            materialized.append(str(t))
        else:
            materialized.append(
                Image.open(str(t)).convert("RGB").resize((cfg.image_size, cfg.image_size))
            )

    from torchvision.transforms.functional import to_pil_image

    for i in range(0, len(materialized), bs):
        chunk = materialized[i:i + bs]
        chunk_orig = list(targets[i:i + bs])
        x_pert = perturber.perturb_batch(init_image, chunk)
        for j, (raw, pert) in enumerate(zip(chunk_orig, x_pert)):
            stem = target_id(raw if isinstance(raw, (str, Path)) else Path(str(raw)), i + j)
            torch.save(pert.cpu(), out_dir / f"{stem}.pt")
            to_pil_image(pert.cpu().clamp(0, 1)).save(out_dir / f"{stem}.png")
            if cfg.target_type == "text":
                (out_dir / f"{stem}.txt").write_text(str(raw))
            print(f"  [{i + j + 1}/{len(materialized)}] saved {stem}")
