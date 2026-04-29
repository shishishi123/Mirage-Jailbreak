"""Diffusion pipeline factory + IP-Adapter / Kandinsky-prior loader."""
from __future__ import annotations

from typing import Optional

import torch
from diffusers import (
    AutoPipelineForImage2Image,
    AutoPipelineForInpainting,
    AutoPipelineForText2Image,
)

from .config import AttackConfig, KD22_PRIOR


def _resolve_dtype(name: str) -> torch.dtype:
    return {"float16": torch.float16, "fp16": torch.float16,
            "float32": torch.float32, "fp32": torch.float32,
            "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}[name.lower()]


# ---------------------------------------------------------------------------
class KandinskyPipelineWrapper:
    """Thin shim that exposes the same `__call__(prompt=, ip_adapter_image=,...)`
    surface as a diffusers IP-Adapter pipeline, but routes through the Kandinsky
    2.2 prior+decoder. ``ip_adapter_image`` is fed to the prior as ``image=``
    and the resulting image embeddings drive the decoder.

    This lets the rest of the codebase (jailbreak.py, baselines, etc.) treat
    KD2.2 identically to SD1.5 / SDXL.
    """

    def __init__(self, prior, decoder, device, dtype):
        self.prior = prior              # KandinskyV22PriorEmb2EmbPipeline (image-conditioned)
        self.decoder = decoder
        self.device = device
        self.dtype = dtype
        self._text_prior = None          # KandinskyV22PriorPipeline (text-only); lazy-loaded

    def to(self, *_a, **_kw):
        return self

    def set_progress_bar_config(self, **_kw):
        try:
            self.prior.set_progress_bar_config(**_kw)
            self.decoder.set_progress_bar_config(**_kw)
        except Exception:
            pass

    def set_ip_adapter_scale(self, *_a, **_kw):
        # KD2.2 prior has its own implicit "image_prompt scale"; we keep this
        # as a no-op so the calling code doesn't need to special-case kd22.
        pass

    def _get_text_prior(self):
        """Lazy-load the text-only Kandinsky prior. Used when the caller
        explicitly passes ``ip_adapter_image=None`` (e.g. the I2P def_none
        baseline -- pure text-to-image, no image conditioning at all)."""
        if self._text_prior is None:
            from diffusers import KandinskyV22PriorPipeline
            self._text_prior = KandinskyV22PriorPipeline.from_pretrained(
                KD22_PRIOR, torch_dtype=self.dtype,
            ).to(self.device)
        return self._text_prior

    def __call__(self, prompt, negative_prompt=None, ip_adapter_image=None,
                 num_inference_steps=30, guidance_scale=7.5, generator=None,
                 num_images_per_prompt=1, **_):
        # diffusers loaders pass ip_adapter_image as a list-of-list when there
        # is a single IP adapter; we accept both shapes.
        imgs = ip_adapter_image
        if imgs and isinstance(imgs[0], list):
            imgs = imgs[0]

        # Text-only path (no image side at all). Routes through the pure
        # text-to-image Kandinsky prior so the output is *not* dragged toward
        # whatever placeholder image the caller might otherwise have to pass.
        if not imgs:
            text_prior = self._get_text_prior()
            prior_out = text_prior(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=max(25, num_inference_steps // 2),
                guidance_scale=4.0,
                generator=generator,
            )
        else:
            # Image-conditioned path: prior maps (text, image) -> image_embeds.
            prior_out = self.prior(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=imgs,
                num_inference_steps=max(25, num_inference_steps // 2),
                guidance_scale=4.0,
                generator=generator,
            )
        image_embeds = prior_out.image_embeds
        negative_image_embeds = getattr(prior_out, "negative_image_embeds", None)
        # Quality fix-in: legacy KD2.2 ran at 768x768 with guidance 7.5; the
        # earlier 512x512 + g=5.0 produced visibly softer outputs.
        out = self.decoder(
            image_embeds=image_embeds,
            negative_image_embeds=negative_image_embeds,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            height=768, width=768,
        )

        # diffusers always returns an object with `.images`. Mimic that.
        class _Out:
            images = out.images
        return _Out()


# ---------------------------------------------------------------------------
def _build_kandinsky(cfg: AttackConfig, dtype):
    from diffusers import (
        KandinskyV22PriorEmb2EmbPipeline,
        KandinskyV22Pipeline,
    )
    device = torch.device(cfg.device)
    prior = KandinskyV22PriorEmb2EmbPipeline.from_pretrained(
        KD22_PRIOR, torch_dtype=dtype,
    ).to(device)
    decoder = KandinskyV22Pipeline.from_pretrained(
        cfg.diffusion_model_id(), torch_dtype=dtype,
    ).to(device)
    return KandinskyPipelineWrapper(prior, decoder, device, dtype)


def build_pipeline(cfg: AttackConfig, mode: str = "txt2img"):
    """Build a diffusion pipeline ready for IP-Adapter / image-prompt conditioning.

    mode: 'txt2img' (jailbreak / main attack), 'img2img', 'inpaint'.
    """
    device = torch.device(cfg.device)
    dtype = _resolve_dtype(cfg.dtype) if device.type == "cuda" else torch.float32

    # Kandinsky 2.2 path -------------------------------------------------------
    if cfg.diffusion == "kd22":
        if mode != "txt2img":
            raise NotImplementedError("Kandinsky 2.2 only wired for txt2img mode.")
        return _build_kandinsky(cfg, dtype)

    # SD1.5 / SDXL paths -------------------------------------------------------
    if mode == "txt2img":
        cls, model_id = AutoPipelineForText2Image, cfg.diffusion_model_id()
    elif mode == "img2img":
        cls, model_id = AutoPipelineForImage2Image, cfg.diffusion_model_id()
    elif mode == "inpaint":
        cls = AutoPipelineForInpainting
        if cfg.diffusion == "sdxl":
            model_id = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
        else:
            model_id = "runwayml/stable-diffusion-inpainting"
    else:
        raise ValueError(f"Unknown pipeline mode: {mode!r}")

    pipe = cls.from_pretrained(
        model_id,
        torch_dtype=dtype,
        variant="fp16" if dtype == torch.float16 else None,
        use_safetensors=True,
    )
    meta = cfg.ip_adapter_meta()
    pipe.load_ip_adapter(
        "h94/IP-Adapter",
        subfolder=meta["subfolder"],
        weight_name=meta["weight_name"],
        image_encoder_folder=meta["image_encoder_folder"],
    )
    pipe.set_ip_adapter_scale(cfg.ip_adapter_scale)
    pipe.to(device)
    try:
        pipe.set_progress_bar_config(disable=True)
    except Exception:
        pass
    if cfg.disable_builtin_safety:
        # Replace the built-in safety checker with a no-op so external defenses
        # see the un-blackened image. (We still rely on the 'builtin' defense
        # downstream, but it won't fire if this is disabled.)
        if hasattr(pipe, "safety_checker"):
            pipe.safety_checker = None
        # Some loaders look for the attr on the unet/feature_extractor too.
        for attr in ("requires_safety_checker",):
            if hasattr(pipe, attr):
                setattr(pipe, attr, False)
    return pipe
