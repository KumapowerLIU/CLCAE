"""Three reconstruction branches and two shared terms from the released recipe."""

from argparse import Namespace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .contrastive import ContrastiveID
from .perceptual import LPIPS, Similarity


class InversionLoss(nn.Module):
    """Keep the original sum, branch order, negatives and feature gradient boundary."""

    def __init__(self, opts: Namespace):
        super().__init__()
        self.opts = opts
        if opts.id_lambda > 0 and opts.moco_lambda > 0:
            raise ValueError("Select only one of ID and MoCo.")
        if opts.lpips_lambda > 0 or opts.lpips_lambda_crop > 0:
            self.lpips = LPIPS(opts.alexnet_weights, opts.lpips_weights)
        if opts.id_lambda > 0:
            self.similarity = Similarity(ir_se50=opts.ir_se50)
        if opts.moco_lambda > 0:
            self.similarity = Similarity(moco=opts.moco)
        if opts.contrastive_lambda > 0:
            self.alignment = ContrastiveID(opts)
        self.requires_grad_(False).eval()

    def forward(
        self,
        x: Tensor,
        y: Tensor,
        x_rec: Tensor,
        x_avg: Tensor,
        latent_refine: Tensor,
        latent_base: Tensor,
        feature_offset: Tensor,
        feature_refine: Tensor,
        image_ww: Tensor | None,
        image_w: Tensor | None,
        latent_avg: Tensor,
    ) -> tuple[Tensor, dict[str, float]]:
        cfg = self.opts
        images = [("", x_rec), ("_ww", image_ww), ("_w", image_w)]
        branches = [(suffix, image) for suffix, image in images if image is not None]
        terms: dict[str, Tensor] = {}
        total = x_rec.new_zeros(())

        def add(name: str, value: Tensor, weight: float) -> None:
            nonlocal total
            terms[name] = value.detach()
            total = total + value * weight

        def similarity(name: str, weight: float) -> None:
            with torch.no_grad():
                target = self.similarity.encode(y)
                source = target if x is y else self.similarity.encode(x)
                baseline = torch.stack([a.dot(b) for a, b in zip(target, source, strict=True)])
            for suffix, pred in branches:
                loss, scores = self.similarity(pred, target)
                add(name + suffix, loss, weight)
                terms["id_improve" + suffix] = (scores.detach() - baseline).mean()

        if cfg.id_lambda > 0:
            similarity("loss_id", cfg.id_lambda)
        if cfg.l2_lambda > 0:
            for suffix, pred in branches:
                add("loss_l2" + suffix, F.mse_loss(pred, y), cfg.l2_lambda)

        if cfg.lpips_lambda > 0:
            # The old for...else replaced the multiscale sum with one full-size
            # evaluation. With the flag off, all three contributions were zero.
            target = self.lpips.encode(y) if cfg.multi_scale_lpips else None
            for suffix, pred in branches:
                value = self.lpips(pred, target) if target is not None else y.new_zeros(())
                add("loss_lpips" + suffix, value, cfg.lpips_lambda)

        if cfg.lpips_lambda_crop > 0 or cfg.l2_lambda_crop > 0:
            # Historical options (off in both releases) compared x to y directly.
            src, tgt = x[:, :, 35:223, 32:220], y[:, :, 35:223, 32:220]
            if cfg.lpips_lambda_crop > 0:
                add(
                    "loss_lpips_crop",
                    self.lpips(src, self.lpips.encode(tgt)),
                    cfg.lpips_lambda_crop,
                )
            if cfg.l2_lambda_crop > 0:
                add("loss_l2_crop", F.mse_loss(src, tgt), cfg.l2_lambda_crop)
        if cfg.w_norm_lambda > 0:
            w = latent_refine - latent_avg if cfg.start_from_latent_avg else latent_refine
            add("loss_w_norm", w.norm(2, dim=(1, 2)).sum() / len(w), cfg.w_norm_lambda)
        if cfg.moco_lambda > 0:
            similarity("loss_moco", cfg.moco_lambda)
        if cfg.feature_matching_lambda > 0:
            feature = F.mse_loss(feature_offset, feature_refine.detach())
            add("loss_feature", feature, cfg.feature_matching_lambda)
        if cfg.contrastive_lambda > 0 and image_w is not None:
            w = latent_base[:, :1] if latent_base.ndim == 3 else latent_base.unsqueeze(1)
            alignment = self.alignment(image_w, x_avg, w, latent_avg)
            add("loss_contras", alignment, cfg.contrastive_lambda)

        terms["loss"] = total.detach()
        # Transfer metrics once, without retaining any activation graph.
        return total, dict(zip(terms, torch.stack(list(terms.values())).tolist(), strict=True))
