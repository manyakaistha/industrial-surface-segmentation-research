import torch
import torch.nn.functional as F
from src.models.segmentation import probabilities
from src.training.distributed import distributed_active, distributed_world
import torch.distributed as dist


def lovasz_softmax_per_image(probabilities, labels, valid=None, weights=None):
    """Mean per-image Lovasz extension over present classes, including background.

    Absent foreground classes are omitted here; the unchanged CE term still
    supervises every background pixel. Equal local batch sizes make DDP's mean
    gradient equal to the global per-image mean. Sort and loss use float32.
    Optional `valid` (B,H,W) drops ignored pixels; `weights` (B,) scales each image.
    """
    image_losses = []
    for i, (probability, target) in enumerate(zip(probabilities.float(), labels)):
        flat = probability.flatten(1)
        target = target.flatten()
        if valid is not None:
            keep = valid[i].flatten()
            flat, target = flat[:, keep], target[keep]
        class_losses = []
        for c in range(flat.shape[0]):
            foreground = (target == c).float()
            if not foreground.any():
                continue
            errors, order = (foreground - flat[c]).abs().sort(descending=True)
            foreground = foreground[order]
            total = foreground.sum()
            intersection = total - foreground.cumsum(0)
            union = total + (1 - foreground).cumsum(0)
            gradient = 1 - intersection / union.clamp_min(1)
            gradient = torch.cat((gradient[:1], gradient[1:] - gradient[:-1]))
            class_losses.append(torch.dot(errors, gradient))
        if not class_losses:  # fully ignored image
            image_losses.append(probability.sum() * 0)
            continue
        loss = torch.stack(class_losses).mean()
        image_losses.append(loss if weights is None else loss * weights[i])
    return torch.stack(image_losses).mean()


class SegmentationLoss(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer(
            "weights", torch.tensor(cfg.pos_weight, dtype=torch.float32)
        )
        self.register_buffer(
            "kd_weights",
            torch.tensor([1.0] + list(cfg.pseudo_kd_pos_weight), dtype=torch.float32),
        )

    def _reduce_dice(self, numerators, counts):
        per_dice = numerators / counts.clamp_min(1)
        if self.cfg.dice_reduction == "class_balanced":
            active = (counts > 0).float()
            return (per_dice * active).sum() / active.sum().clamp_min(1), per_dice
        if self.cfg.dice_reduction == "hybrid":
            active = (counts > 0).float()
            cb = (per_dice * active).sum() / active.sum().clamp_min(1)
            pp = numerators.sum() / counts.sum().clamp_min(1)
            return 0.5 * cb + 0.5 * pp, per_dice
        return numerators.sum() / counts.sum().clamp_min(1), per_dice

    def forward(
        self, logits, target, distributed=True, sample_weight=None, is_pseudo=None
    ):
        if sample_weight is not None:
            if self.cfg.pseudo_soft:
                return self.soft_masked_forward(
                    logits, target, sample_weight, is_pseudo, distributed
                )
            return self.masked_forward(logits, target, sample_weight, distributed)
        z, y = logits.float(), target.float()
        c = self.cfg.specialist_class
        if c >= 0:
            # Exact binary log odds: selected softmax channel versus all others.
            binary = (
                z[:, c]
                if self.cfg.head == "sigmoid"
                else z[:, c + 1]
                - torch.logsumexp(torch.cat((z[:, : c + 1], z[:, c + 2 :]), 1), 1)
            )
            bce = F.binary_cross_entropy_with_logits(
                binary, y[:, c], pos_weight=self.weights[c]
            )
            p = binary.sigmoid()
            area = y[:, c].sum((1, 2))
            present = (area > 0).float()
            count = present.sum()
            world = distributed_world() if distributed and distributed_active() else 1
            if world > 1:
                count = count.clone()
                dist.all_reduce(count)
            dice = 1 - (2 * (p * y[:, c]).sum((1, 2)) + 1e-6) / (
                p.sum((1, 2)) + area + 1e-6
            )
            dice_loss = (dice * present).sum() * world / count.clamp_min(1)
            total = self.cfg.bce_weight * bce + self.cfg.dice_weight * dice_loss
            parts = dict(
                total=total.detach(), bce=bce.detach(), dice=dice_loss.detach()
            )
            for i, suffix in enumerate("abcd"):
                parts[f"bce_{suffix}"] = bce.detach() if i == c else total.detach() * 0
                parts[f"dice_{suffix}"] = (
                    dice_loss.detach() if i == c else total.detach() * 0
                )
            return total, parts
        if self.cfg.head == "sigmoid":
            dense = F.binary_cross_entropy_with_logits(
                z, y, pos_weight=self.weights[None, :, None, None], reduction="none"
            )
            per_bce = dense.mean(dim=(0, 2, 3))
            bce = per_bce.mean()
        else:
            if torch.any(y.sum(1) > 1):
                raise ValueError("softmax requires disjoint labels")
            labels = torch.where(y.sum(1) > 0, y.argmax(1) + 1, 0)
            dense = F.cross_entropy(
                z,
                labels,
                weight=torch.cat((self.weights.new_ones(1), self.weights)),
                reduction="none",
            )
            bce = dense.mean()
            per_bce = torch.stack(
                [(dense * (labels == c + 1)).mean() for c in range(4)]
            )
        p = probabilities(z, self.cfg.head)
        area = y.sum((2, 3))
        dice = 1 - (2 * (p * y).sum((2, 3)) + 1e-6) / (p.sum((2, 3)) + area + 1e-6)
        present = (area > 0).float()
        counts = present.sum(0)
        world = distributed_world() if distributed and distributed_active() else 1
        if world > 1:
            counts = counts.clone()
            dist.all_reduce(counts)
        # DDP averages gradients across ranks: scale local numerator by world so
        # the resulting gradient matches the global positive-pair/class objective.
        numerators = (dice * present).sum(0) * world
        dice_loss, per_dice = self._reduce_dice(numerators, counts)
        overlap = (
            lovasz_softmax_per_image(z.softmax(1), labels)
            if self.cfg.overlap_loss == "lovasz_softmax"
            else dice_loss
        )
        total = self.cfg.bce_weight * bce + self.cfg.dice_weight * overlap
        presence = None
        if self.cfg.presence_weight > 0:
            # Pair-level presence: soft max (top-k mean) of each class map vs GT pair presence; targets empty-pair FPs and misses.
            q = (
                p.flatten(2)
                .topk(min(self.cfg.presence_topk, p[0, 0].numel()), dim=2)
                .values.mean(2)
                .clamp(1e-6, 1 - 1e-6)
            )
            presence = F.binary_cross_entropy(q.float(), present)
            total = total + self.cfg.presence_weight * presence
        parts = dict(total=total.detach(), bce=bce.detach(), dice=dice_loss.detach())
        if presence is not None:
            parts["presence"] = presence.detach()
        if self.cfg.overlap_loss == "lovasz_softmax":
            parts["lovasz"] = overlap.detach()
        for c, suffix in enumerate("abcd"):
            parts[f"bce_{suffix}"] = per_bce[c].detach()
            parts[f"dice_{suffix}"] = per_dice[c].detach()
        return total, parts

    def masked_forward(self, logits, target, sample_weight, distributed=True):
        """Generalist loss with ignore pixels and per-sample weights (pseudo-label batches).

        Ignored pixels carry a negative value in every class channel (dataset IGNORE). They are
        removed from CE/BCE numerator and denominator (mean over valid pixels), from dice
        intersection/prediction/area sums, from Lovasz, and from the presence top-k. Sample
        weights multiply each image's contribution; denominators (valid-pixel count, positive
        pair counts) are unweighted, so weight 1 and no ignored pixels reproduce forward().
        """
        if self.cfg.specialist_class >= 0:
            raise ValueError(
                "ignore/sample-weight loss supports generalist models only"
            )
        z, raw = logits.float(), target.float()
        w = sample_weight.to(z.device, torch.float32)
        valid = (raw >= 0).all(1)
        vf = valid.float()
        y = raw.clamp_min(0) * vf[:, None]
        pixel_weight = vf * w[:, None, None]
        denominator = vf.sum().clamp_min(1)
        if self.cfg.head == "sigmoid":
            dense = F.binary_cross_entropy_with_logits(
                z, y, pos_weight=self.weights[None, :, None, None], reduction="none"
            )
            per_bce = (dense * pixel_weight[:, None]).sum((0, 2, 3)) / denominator
            bce = per_bce.mean()
        else:
            if torch.any(y.sum(1) > 1):
                raise ValueError("softmax requires disjoint labels")
            labels = torch.where(y.sum(1) > 0, y.argmax(1) + 1, 0)
            dense = (
                F.cross_entropy(
                    z,
                    labels,
                    weight=torch.cat((self.weights.new_ones(1), self.weights)),
                    reduction="none",
                )
                * pixel_weight
            )
            bce = dense.sum() / denominator
            per_bce = torch.stack(
                [(dense * (labels == c + 1)).sum() / denominator for c in range(4)]
            )
        p = probabilities(z, self.cfg.head) * vf[:, None]
        area = y.sum((2, 3))
        dice = 1 - (2 * (p * y).sum((2, 3)) + 1e-6) / (p.sum((2, 3)) + area + 1e-6)
        present = (area > 0).float()
        counts = present.sum(0)
        world = distributed_world() if distributed and distributed_active() else 1
        if world > 1:
            counts = counts.clone()
            dist.all_reduce(counts)
        numerators = (dice * present * w[:, None]).sum(0) * world
        dice_loss, per_dice = self._reduce_dice(numerators, counts)
        overlap = (
            lovasz_softmax_per_image(z.softmax(1), labels, valid, w)
            if self.cfg.overlap_loss == "lovasz_softmax"
            else dice_loss
        )
        total = self.cfg.bce_weight * bce + self.cfg.dice_weight * overlap
        presence = None
        if self.cfg.presence_weight > 0:
            q = (
                p.flatten(2)
                .topk(min(self.cfg.presence_topk, p[0, 0].numel()), dim=2)
                .values.mean(2)
                .clamp(1e-6, 1 - 1e-6)
            )
            # Absent class in an image with ignored pixels: presence unknown, so the pair is skipped.
            known = ((present > 0) | valid.flatten(1).all(1)[:, None]).float()
            pairs = (
                F.binary_cross_entropy(q.float(), present, reduction="none")
                * known
                * w[:, None]
            )
            presence = pairs.sum() / known.sum().clamp_min(1)
            total = total + self.cfg.presence_weight * presence
        parts = dict(total=total.detach(), bce=bce.detach(), dice=dice_loss.detach())
        if presence is not None:
            parts["presence"] = presence.detach()
        if self.cfg.overlap_loss == "lovasz_softmax":
            parts["lovasz"] = overlap.detach()
        for c, suffix in enumerate("abcd"):
            parts[f"bce_{suffix}"] = per_bce[c].detach()
            parts[f"dice_{suffix}"] = per_dice[c].detach()
        return total, parts

    def soft_masked_forward(
        self, logits, target, sample_weight, is_pseudo=None, distributed=True
    ):
        """Mixed real (hard binary) + calibrated soft-KD pseudo loss for 5-way generalist softmax.

        Real samples use standard weighted CE (pos_weight) + soft Dice over present GT classes.
        Soft pseudo samples use calibrated 5-class Soft-CE (gentle kd_weights) + Soft Expected-Dice
        over classes with soft teacher mass > 25 px.
        """
        if self.cfg.specialist_class >= 0 or self.cfg.head != "softmax":
            raise ValueError("soft_masked_forward requires generalist softmax")
        z = logits.float()
        y = target.float().clamp(0.0, 1.0)
        w = sample_weight.to(z.device, torch.float32)
        if is_pseudo is None:
            is_pseudo = w != 1.0
        else:
            is_pseudo = is_pseudo.to(z.device, torch.bool)

        # Ensure valid 5-class target simplex on every sample (real binary masks are already disjoint)
        y_sum = y.sum(1, keepdim=True)
        y = torch.where(y_sum > 1.0, y / y_sum.clamp_min(1e-6), y)
        y_bg = (1.0 - y.sum(1, keepdim=True)).clamp(0.0, 1.0)
        q5 = torch.cat((y_bg, y), dim=1)

        log_p5 = F.log_softmax(z, dim=1)
        real_w5 = torch.cat((self.weights.new_ones(1), self.weights))[
            None, :, None, None
        ]
        kd_w5 = self.kd_weights[None, :, None, None]
        w5 = torch.where(is_pseudo[:, None, None, None], kd_w5, real_w5)

        dense = -(w5 * q5 * log_p5).sum(1) * w[:, None, None]
        bce = dense.mean()
        per_bce = torch.stack(
            [
                (
                    -(w5[:, c + 1] * q5[:, c + 1] * log_p5[:, c + 1]) * w[:, None, None]
                ).mean()
                for c in range(4)
            ]
        )

        p = probabilities(z, "softmax")
        area = y.sum((2, 3))
        dice = 1.0 - (2.0 * (p * y).sum((2, 3)) + 1e-6) / (p.sum((2, 3)) + area + 1e-6)
        # Real samples: any GT pixel (>0). Soft pseudo samples: require soft mass >= 25 px so empty noise isn't scored as positive
        thresh = torch.where(
            is_pseudo[:, None], area.new_full((1, 1), 25.0), area.new_zeros((1, 1))
        )
        present = (area > thresh).float()
        counts = present.sum(0)
        world = distributed_world() if distributed and distributed_active() else 1
        if world > 1:
            counts = counts.clone()
            dist.all_reduce(counts)
        numerators = (dice * present * w[:, None]).sum(0) * world
        dice_loss, per_dice = self._reduce_dice(numerators, counts)

        total = self.cfg.bce_weight * bce + self.cfg.dice_weight * dice_loss
        parts = dict(total=total.detach(), bce=bce.detach(), dice=dice_loss.detach())
        for c, suffix in enumerate("abcd"):
            parts[f"bce_{suffix}"] = per_bce[c].detach()
            parts[f"dice_{suffix}"] = per_dice[c].detach()
        return total, parts
