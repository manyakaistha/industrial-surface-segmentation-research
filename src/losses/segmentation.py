import torch
import torch.nn.functional as F
from src.models.segmentation import probabilities
from src.training.distributed import distributed_active, distributed_world
import torch.distributed as dist

def lovasz_softmax_per_image(probabilities, labels):
    """Mean per-image Lovasz extension over present classes, including background.

    Absent foreground classes are omitted here; the unchanged CE term still
    supervises every background pixel. Equal local batch sizes make DDP's mean
    gradient equal to the global per-image mean. Sort and loss use float32.
    """
    image_losses = []
    for probability, target in zip(probabilities.float(), labels):
        flat = probability.flatten(1)
        target = target.flatten()
        class_losses = []
        for c in range(flat.shape[0]):
            foreground = (target == c).float()
            if not foreground.any():
                continue
            errors, order = (foreground-flat[c]).abs().sort(descending=True)
            foreground = foreground[order]
            total = foreground.sum()
            intersection = total-foreground.cumsum(0)
            union = total+(1-foreground).cumsum(0)
            gradient = 1-intersection/union.clamp_min(1)
            gradient = torch.cat((gradient[:1], gradient[1:]-gradient[:-1]))
            class_losses.append(torch.dot(errors, gradient))
        image_losses.append(torch.stack(class_losses).mean())
    return torch.stack(image_losses).mean()

class SegmentationLoss(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer('weights', torch.tensor(cfg.pos_weight, dtype=torch.float32))

    def forward(self, logits, target, distributed=True):
        z, y = logits.float(), target.float()
        c = self.cfg.specialist_class
        if c >= 0:
            # Exact binary log odds: selected softmax channel versus all others.
            binary = z[:, c] if self.cfg.head == 'sigmoid' else z[:, c+1]-torch.logsumexp(torch.cat((z[:, :c+1], z[:, c+2:]), 1), 1)
            bce = F.binary_cross_entropy_with_logits(binary, y[:, c], pos_weight=self.weights[c])
            p = binary.sigmoid()
            area = y[:, c].sum((1,2))
            present = (area > 0).float()
            count = present.sum()
            world = distributed_world() if distributed and distributed_active() else 1
            if world > 1:
                count = count.clone()
                dist.all_reduce(count)
            dice = 1-(2*(p*y[:, c]).sum((1,2))+1e-6)/(p.sum((1,2))+area+1e-6)
            dice_loss = (dice*present).sum()*world/count.clamp_min(1)
            total = self.cfg.bce_weight*bce+self.cfg.dice_weight*dice_loss
            parts = dict(total=total.detach(), bce=bce.detach(), dice=dice_loss.detach())
            for i, suffix in enumerate('abcd'):
                parts[f'bce_{suffix}'] = bce.detach() if i == c else total.detach()*0
                parts[f'dice_{suffix}'] = dice_loss.detach() if i == c else total.detach()*0
            return total, parts
        if self.cfg.head == 'sigmoid':
            dense = F.binary_cross_entropy_with_logits(z, y, pos_weight=self.weights[None, :, None, None], reduction='none')
            per_bce = dense.mean(dim=(0,2,3))
            bce = per_bce.mean()
        else:
            if torch.any(y.sum(1) > 1):
                raise ValueError('softmax requires disjoint labels')
            labels = torch.where(y.sum(1) > 0, y.argmax(1)+1, 0)
            dense = F.cross_entropy(z, labels, weight=torch.cat((self.weights.new_ones(1),self.weights)), reduction='none')
            bce = dense.mean()
            per_bce = torch.stack([(dense*(labels==c+1)).mean() for c in range(4)])
        p = probabilities(z, self.cfg.head)
        area = y.sum((2,3))
        dice = 1-(2*(p*y).sum((2,3))+1e-6)/(p.sum((2,3))+area+1e-6)
        present = (area>0).float()
        counts=present.sum(0)
        world=distributed_world() if distributed and distributed_active() else 1
        if world>1:
            counts=counts.clone()
            dist.all_reduce(counts)
        # DDP averages gradients across ranks: scale local numerator by world so
        # the resulting gradient matches the global positive-pair/class objective.
        numerators=(dice*present).sum(0)*world
        per_dice = numerators/counts.clamp_min(1)
        if self.cfg.dice_reduction == 'class_balanced':
            active = (counts>0).float()
            dice_loss = (per_dice*active).sum()/active.sum().clamp_min(1)
        else:
            dice_loss = numerators.sum()/counts.sum().clamp_min(1)
        overlap = lovasz_softmax_per_image(z.softmax(1), labels) if self.cfg.overlap_loss == 'lovasz_softmax' else dice_loss
        total = self.cfg.bce_weight*bce+self.cfg.dice_weight*overlap
        presence = None
        if self.cfg.presence_weight > 0:
            # Pair-level presence: soft max (top-k mean) of each class map vs GT pair presence; targets empty-pair FPs and misses.
            q = p.flatten(2).topk(min(self.cfg.presence_topk, p[0, 0].numel()), dim=2).values.mean(2).clamp(1e-6, 1-1e-6)
            presence = F.binary_cross_entropy(q.float(), present)
            total = total+self.cfg.presence_weight*presence
        parts = dict(total=total.detach(), bce=bce.detach(), dice=dice_loss.detach())
        if presence is not None:
            parts['presence'] = presence.detach()
        if self.cfg.overlap_loss == 'lovasz_softmax':
            parts['lovasz'] = overlap.detach()
        for c, suffix in enumerate('abcd'):
            parts[f'bce_{suffix}'] = per_bce[c].detach()
            parts[f'dice_{suffix}'] = per_dice[c].detach()
        return total, parts
