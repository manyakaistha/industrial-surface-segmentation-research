import csv
import torch
from src.config import CLASSES

class DistributedWeightedSampler(torch.utils.data.Sampler):
    """One deterministic global weighted draw, partitioned by rank; equal step counts."""
    def __init__(self, records, cfg, rank, world):
        self.weights=sampling_weights(records,cfg)
        self.rank,self.world,self.seed,self.epoch=rank,world,cfg.seed,0
        self.count=(len(records)+world-1)//world

    def set_epoch(self,epoch):
        self.epoch=epoch

    def __len__(self):
        return self.count

    def __iter__(self):
        generator=torch.Generator().manual_seed(self.seed+self.epoch)
        indices=torch.multinomial(self.weights,self.count*self.world,replacement=True,generator=generator)
        return iter(indices[self.rank::self.world].tolist())

def sampling_weights(records, cfg):
    """Bounded sqrt inverse image prevalence from the training partition only.

    Clean images keep weight 1; multi-class images take the maximum class weight
    rather than multiplying. Validation/test always retain their natural distribution.
    """
    present = torch.tensor([[bool(rle.strip()) for rle in r['rles']] for r in records], dtype=torch.bool)
    if cfg.specialist_class >= 0:
        present = present[:, cfg.specialist_class:cfg.specialist_class+1]
    rates = present.float().mean(0)
    per_class = rates.clamp_min(1/len(records)).rsqrt().clamp(max=cfg.sampling_max_weight)
    weights = torch.where(present, per_class[None], 1.0).amax(1).double()
    if cfg.test_mix_weights:
        with open(cfg.test_mix_weights) as f:
            mix = {row['image_id']: float(row['weight']) for row in csv.DictReader(f)}
        weights = weights*torch.tensor([mix[r['image_id']] for r in records], dtype=torch.double)
    return weights

def select_records(records, fold, training, limit=0):
    subset = sorted([r for r in records if (r['fold'] != fold) == training], key=lambda r: r['image_id'])
    if not limit or limit >= len(subset):
        return subset
    # Only for smoke tests: stable class-positive canaries plus clean images, explicitly not OOF.
    selected = []
    for cls in range(4):
        for r in subset:
            if r['rles'][cls].strip() and r not in selected:
                selected.append(r)
                break
    for r in subset:
        if r not in selected:
            selected.append(r)
        if len(selected) >= limit:
            break
    return selected[:limit]

def fixed_canaries(records):
    return {CLASSES[c]: next((i for i,r in enumerate(records) if r['rles'][c].strip()), None) for c in range(4)}
