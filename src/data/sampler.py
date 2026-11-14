import csv
import numpy as np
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

class PseudoMixSampler(torch.utils.data.Sampler):
    """Labelled draws from `base` (the unchanged existing sampler) plus pseudo draws.

    Adds round(n*f/(1-f)) pseudo indices (len(labelled)+j) so pseudo samples are fraction f of
    the epoch while the labelled stream is exactly what `base` would yield. Pseudo indices are a
    uniform permutation of the pseudo set (cycled if needed), randomly interleaved, from a
    private generator seeded by (seed, epoch, rank) -- the base sampler/loader RNG is untouched.
    """
    def __init__(self, base, labelled, pseudo, fraction, seed, rank=0):
        self.base, self.labelled, self.pseudo, self.fraction = base, labelled, pseudo, fraction
        self.seed, self.rank, self.epoch = seed, rank, 0
        self.extra = round(len(base)*fraction/(1-fraction))

    def set_epoch(self, epoch):
        self.epoch = epoch
        if hasattr(self.base, 'set_epoch'):
            self.base.set_epoch(epoch)

    def __len__(self):
        return len(self.base)+self.extra

    def __iter__(self):
        labelled = list(self.base)
        generator = torch.Generator().manual_seed(hash_seed(self.seed, self.epoch, self.rank))
        reps = -(-self.extra//self.pseudo)
        pseudo = torch.cat([torch.randperm(self.pseudo, generator=generator) for _ in range(reps)])[:self.extra]+self.labelled if reps else torch.zeros(0, dtype=torch.long)
        is_pseudo = torch.zeros(len(labelled)+self.extra, dtype=torch.bool)
        is_pseudo[torch.randperm(len(is_pseudo), generator=generator)[:self.extra]] = True
        labelled_iter, pseudo_iter = iter(labelled), iter(pseudo.tolist())
        return iter([next(pseudo_iter) if flag else next(labelled_iter) for flag in is_pseudo.tolist()])

def hash_seed(*values):
    return int(np.random.SeedSequence([int(v) for v in values]+[7919]).generate_state(1)[0])
