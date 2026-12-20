import csv
import os
from pathlib import Path
from collections import OrderedDict
import cv2
import numpy as np
import torch
from src.config import CLASSES, HEIGHT, WIDTH
from src.data.rle import rle_decode
from src.data.transforms import normalize_image, augment_image

def read_rows(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle))

def load_records(cfg):
    folds = read_rows(cfg.folds_path)
    if len(folds) != 11393 or len({r['image_id'] for r in folds}) != 11393:
        raise ValueError('canonical folds must cover 11,393 unique images')
    labels = {}
    for r in read_rows(Path(cfg.data_root)/'train.csv'):
        image_id, cls = r['image_id'], r['defect_type']
        if cls not in CLASSES or int(r['height']) != HEIGHT or int(r['width']) != WIDTH:
            raise ValueError('invalid label schema')
        record = labels.setdefault(image_id, {})
        if cls in record:
            raise ValueError('duplicate image/class annotation')
        record[cls] = r['mask_rle']
    if set(labels) != {r['image_id'] for r in folds}:
        raise ValueError('fold/label ID mismatch')
    records = []
    for r in folds:
        label = labels[r['image_id']]
        if set(label) != set(CLASSES) or int(r['fold']) not in range(5):
            raise ValueError('incomplete labels or invalid fold')
        combo = '+'.join(c for c in CLASSES if label[c].strip()) or 'clean'
        if combo != r['label_combo']:
            raise ValueError('fold label_combo mismatch')
        records.append(dict(image_id=r['image_id'], fold=int(r['fold']), rles=[label[c] for c in CLASSES]))
    return records

IGNORE = -1.0   # mask sentinel: every class channel of an ignored pixel holds IGNORE

def resolve_pseudo_path(cfg):
    path = Path(cfg.pseudo_labels)
    return path if path.is_absolute() else Path(cfg.data_root)/path

class PseudoLabels:
    """Teacher pseudo-labels for unlabeled test strips (hard label/conf npz OR soft probs_u8 npz).

    Hard mode (cfg.pseudo_soft=False): decompresses into uint8 (N,128,800) memmap (0=bg, 1..4=cls, 255=ignore).
    Soft mode (cfg.pseudo_soft=True): decompresses into uint8 (N,4,128,800) memmap (0..255 scaled probs, sum<=255).
    Workers reopen the memmap lazily, so DataLoader workers (incl. spawn/DDP) never pickle the label array.
    """
    def __init__(self, cfg, cache_dir):
        from src.utils.logging import sha256_file
        source = resolve_pseudo_path(cfg)
        if not source.is_file():
            raise FileNotFoundError(f'pseudo_labels not found: {source}')
        self.source, self.sha256, self.soft = source, sha256_file(source), bool(cfg.pseudo_soft)
        threshold = int(np.ceil(round(cfg.pseudo_confidence*255, 6)))
        cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
        tag = f'pseudo_soft_{self.sha256[:16]}.npy' if self.soft else f'pseudo_{self.sha256[:16]}_c{threshold}.npy'
        self.path = cache_dir/tag
        from src.training.distributed import distributed_active, distributed_rank
        builder = distributed_rank() == 0   # under DDP only rank 0 writes; the others wait at the barrier below
        with np.load(source, allow_pickle=False) as z:
            self.image_ids = [str(v) for v in z['image_ids']]
            if builder and not self.path.exists():
                if self.soft:
                    probs = z['probs_u8']
                    if probs.dtype != np.uint8 or probs.shape != (len(self.image_ids), 4, HEIGHT, WIDTH):
                        raise ValueError('soft pseudo npz needs uint8 probs_u8 shaped (N,4,128,800)')
                    tmp = cache_dir/f'{self.path.stem}.{os.getpid()}.tmp.npy'
                    np.save(tmp, probs)
                    os.replace(tmp, self.path)
                else:
                    label, conf = z['label'], z['conf']
                    if label.dtype != np.uint8 or label.shape != (len(self.image_ids), HEIGHT, WIDTH) or conf.shape != label.shape:
                        raise ValueError('pseudo npz needs uint8 label/conf shaped (N,128,800)')
                    counts = np.bincount(label.ravel(), minlength=256)
                    if counts[5:255].any():
                        raise ValueError('pseudo labels must be 0..4 or 255')
                    if threshold > 0:
                        label[conf < threshold] = 255
                    # Atomic publish (private temp file + rename): a crashed build never leaves a truncated cache.
                    tmp = cache_dir/f'{self.path.stem}.{os.getpid()}.tmp.npy'
                    np.save(tmp, label)
                    os.replace(tmp, self.path)
        if distributed_active():
            import torch.distributed as dist
            dist.barrier()
        if not self.path.exists():
            raise FileNotFoundError(f'pseudo-label cache {self.path} missing after rank 0 built it (output_dir must be shared by all ranks)')
        if len(set(self.image_ids)) != len(self.image_ids):
            raise ValueError('duplicate pseudo image IDs')
        self._labels = None

    def __len__(self):
        return len(self.image_ids)

    def __getstate__(self):
        return {k: (None if k == '_labels' else v) for k, v in self.__dict__.items()}

    def mask(self, index):
        """(4,H,W) float32: binary+IGNORE (hard mode) or continuous [0,1] calibrated probs (soft mode)."""
        if self._labels is None:
            self._labels = np.load(self.path, mmap_mode='r')
        if self.soft:
            return np.asarray(self._labels[index], dtype=np.float32) * (1.0 / 255.0)
        label = np.asarray(self._labels[index])
        mask = (label[None] == np.arange(1, 5, dtype=np.uint8)[:, None, None]).astype(np.float32)
        mask[:, label == 255] = IGNORE
        return mask

    def metadata(self, cfg):
        return dict(path=str(self.source), sha256=self.sha256, images=len(self), fraction=cfg.pseudo_fraction,
                    confidence=cfg.pseudo_confidence, weight=cfg.pseudo_weight, soft=self.soft, cache=str(self.path))

class SurfaceDataset(torch.utils.data.Dataset):
    """Labelled records occupy indices [0, len(records)); with `pseudo`, indices len(records)+j
    address pseudo sample j (test strip). __len__ stays the labelled count; only PseudoMixSampler
    emits pseudo indices, so validation/inference never see them."""
    def __init__(self, records, cfg, training=False, test=False, pseudo=None):
        self.records, self.cfg, self.training, self.test = records, cfg, training, test
        self.pseudo = pseudo
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.records)

    def raw_image(self, index):
        if index >= len(self.records):
            image_id = self.pseudo.image_ids[index-len(self.records)]
            return self._read(image_id, 'test', 'test/'+image_id)
        image_id = self.records[index]['image_id']
        return self._read(image_id, 'test' if self.test else 'train', image_id)

    def _read(self, image_id, split, key):
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key].copy()
        path = Path(self.cfg.data_root)/split/(image_id+'.jpg')
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (HEIGHT, WIDTH):
            raise ValueError(f'unreadable or wrong shape: {path}')
        if self.cfg.cache_images:
            self.cache[key] = image.copy()
            if len(self.cache) > self.cfg.cache_images:
                self.cache.popitem(last=False)
        return image

    def copy_paste(self, image, mask):
        """Poisson-blend one real rare-class component (policy copy_paste_classes, default a/b) from another
        record of THIS split onto the strip at the donor's rows, random column. Pasted pixels override other classes."""
        classes = self.cfg.augmentation.get('copy_paste_classes', [0, 1])
        if not hasattr(self, '_donors'):
            self._donors = {c: [i for i, r in enumerate(self.records) if r['rles'][c].strip()] for c in classes}
        c = int(np.random.choice([k for k in classes if self._donors[k]] or [-1]))
        if c < 0:
            return image, mask
        d = int(np.random.choice(self._donors[c]))
        comp = rle_decode(self.records[d]['rles'][c]).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(comp, connectivity=8)
        ok = [j for j in range(1, n) if stats[j, 4] >= 30]
        if not ok:
            return image, mask
        j = int(np.random.choice(ok)); x0, y0, w, h = stats[j, :4]
        if w > WIDTH-12 or h > HEIGHT-4:
            return image, mask
        piece = (labels[y0:y0+h, x0:x0+w] == j).astype(np.uint8)
        donor = self.raw_image(d)[y0:y0+h, x0:x0+w]
        ny = int(np.clip(y0, 2, HEIGHT-h-2))
        for _ in range(12):   # only paste onto steel: skip black off-strip margins
            nx = np.random.randint(6, WIDTH-w-5)
            if (image[max(0, ny-2):ny+h+2, max(0, nx-3):nx+w+3] > 12).mean() > .98:
                break
        else:
            return image, mask
        blend_mask = cv2.dilate(piece, np.ones((3, 3), np.uint8))*255
        try:
            out = cv2.seamlessClone(cv2.cvtColor(donor, cv2.COLOR_GRAY2BGR), cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), blend_mask,
                                    (int(nx+w//2), int(ny+h//2)), cv2.NORMAL_CLONE)
        except cv2.error:
            return image, mask
        image = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        placed = np.zeros((HEIGHT, WIDTH), bool); placed[ny:ny+h, nx:nx+w] = piece.astype(bool)
        mask = mask.copy(); mask[:, placed] = 0; mask[c, placed] = 1
        return image, mask

    # ---- rect_paste: compositing simulator for "other"-domain steel strips ----
    RECT_LOG_GAIN_SD = 0.2      # contrast: sd of log std-ratio between two copies is .23 (per copy ~.16)
    RECT_OFFSET_SD = 14.0       # brightness follows the target background (r=.83); per-copy residual ~14 grey levels
    RECT_MIN_AREA = 30

    def _rect_donors(self):
        """Donor bank built once per worker from THIS dataset's records only (training split => no val leakage).
        Each entry: (record index, class, x, y, w, h) of one 8-connected GT component."""
        if hasattr(self, '_rect_bank'):
            return self._rect_bank
        policy = self.cfg.augmentation
        allowed = None
        if policy.get('rect_paste_source', 'other') == 'other':
            path = Path(policy.get('rect_paste_membership', 'reports/source_other_train.csv'))
            if not path.exists():
                raise FileNotFoundError(f'rect_paste_source=other needs {path} (or use rect_paste_source=all)')
            allowed = {row['image_id'] for row in read_rows(path) if row['source'] == 'other'}
        bank = {c: [] for c in range(4)}
        clean = []
        for i, r in enumerate(self.records):
            if allowed is not None and r['image_id'] not in allowed:
                continue
            if not any(v.strip() for v in r['rles']):
                clean.append(i)
            for c, rle in enumerate(r['rles']):
                if not rle.strip():
                    continue
                n, _, stats, _ = cv2.connectedComponentsWithStats(rle_decode(rle), connectivity=8)
                for x, y, w, h, area in stats[1:]:
                    if area >= self.RECT_MIN_AREA and w <= WIDTH-16:
                        bank[c].append((i, c, int(x), int(y), int(w), int(h)))
        counts = np.array([len(bank[c]) for c in range(4)], float)
        weights = np.where(counts > 0, counts**policy.get('rect_paste_class_power', 0.5), 0)
        self._rect_bank = (bank, weights/weights.sum() if weights.sum() else weights, clean)
        return self._rect_bank

    def _rect_patch(self, index):
        """Cut one donor rectangle: component bbox + measured margins. Returns patch, labels (4,h,w), alpha."""
        policy = self.cfg.augmentation
        bank, probs, _ = self._rect_donors()
        if not probs.sum():
            return None
        c = int(np.random.choice(4, p=probs))
        d, c, x, y, w, h = bank[c][np.random.randint(len(bank[c]))]
        if d == index:
            return None
        margin = [0 if np.random.random() < .5 else np.random.randint(1, 9) for _ in range(4)]
        x0, y0 = max(0, x-margin[0]), max(0, y-margin[1])
        x1, y1 = min(WIDTH, x+w+margin[2]), min(HEIGHT, y+h+margin[3])
        full = self.raw_image(d)
        donor = full[y0:y1, x0:x1]
        if (donor <= 12).mean() > .05:    # never carry black off-strip margin
            return None
        full_labels = np.stack([rle_decode(v) for v in self.records[d]['rles']])
        labels = full_labels[:, y0:y1, x0:x1].astype(np.float32)
        alpha = np.ones(donor.shape, np.float32)
        if np.random.random() < policy.get('rect_paste_halo', 0.7):
            # footprint = labels + a 3-7 px feathered halo, cut hard by the rectangle
            outside = cv2.distanceTransform((labels.max(0) == 0).astype(np.uint8), cv2.DIST_L2, 5)
            radius, feather = np.random.uniform(2, 6), np.random.uniform(2, 5)
            alpha = np.clip((radius+feather-outside)/feather, 0, 1).astype(np.float32)
        patch = donor.astype(np.float32)
        # donor's local background level: unlabelled steel in an 8-px ring around the rectangle
        ring = np.zeros((HEIGHT, WIDTH), bool)
        ring[max(0, y0-8):y1+8, max(0, x0-8):x1+8] = True
        ring[y0:y1, x0:x1] = False
        ring &= (full_labels.max(0) == 0) & (full > 12)
        inside = (labels.max(0) == 0) & (alpha > 0)
        reference = float(full[ring].mean()) if ring.sum() >= 20 else float(patch[inside].mean()) if inside.sum() >= 20 else float(patch.mean())
        gain = float(np.exp(np.random.normal(0, self.RECT_LOG_GAIN_SD)))
        # brightness is re-anchored to the target background at paste time (see rect_paste)
        patch = gain*(patch-reference)
        if np.random.random() < .5:
            patch, labels, alpha = patch[:, ::-1], labels[:, :, ::-1], alpha[:, ::-1]
        if np.random.random() < .5:
            patch, labels, alpha = patch[::-1], labels[:, ::-1], alpha[::-1]
        return patch, labels, alpha, d

    def rect_paste(self, image, mask, index=-1):
        """Paste 1..rect_paste_max donor rectangles with hard borders onto steel, away from existing defects.
        Inside each footprint the target labels become the donor's labels (all classes; zeros = background)."""
        policy = self.cfg.augmentation
        image, mask = image.copy(), mask.copy()
        busy = cv2.dilate((mask.max(0) > 0.25).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        donors = []
        for _ in range(np.random.randint(1, int(policy.get('rect_paste_max', 2))+1)):
            for _ in range(6):
                cut = self._rect_patch(index)
                if cut is not None:
                    break
            else:
                continue
            patch, labels, alpha, d = cut
            h, w = patch.shape
            for _ in range(20):
                ty, tx = np.random.randint(0, HEIGHT-h+1), np.random.randint(0, WIDTH-w+1)
                region = image[ty:ty+h, tx:tx+w]
                if (region > 12).mean() > .98 and not busy[ty:ty+h, tx:tx+w].any():
                    break
            else:
                continue
            level = float(region.mean())+float(np.clip(np.random.normal(0, self.RECT_OFFSET_SD), -40, 40))
            pasted = np.clip(patch+level, 0, 255)
            image[ty:ty+h, tx:tx+w] = np.rint(alpha*pasted+(1-alpha)*region).astype(np.uint8)
            take = alpha >= .5
            mask[:, ty:ty+h, tx:tx+w][:, take] = labels[:, take]
            busy[max(0, ty-4):ty+h+4, max(0, tx-4):tx+w+4] = True
            donors.append(d)
        self.last_rect_donors = donors
        return image, mask

    def __getitem__(self, index):
        pseudo = index >= len(self.records)
        image = self.raw_image(index)
        luminance = float(image.mean())
        if pseudo:
            image_id = self.pseudo.image_ids[index-len(self.records)]
            mask = self.pseudo.mask(index-len(self.records))
        else:
            r = self.records[index]; image_id = r['image_id']
            mask = np.zeros((4, HEIGHT, WIDTH), np.float32) if self.test else np.stack([rle_decode(v) for v in r['rles']]).astype(np.float32)
        if self.training:
            if not pseudo and np.random.random() < self.cfg.augmentation.get('copy_paste', 0):
                image, mask = self.copy_paste(image, mask)
            rect = self.cfg.augmentation.get('rect_paste', 0)
            rect_pseudo = self.cfg.augmentation.get('rect_paste_on_pseudo', 0)
            if pseudo and rect_pseudo > 0:
                if np.random.random() < rect_pseudo:
                    # Cross-Domain Test-BG RectPaste: paste real fold-train GT defects onto real test steel!
                    image, mask = self.rect_paste(image, mask, index=-1)
            elif (not pseudo) and rect > 0 and np.random.random() < rect:   # no RNG draw when off: existing configs unchanged
                clean = self._rect_donors()[2]
                # Never overwrite rare real defect_a or defect_b strips when swapping clean_bg
                has_rare = bool(mask[0].any() or mask[1].any()) if self.cfg.augmentation.get('rect_paste_protect_rare', False) else False
                if clean and (not has_rare) and np.random.random() < self.cfg.augmentation.get('rect_paste_clean_bg', 0):
                    # test-like composite: paste onto a clean "other"-source strip of this split instead
                    image, mask = self.raw_image(int(np.random.choice(clean))), np.zeros((4, HEIGHT, WIDTH), np.float32)
                image, mask = self.rect_paste(image, mask, index)
            x, mask = augment_image(image, mask, self.cfg)
        else:
            x = normalize_image(image, self.cfg)[None]
        item = dict(image=torch.from_numpy(np.ascontiguousarray(x)), mask=torch.from_numpy(mask.copy()), image_id=image_id, luminance=luminance)
        if self.pseudo is not None:
            item['sample_weight'] = torch.tensor(self.cfg.pseudo_weight if pseudo else 1.0, dtype=torch.float32)
            item['pseudo'] = torch.tensor(pseudo)
        return item
