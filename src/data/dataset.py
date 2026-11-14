import csv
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

class SurfaceDataset(torch.utils.data.Dataset):
    def __init__(self, records, cfg, training=False, test=False):
        self.records, self.cfg, self.training, self.test = records, cfg, training, test
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.records)

    def raw_image(self, index):
        image_id = self.records[index]['image_id']
        if image_id in self.cache:
            self.cache.move_to_end(image_id)
            return self.cache[image_id].copy()
        path = Path(self.cfg.data_root)/('test' if self.test else 'train')/(image_id+'.jpg')
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (HEIGHT, WIDTH):
            raise ValueError(f'unreadable or wrong shape: {path}')
        if self.cfg.cache_images:
            self.cache[image_id] = image.copy()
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

    def __getitem__(self, index):
        r = self.records[index]
        image = self.raw_image(index)
        luminance = float(image.mean())
        mask = np.zeros((4, HEIGHT, WIDTH), np.float32) if self.test else np.stack([rle_decode(v) for v in r['rles']]).astype(np.float32)
        if self.training:
            if np.random.random() < self.cfg.augmentation.get('copy_paste', 0):
                image, mask = self.copy_paste(image, mask)
            x, mask = augment_image(image, mask, self.cfg)
        else:
            x = normalize_image(image, self.cfg)[None]
        return dict(image=torch.from_numpy(np.ascontiguousarray(x)), mask=torch.from_numpy(mask.copy()), image_id=r['image_id'], luminance=luminance)
