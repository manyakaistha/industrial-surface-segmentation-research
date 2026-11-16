import cv2
import numpy as np
from src.config import HEIGHT, WIDTH

def normalize_image(image, cfg):
    """Shared train/val/infer preprocessing, no spatial resizing."""
    if image.shape != (HEIGHT, WIDTH):
        raise ValueError(f'expected {(HEIGHT, WIDTH)}, got {image.shape}')
    if cfg.clahe:
        image = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(image)
    x = image.astype(np.float32)
    if getattr(cfg, 'norm_steel_only', False):
        # Statistics over steel only: black off-strip margins (>12 grey) no longer shift mean/std of the steel region.
        steel = image > 12
        if steel.mean() > .05:
            s = x[steel]
            return (x-s.mean())/max(float(s.std()), cfg.std_floor)
    return (x-x.mean())/max(float(x.std()), cfg.std_floor)

def augment_image(image, mask, cfg):
    policy = cfg.augmentation
    if np.random.random() < policy.get('hflip', 0):
        image, mask = image[:, ::-1], mask[:, :, ::-1]
    if np.random.random() < policy.get('vflip', 0):
        image, mask = image[::-1], mask[:, ::-1, :]
    image, mask = shift_texture(image, mask, policy)
    if policy.get('spectral_bands', 0) > 0 and np.random.random() < policy['spectral_bands']:
        image = perturb_spectral_bands(image)
    if np.random.random() < policy.get('gamma', 0):
        image = ((image.astype(np.float32)/255)**np.random.uniform(0.85, 1.15)*255).astype(np.uint8)
    x = normalize_image(image, cfg)
    if np.random.random() < policy.get('contrast', 0):
        x = x*np.random.uniform(0.9, 1.1)
    if np.random.random() < policy.get('noise', 0):
        x = x+np.random.normal(0, 0.03, x.shape).astype(np.float32)
    x, mask = crop_training_strip(x[None], mask, cfg)
    return np.ascontiguousarray(x, dtype=np.float32), np.ascontiguousarray(mask, dtype=np.float32)


def shift_texture(image, mask, policy):
    """Push train strips toward test texture: test has ~1.3x higher spectral centroid.

    Zoom is isotropic, so the 800x128 aspect ratio is preserved. See references/shift_audit.md.
    """
    if np.random.random() < policy.get('zoom', 0):
        image, mask = zoom_strip(image, mask, np.random.uniform(0.7, 1.1))
    if np.random.random() < policy.get('sharpen', 0):
        x = image.astype(np.float32)
        soft = cv2.GaussianBlur(x, (0, 0), np.random.uniform(0.6, 1.5))
        image = np.clip(x+np.random.uniform(0.3, 1.5)*(x-soft), 0, 255).astype(np.uint8)
    if np.random.random() < policy.get('grain', 0):
        x = image.astype(np.float32)+np.random.normal(0, np.random.uniform(2, 10), image.shape)
        image = np.clip(x, 0, 255).astype(np.uint8)
    return image, mask


def perturb_spectral_bands(image, strength=0.15):
    """Bounded phase-preserving radial/directional FFT gains, training only.

    No donor images or test data. Reflect padding reduces periodic edge artifacts;
    DC is preserved. Phase preservation alone is not proof of label preservation.
    """
    if strength == 0:
        return image.copy()
    if not 0 <= strength <= .25:
        raise ValueError('spectral strength must be in [0, .25]')
    h, w = image.shape
    padded = np.pad(image.astype(np.float32), ((16, 16), (32, 32)), mode='reflect')
    fy = np.fft.fftfreq(padded.shape[0])[:, None]
    fx = np.fft.rfftfreq(padded.shape[1])[None, :]
    radius = np.sqrt(fy**2 + fx**2)
    # Smooth envelopes avoid hard frequency cutoffs and associated ringing.
    mid = np.exp(-((radius-.16)/.10)**2)
    high = 1-np.exp(-(radius/.28)**4)
    direction = (fx**2-fy**2)/(fx**2+fy**2+1e-8)
    g = np.random.uniform(-strength, strength, 3)
    gain = np.clip(1+g[0]*mid+g[1]*high+g[2]*high*direction, 1-strength, 1+strength)
    gain[0, 0] = 1
    out = np.fft.irfft2(np.fft.rfft2(padded)*gain, s=padded.shape)
    return np.rint(np.clip(out[16:16+h, 32:32+w], 0, 255)).astype(np.uint8)


def zoom_strip(image, mask, scale):
    """Isotropic rescale back onto the native canvas: reflect-pad when small, crop when large."""
    height, width = max(1, round(HEIGHT*scale)), max(1, round(WIDTH*scale))
    small = cv2.resize(np.ascontiguousarray(image), (width, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    labels = cv2.resize(np.ascontiguousarray(mask.transpose(1, 2, 0)), (width, height), interpolation=cv2.INTER_NEAREST)
    if scale < 1:
        top, left = np.random.randint(0, HEIGHT-height+1), np.random.randint(0, WIDTH-width+1)
        border = (top, HEIGHT-height-top, left, WIDTH-width-left, cv2.BORDER_REFLECT_101)
        return cv2.copyMakeBorder(small, *border), cv2.copyMakeBorder(labels, *border).transpose(2, 0, 1)
    top, left = np.random.randint(0, height-HEIGHT+1), np.random.randint(0, width-WIDTH+1)
    return small[top:top+HEIGHT, left:left+WIDTH], labels[top:top+HEIGHT, left:left+WIDTH].transpose(2, 0, 1)


def crop_training_strip(image, mask, cfg):
    """Aligned native-scale crop after full-strip normalization; never resize masks.

    Pick a present class uniformly, then a foreground column, rather than letting
    large c/d regions dominate the crop center. Random/clean crops remain possible.
    Only called by training augmentation; validation/inference retain full strips.
    """
    width = cfg.training_crop_width
    if width == image.shape[-1]:
        return image, mask
    start = np.random.randint(0, image.shape[-1]-width+1)
    present = np.flatnonzero((mask > 0).any(axis=(1, 2)))   # > 0: pseudo IGNORE (-1) is not a class
    if cfg.specialist_class >= 0:
        present = present[present == cfg.specialist_class]
    if len(present) and np.random.random() < cfg.positive_crop_probability:
        cls = np.random.choice(present)
        columns = np.flatnonzero((mask[cls] > 0).any(axis=0))
        column = int(np.random.choice(columns))
        start = np.random.randint(max(0, column-width+1), min(column, image.shape[-1]-width)+1)
    return image[..., start:start+width], mask[..., start:start+width]
