import numpy as np

def rle_decode(rle, shape=(128, 800), clamp=True):
    """1-based Fortran RLE. Clamp upper run end only for known training quirk."""
    flat = np.zeros(int(np.prod(shape)), dtype=np.uint8)
    if rle is None or str(rle).strip().lower() in ('', 'nan', 'none'):
        return flat.reshape(shape, order='F')
    tokens = str(rle).split()
    if len(tokens) % 2:
        raise ValueError('RLE needs start/length pairs')
    pairs = np.array([int(t) for t in tokens], dtype=np.int64).reshape(-1, 2)
    starts, lengths = pairs[:, 0]-1, pairs[:, 1]
    ends = starts + lengths
    if np.any(starts < 0) or np.any(starts >= flat.size) or np.any(lengths <= 0):
        raise ValueError('invalid RLE start/length')
    if np.any(starts[1:] < ends[:-1]):
        raise ValueError('unsorted or overlapping RLE')
    if not clamp and np.any(ends > flat.size):
        raise ValueError('RLE exceeds canvas')
    for start, end in zip(starts, np.minimum(ends, flat.size)):
        flat[start:end] = 1
    return flat.reshape(shape, order='F')

def rle_encode(mask):
    if mask.ndim != 2 or not np.isin(mask, [0, 1]).all():
        raise ValueError('RLE expects a binary 2D mask')
    pixels = np.asarray(mask, dtype=np.uint8).ravel(order='F')
    transitions = np.flatnonzero(np.diff(np.concatenate(([0], pixels, [0]))))+1
    transitions[1::2] -= transitions[::2]
    return ' '.join(map(str, transitions))
