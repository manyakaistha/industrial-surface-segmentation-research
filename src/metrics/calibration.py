"""Reliability beta-suppression, Platt/power calibration, expected-Dice top-k, and hole filling."""

import cv2
import numpy as np
from src.metrics.segmentation import postprocess

ED_MIN = (0.45, 0.48, 0.50, 0.0)
RU_MIN = (220, 999999, 160, 999999)

CFG_PLATT_FILL = {
    "a": dict(beta=0.60, mode="power", param=[0.92], extra="none"),
    "b": dict(beta=0.75, mode="power", param=[0.88], extra="none"),
    "c": dict(beta=0.30, mode="platt", param=[0.75, -0.60], extra="fill"),
    "d": dict(beta=0.45, mode="platt", param=[0.55, -0.85], extra="fill"),
}


def topk(p, scale=1.0):
    """Expected-Dice top-k threshold on flat probabilities p. Returns (ED*, threshold)."""
    pp = np.minimum(1.0, p / scale)
    total = pp.sum()
    cand = pp[pp > 1e-3]
    if cand.size == 0:
        cand = np.array([pp.max()])
    s = -np.sort(-cand)
    cs = np.cumsum(s)
    k = np.arange(1, len(s) + 1)
    ed = 2 * cs / (k + total)
    kb = int(np.argmax(ed))
    return float(ed[kb]), float(s[kb]) * scale


def fill_holes(mask_bool):
    """Fill 4-connected interior background holes inside a binary 2D mask."""
    m = mask_bool.astype(np.uint8)
    pad = np.pad(1 - m, 1, constant_values=1)
    _, lbl = cv2.connectedComponents(pad, connectivity=4)
    ext = lbl[0, 0]
    holes = (lbl[1:-1, 1:-1] != ext) & (~mask_bool)
    return mask_bool | holes


def dust_prune(mask_bool, frac=0.05):
    """Remove connected components smaller than frac * largest component area."""
    mc = mask_bool.copy()
    ncc, lbl = cv2.connectedComponents(mc.astype(np.uint8))
    if ncc > 2:
        areas = np.bincount(lbl.ravel())[1:]
        max_a = int(areas.max())
        for cid, a_val in enumerate(areas, 1):
            if a_val < frac * max_a:
                mc[lbl == cid] = False
    return mc


def _calibrate_channel(p_c, other_p, c_cfg):
    beta = c_cfg["beta"]
    mode = c_cfg["mode"]
    param = c_cfg["param"]
    qc = np.clip(p_c / (1.0 - beta * np.clip(other_p, 0.0, 0.99)), 0.0, 1.0)
    if mode == "power":
        g = param[0]
        return qc if g == 1.0 else (qc**g)
    if mode == "platt":
        a, b = param
        qg = np.zeros_like(qc)
        nz = qc > 1e-4
        if nz.any():
            z = np.clip(qc[nz], 1e-4, 1.0 - 1e-4)
            z = np.log(z / (1.0 - z))
            qg[nz] = 1.0 / (1.0 + np.exp(-(a * z + b)))
        return qg
    raise ValueError(f"Unknown calibration mode: {mode}")


def _presence_on(raw_c, p_c, fg, c, ed_min, ru_min):
    ed, _ = topk(p_c.ravel())
    on = bool(raw_c.any() and ed >= ed_min[c])
    if not on and ru_min[c] < 999999:
        ru = (fg & (p_c >= 0.20)).astype(np.uint8)
        if ru.sum() >= ru_min[c]:
            ncc, lbl = cv2.connectedComponents(ru)
            if ncc > 1 and int(np.bincount(lbl.ravel())[1:].max()) >= ru_min[c]:
                on = True
    return on


def decode_platt_candidate(
    p_pres, p_mask, cfg=CFG_PLATT_FILL, ed_min=ED_MIN, ru_min=RU_MIN
):
    """Per-class reliability + Platt/power + expected-Dice top-k decoding.

    Classes are decoded independently after cross-class beta-suppression, so
    output masks may overlap across channels (do not enforce disjointness).
    """
    raw = postprocess(p_pres, [0.2, 0.2, 0.35, 0.35], [50, 100, 100, 200], "softmax")
    fg = p_pres.sum(0) >= 0.55
    mask = np.zeros_like(raw)
    psum_mask = p_mask.sum(0)
    for c, cname in enumerate("abcd"):
        if not _presence_on(raw[c], p_pres[c], fg, c, ed_min, ru_min):
            continue
        c_cfg = cfg[cname]
        extra = c_cfg.get("extra", "none")
        qg = _calibrate_channel(p_mask[c], psum_mask - p_mask[c], c_cfg)
        mc = qg >= topk(qg.ravel())[1]
        if c == 2 and extra == "none":
            mc = dust_prune(mc, 0.05)
        if "fill" in extra:
            mc = fill_holes(mc)
        if "dust" in extra:
            mc = dust_prune(mc, 0.05)
        mask[c] = mc
    return mask


def calibrate_teacher_strip(p_dep, cfg=CFG_PLATT_FILL, ed_min=ED_MIN, ru_min=RU_MIN):
    """Calibrate teacher probabilities (4, H, W) into quantized uint8 simplex targets."""
    raw = postprocess(p_dep, [0.2, 0.2, 0.35, 0.35], [50, 100, 100, 200], "softmax")
    psum = p_dep.sum(0)
    fg = psum >= 0.55
    present = np.zeros(4, dtype=bool)
    q_out = np.zeros_like(p_dep, dtype=np.float32)

    for c, cname in enumerate("abcd"):
        on = _presence_on(raw[c], p_dep[c], fg, c, ed_min, ru_min)
        present[c] = on
        if on:
            c_cfg = cfg[cname]
            extra = c_cfg.get("extra", "none")
            qg = _calibrate_channel(p_dep[c], psum - p_dep[c], c_cfg)
            if "fill" in extra:
                thr = topk(qg.ravel())[1]
                mc = qg >= thr
                holes = fill_holes(mc) & (~mc)
                if holes.any():
                    qg = qg.copy()
                    qg[holes] = np.maximum(qg[holes], 0.85)
            q_out[c] = qg
        else:
            q_out[c] = np.minimum(0.35 * p_dep[c], 0.20)

    q_sum = q_out.sum(0, keepdims=True)
    over = q_sum > 1.0
    if over.any():
        q_out = np.where(over, q_out / np.maximum(q_sum, 1e-6), q_out)

    u8 = np.rint(q_out * 255.0).clip(0, 255).astype(np.uint16)
    u8[u8 <= 1] = 0
    s = u8.sum(0)
    if (s > 255).any():
        mask_ov = s > 255
        scale = 255.0 / s[mask_ov].astype(np.float32)
        for c in range(4):
            u8[c][mask_ov] = np.floor(u8[c][mask_ov].astype(np.float32) * scale).astype(
                np.uint16
            )
    return u8.astype(np.uint8), present
