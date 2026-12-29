"""Cell mask of a 224 x 224 smear image, without expert annotation.

Leukocyte nuclei take up the azure-eosin complex and are purple to pink, so (R + B) / 2 - G is high inside them (about 60-100 grey levels) and near zero
in red cells, plasma and glass, whatever the tint of the smear. The nucleus is this excess-magenta image above its Otsu threshold (kept between 25 and 55).
Objects below 40 pixels and the red scale-bar text are removed, holes are filled, and the nucleus is dilated by 4 pixels (about 18 pixels of the 1024 x 768 original) to take in the
thin cytoplasm of a blast. Everything else (red cells, plasma, glass, platelets, scale bar) is background.
"""
import cv2, numpy as np

DILATE, LO, HI, MIN_AREA = 4, 25, 55, 40


def nucleus(x):
    x = x.astype(np.float32); e = cv2.GaussianBlur((x[..., 0] + x[..., 2]) / 2 - x[..., 1], (3, 3), 0); e8 = np.clip(e, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(e8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU); m = (e8 > np.clip(t, LO, HI)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    text = (st[:, cv2.CC_STAT_LEFT] >= 157) & (st[:, cv2.CC_STAT_TOP] >= 201) & (st[:, cv2.CC_STAT_HEIGHT] <= 12)              # red scale-bar text in the corner
    keep = np.isin(lab, [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= MIN_AREA and not text[k]]).astype(np.uint8)
    f = np.zeros((226, 226), np.uint8); f[1:-1, 1:-1] = keep; cv2.floodFill(f, None, (0, 0), 2)        # background reached from the border
    return (f[1:-1, 1:-1] != 2).astype(np.uint8)


def cell_mask(x, dilate=DILATE):
    """uint8 mask (1 = cell) of an RGB uint8 image"""
    return cv2.dilate(nucleus(x), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1)))
