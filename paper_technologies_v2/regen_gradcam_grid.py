"""Redraw the Grad-CAM grids (Figures 15 and 16) with the full class name in every title.
Same layout as cam_grid() of train_locked.py; the maps, labels and probabilities are the deposited ones.
Usage: python regen_gradcam_grid.py --run <runs/model/seed42> --raw "<Blood cell Cancer [ALL]>" --name EfficientViT-B0 --out fig.png
"""
import argparse, numpy as np, pandas as pd
from PIL import Image
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
CLASSES = ['Benign', '[Malignant] Pre-B', '[Malignant] Pro-B', '[Malignant] early Pre-B']
ap = argparse.ArgumentParser(); ap.add_argument('--run'); ap.add_argument('--raw'); ap.add_argument('--name'); ap.add_argument('--out')
a = ap.parse_args()
z = np.load(f'{a.run}/gradcam_test.npz'); cams = z['cams'].astype(np.float32); y = z['y']
d = pd.read_csv(f'{a.run}/test_predictions.csv'); probs = np.load(f'{a.run}/test_probs.npy')
pred = probs.argmax(1); conf = probs.max(1)
def load(f):  # resize only, values in [0,1]
    return np.asarray(Image.open(f'{a.raw}/{f}').convert('RGB').resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255
fig, ax = plt.subplots(4, 4, figsize=(11, 11))
for r in range(4):
    idx = np.where(y == r)[0]
    ok = [i for i in idx[np.argsort(-conf[idx])] if pred[i] == r][:2]
    pick = (ok + [i for i in idx if pred[i] != r])[:2]
    for k, i in enumerate(pick):
        img = load(d.file[i]); heat = plt.cm.jet(cams[i])[..., :3]
        ax[r, 2 * k].imshow(np.clip(img, 0, 1)); ax[r, 2 * k + 1].imshow(np.clip(0.6 * img + 0.4 * heat, 0, 1))
        ax[r, 2 * k].set_title(CLASSES[r], fontsize=8); ax[r, 2 * k + 1].set_title(f'pred {CLASSES[pred[i]]} {conf[i]:.2f}', fontsize=8)
    for q in ax[r]: q.axis('off')
fig.suptitle(f'Grad-CAM, {a.name} (locked, seed 42): original | overlay', fontsize=11)
fig.tight_layout(); fig.savefig(a.out, dpi=130)
