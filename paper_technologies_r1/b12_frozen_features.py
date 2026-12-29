"""B12. Frozen ImageNet features of the eight architectures for the split-rule experiment (b11 --deep).

The networks are NOT fine-tuned here: the public weights (the tags of the lock files) give one feature vector per training image, with the input normalisation of each set of weights.
The same features then serve every split rule, so a difference between rules can only come from the split. The 325 test images are not read.

Usage: python b12_frozen_features.py --x224 x224.npy --index image_index.csv --groups groups_train.json --out <dir> --models <m> ...
"""
import argparse, json, os, time
import numpy as np, pandas as pd, timm, torch

ap = argparse.ArgumentParser()
for x in ('x224', 'index', 'groups', 'out'): ap.add_argument('--' + x, required=True)
ap.add_argument('--models', nargs='+', required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(2)
keys = json.load(open(a.groups))['keys']; pos = {f: i for i, f in enumerate(pd.read_csv(a.index).file)}; X = np.load(a.x224, mmap_mode='r'); ix = [pos[k] for k in keys]
for m in a.models:
    dev = 'cpu' if m.startswith('efficientvit') or not torch.backends.mps.is_available() else 'mps'       # torch 2.4 has no autocast on mps, which timm's EfficientViT calls
    t0 = time.time(); net = timm.create_model(m, pretrained=True).eval().to(dev); c = net.pretrained_cfg; mean, std = (torch.tensor(c[k]).view(1, 3, 1, 1).to(dev) for k in ('mean', 'std')); out = []
    with torch.no_grad():
        for i in range(0, len(ix), 32):
            x = torch.from_numpy(np.stack([X[j] for j in ix[i:i + 32]])).permute(0, 3, 1, 2).float().div(255).to(dev); out.append(net.forward_head(net.forward_features((x - mean) / std), pre_logits=True).float().cpu().numpy())
    F = np.concatenate(out); assert F.shape[0] == len(keys) and np.isfinite(F).all(); np.save(f'{a.out}/{m}.npy', F); print(m, c['tag'], F.shape, dev, f'{time.time() - t0:.0f}s', flush=True); del net
