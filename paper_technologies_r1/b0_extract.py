"""B0. One pass over the 3,242 raw files of 'Blood cell Cancer [ALL]'. Everything the later image analyses need is extracted here:
  image_index.csv   file, class, bytes, width, height, md5, 16x16 perceptual hash (imagehash.phash, as in prepare_dataset.py)
  x224.npy          uint8 (N, 224, 224, 3): the evaluation transform of the paper (torchvision Resize((224, 224)), no normalisation)
  sift.npz          up to 300 SIFT keypoints and descriptors per image at 512 x 384 (used to look for overlapping fields of view)
On macOS, files that were iCloud-only before the pass are returned to that state (--evict).

Usage: python b0_extract.py --raw <Blood cell Cancer [ALL]> --cache <large arrays> --out <csv folder> [--evict]
"""
import argparse, csv, hashlib, io, os, stat, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import cv2, imagehash, numpy as np
from PIL import Image
from torchvision.transforms import Resize

SF_DATALESS = 0x40000000
ap = argparse.ArgumentParser()
for x in ('raw', 'cache', 'out'): ap.add_argument('--' + x, required=True)
ap.add_argument('--evict', action='store_true'); ap.add_argument('--threads', type=int, default=8); ap.add_argument('--limit', type=int)
a = ap.parse_args(); os.makedirs(a.cache, exist_ok=True); os.makedirs(a.out, exist_ok=True); cv2.setNumThreads(1)
files = [f'{c}/{f}' for c in sorted(d for d in os.listdir(a.raw) if os.path.isdir(f'{a.raw}/{d}')) for f in sorted(os.listdir(f'{a.raw}/{c}')) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
if a.limit: files = files[::max(1, len(files) // a.limit)][:a.limit]
N, K = len(files), 300; rs = Resize((224, 224))
X = np.lib.format.open_memmap(f'{a.cache}/x224.npy', mode='w+', dtype=np.uint8, shape=(N, 224, 224, 3))
kp, de, nk = np.zeros((N, K, 4), np.float32), np.zeros((N, K, 128), np.uint8), np.zeros(N, np.int32)


def one(i):
    p = f'{a.raw}/{files[i]}'; cloud = bool(os.stat(p).st_flags & SF_DATALESS) if sys.platform == 'darwin' else False
    b = open(p, 'rb').read(); im = Image.open(io.BytesIO(b)); size = im.size; im = im.convert('RGB')
    X[i] = np.asarray(rs(im)); h = imagehash.phash(im, hash_size=16)
    g = cv2.cvtColor(cv2.resize(np.asarray(im), (512, 384), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    k, d = cv2.SIFT_create(nfeatures=K).detectAndCompute(g, None); m = min(K, len(k))
    if m: kp[i, :m] = [(q.pt[0], q.pt[1], q.size, q.angle) for q in k[:m]]; de[i, :m] = d[:m].astype(np.uint8)
    nk[i] = m
    if a.evict and cloud: subprocess.run(['brctl', 'evict', p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return [files[i], files[i].split('/')[0], len(b), *size, hashlib.md5(b).hexdigest(), str(h)]


t = time.time(); rows = []
with ThreadPoolExecutor(a.threads) as ex:
    for n, r in enumerate(ex.map(one, range(N)), 1):
        rows.append(r)
        if n % 400 == 0: print(n, 'of', N, f'{time.time() - t:.0f}s', flush=True)
X.flush(); np.savez(f'{a.cache}/sift.npz', kp=kp, de=de, nk=nk, files=np.array(files))
with open(f'{a.out}/image_index.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['file', 'class', 'bytes', 'width', 'height', 'md5', 'phash16']); w.writerows(rows)
print(f'{N} files in {time.time() - t:.0f}s; keypoints per image: median {np.median(nk):.0f}, min {nk.min()}')
