"""
Leakage audit of the original image-level split of the Blood Cells Cancer [ALL] dataset.

For every image of the original test set (322 images), the script asks whether the training
set (the other 2,920 images) holds an image that shares

  * the sample identifier (two rules, reported side by side),
  * the MD5 hash (exact duplicate), or
  * a 16x16 perceptual hash within a Hamming distance of 6 (near-duplicate).

Identifier rules
  narrow: the identifier is read only from file names that carry a crop index,
          e.g. "Sap_013 (7).jpg" -> "Sap_013"; "Snap_002.jpg" has no identifier.
  wide:   the rule of prepare_dataset.py (base_id): the crop index and the copy suffix
          are stripped, so "Snap_002.jpg", "Snap_002 (2).jpg" and "Snap_002 - Copy.jpg"
          all share the identifier "Snap_002".

Usage:
    python audit_leakage.py --raw_dir ".../archive/Original" --test_dir ".../test" --out audit.json
The raw folder ("Blood cell Cancer [ALL]") holds Benign, [Malignant] early Pre-B, [Malignant] Pre-B, [Malignant] Pro-B; the test folder holds the original test images in
Benign, [Malignant] early Pre-B, [Malignant] Pre-B and [Malignant] Pro-B.
"""

import argparse
import hashlib
import json
import os
import re
from collections import defaultdict

import imagehash
from PIL import Image

CLASS_MAP = {
    "Benign": "Benign",
    "Early": "[Malignant] early Pre-B",
    "Pre": "[Malignant] Pre-B",
    "Pro": "[Malignant] Pro-B",
}
IMG_EXT = (".jpg", ".jpeg", ".png")


def strip_copy(name):
    prev = None
    while prev != name:
        prev = name
        name = re.sub(r"\s-\s*copy(\s\(\d+\))?$", "", name, flags=re.IGNORECASE)
    return name


def id_wide(fname):
    """Rule of prepare_dataset.base_id: strip ' (N)' and ' - Copy' suffixes."""
    name = os.path.splitext(fname)[0]
    prev = None
    while prev != name:
        prev = name
        name = re.sub(r"\s\(\d+\)$", "", name)
        name = re.sub(r"\s-\s*copy(\s\(\d+\))?$", "", name, flags=re.IGNORECASE)
    return name


def id_narrow(fname):
    """Identifier only if the file name carries a crop index; otherwise None."""
    name = strip_copy(os.path.splitext(fname)[0])
    m = re.match(r"^(.*?)\s\(\d+\)$", name)
    return m.group(1) if m else None


def md5_of(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--test_dir", required=True)
    ap.add_argument("--out", default="audit.json")
    ap.add_argument("--phash_size", type=int, default=16)
    ap.add_argument("--phash_threshold", type=int, default=6)
    args = ap.parse_args()

    rows = []  # (class, fname, path, is_test)
    for raw_cls, cls in CLASS_MAP.items():
        if not os.path.isdir(os.path.join(args.raw_dir, raw_cls)):
            raw_cls = cls  # raw folder named like the test folder
        test_names = set(os.listdir(os.path.join(args.test_dir, cls)))
        for f in sorted(os.listdir(os.path.join(args.raw_dir, raw_cls))):
            if f.lower().endswith(IMG_EXT):
                rows.append((cls, f, os.path.join(args.raw_dir, raw_cls, f), f in test_names))

    stats = {}
    for cls in CLASS_MAP.values():
        tr = [r for r in rows if r[0] == cls and not r[3]]
        te = [r for r in rows if r[0] == cls and r[3]]
        tr_md5 = {md5_of(r[2]) for r in tr}
        tr_ph = [imagehash.phash(Image.open(r[2]).convert("RGB"), hash_size=args.phash_size) for r in tr]
        tr_wide = {id_wide(r[1]) for r in tr}
        tr_narrow = {id_narrow(r[1]) for r in tr} - {None}

        c = defaultdict(int)
        c["test"] = len(te)
        c["train"] = len(tr)
        for r in te:
            f_md5 = md5_of(r[2]) in tr_md5
            ph = imagehash.phash(Image.open(r[2]).convert("RGB"), hash_size=args.phash_size)
            f_ph = any(ph - t <= args.phash_threshold for t in tr_ph)
            n = id_narrow(r[1])
            f_nar = n is not None and n in tr_narrow
            f_wid = id_wide(r[1]) in tr_wide
            c["md5"] += f_md5
            c["phash"] += f_ph
            c["id_narrow"] += f_nar
            c["id_wide"] += f_wid
            c["any_narrow"] += (f_md5 or f_ph or f_nar)
            c["any_wide"] += (f_md5 or f_ph or f_wid)
        stats[cls] = dict(c)

    tot = defaultdict(int)
    for s in stats.values():
        for k, v in s.items():
            tot[k] += v
    stats["Total"] = dict(tot)
    with open(args.out, "w") as fh:
        json.dump(stats, fh, indent=2)
    for k, v in stats.items():
        print(k, v)


if __name__ == "__main__":
    main()
