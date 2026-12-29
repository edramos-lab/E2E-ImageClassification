"""Shared training, scoring, splitting and resume code of the revision experiments E1-E4 (PROTOCOL.md).

Training is that of train_locked_v3.py: same augmentation, Adam, cross-entropy, ReduceLROnPlateau(0.5, 3), no early stopping, epoch picked by
(val_acc, -val_loss) on a resize-only validation slice. Mixed precision only on CUDA. The images are the files of groups_train.json["keys"],
in that order, from the image folder or, on a machine without the raw files, from the 224 px cache (--cache x224.npy --index image_index.csv).
The E4 views "plain", "nobar" and "cells" are made from the 224 px image of the evaluation resize (torchvision Resize((224, 224)) of the PIL
image), for training and scoring alike, once for all images (build_view). The full view keeps the path of train.py.
"""
import argparse, contextlib, copy, csv, fcntl, gc, hashlib, inspect, io, json, os, random, sys, time, types, zlib
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True                          # the helper folders are inputs: leave nothing in them
for _name in ("wandb", "seaborn"):                      # train.py imports them at module level and needs neither here
    sys.modules.setdefault(_name, types.ModuleType(_name))


def _helper_dirs():
    """Folders of train.py, prepare_dataset.py, train_locked_v3.py and cellmask.py: $HELPERS, /w on the workstation, the repository on the Mac."""
    dirs = [d for d in os.environ.get("HELPERS", "").split(os.pathsep) if d] + ["/w", str(HERE.parent / "scripts")]
    if len(HERE.parents) > 2:
        repo = HERE.parents[1]
        dirs += [str(repo / "all-technologies-revision/review_analysis"), str(repo.parent / "locked_retrain_2026-11-30")]
    return [d for d in dirs if os.path.isdir(d)]


sys.path[1:1] = _helper_dirs()

import cv2, numpy as np, torch, torch.nn as nn, torch.optim as optim, timm, sklearn
import albumentations as A
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from sklearn.model_selection import StratifiedGroupKFold
import train as T

MODELS = ["efficientnet_b0", "efficientvit_b0", "xception41", "convnextv2_tiny", "swin_tiny_patch4_window7_224", "inception_v4",
          "nextvit_base", "deit3_base_patch16_224"]
GREY = 235                                              # E4 "cells": the value of every pixel outside the cell mask
DILATE_BG = 10                                          # E4 "nobar": dilation of the cell mask around which the texture is taken
RC = np.zeros((224, 224), bool)                         # E4: the corner of the 224 px image that contains every burned-in scale bar,
RC[191:, 189:] = True                                   # rows 191-223, columns 189-223 (b15_scale_bar_exchange.py)
TRIES = 200                                             # seeded candidates per number of folds in the search for a validation slice


def parser(doc, out="/w/r1_out"):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train_dir", default="/w/split_out/train")
    ap.add_argument("--groups", default="/w/cv_out/groups_train.json")
    ap.add_argument("--cache", help="x224.npy (uint8 N x 224 x 224 x 3), used instead of --train_dir")
    ap.add_argument("--index", help="image_index.csv of the cache; its column `file` is class/filename")
    ap.add_argument("--out", default=out)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--device", choices=["cuda", "mps", "cpu"], default="cuda")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    return ap


def check_out(path):
    p = Path(path).resolve()
    assert not any(x == "cv_out" or x.startswith("runs") for x in p.parts), f"{p}: never write into the existing runs* or cv_out folders"
    return p


def setup(a):
    """Checks common to the training scripts; returns the output folder."""
    assert a.device != "cuda" or torch.cuda.is_available(), "no CUDA device (use --device cpu or mps for a smoke test)"
    assert a.epochs >= 1
    out = check_out(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.device == "mps":                               # torch 2.4 has no autocast on mps and timm's EfficientViT switches it off there (b5)
        real = torch.autocast
        torch.autocast = lambda device_type, *p, **k: contextlib.nullcontext() if device_type == "mps" else real(device_type, *p, **k)
    print(f"torch {torch.__version__} timm {timm.__version__} albumentations {A.__version__} sklearn {sklearn.__version__}", flush=True)
    return out


# ---------------------------------------------------------------- data

class Data:
    """Keys, identity groups and labels of groups_train.json, and where the pixels come from."""

    def __init__(self, a):
        with open(a.groups) as f:
            gj = json.load(f)
        self.keys, self.groups = gj["keys"], np.array(gj["groups"])
        assert len(self.keys) == len(self.groups) == len(set(self.keys))
        self.classes = sorted({k.split("/")[0] for k in self.keys})
        self.y = np.array([self.classes.index(k.split("/")[0]) for k in self.keys])
        self.cache, self._x, self._views = a.cache, None, {}
        self.source, self.views = os.path.abspath(a.cache or a.train_dir), {}    # views: name -> .npy made by build_view
        if a.cache:
            assert a.index, "--cache needs --index"
            with open(a.index, newline="") as f:
                row = {r["file"]: i for i, r in enumerate(csv.DictReader(f))}
            x = np.load(a.cache, mmap_mode="r")
            assert x.dtype == np.uint8 and x.shape == (len(row), 224, 224, 3), "cache and index do not match"
            missing = [k for k in self.keys if k not in row]
            self.rows, self.paths = [row.get(k) for k in self.keys], list(self.keys)
        else:
            self.paths = [os.path.join(a.train_dir, k) for k in self.keys]
            missing = [p for p in self.paths if not os.path.isfile(p)]
        assert not missing, f"{len(missing)} files of groups_train.json are not in the image source, e.g. {missing[:3]}"

    def pixels(self, i):
        if self._x is None:                             # opened in each loader worker, never pickled
            self._x = np.load(self.cache, mmap_mode="r")
        return np.array(self._x[self.rows[i]])

    def __getstate__(self):                             # an open memmap would be pickled into a loader worker as a full copy
        return dict(self.__dict__, _x=None, _views={})

    def image224(self, i):
        """Image i at 224 px as it is scored: the cache row, or the file through the evaluation resize of train.py."""
        if self.cache:
            return self.pixels(i)
        return np.array(transforms.Resize((224, 224))(Image.open(self.paths[i]).convert("RGB")))

    def view_pixels(self, view, i):
        if view not in self._views:
            self._views[view] = np.load(self.views[view], mmap_mode="r")
        return np.array(self._views[view][i])


# copied verbatim from scripts/b5_background_without_outlines.py (importing that script runs it)
def patch(x, m, bad, rng):
    """area m of x replaced by pixels of transformed copies of x that lie outside `bad` (which includes m); edges are smoothed as in fill()"""
    out, todo = x.copy(), m.copy(); T = [lambda v: v[:, ::-1], lambda v: v[::-1], lambda v: v[::-1, ::-1], lambda v: v.swapaxes(0, 1), lambda v: v.swapaxes(0, 1)[:, ::-1]] + [(lambda v, d=tuple(rng.integers(30, 194, 2)): np.roll(v, d, (0, 1))) for _ in range(60)]
    for t in T:
        if not todo.any(): break
        k = todo & ~t(bad); out[k] = t(x)[k]; todo &= ~k
    if todo.any(): b = x[~bad]; out[todo] = b[rng.integers(0, len(b), int(todo.sum()))] if len(b) else 235
    edge = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)).astype(bool); s = cv2.GaussianBlur(out, (5, 5), 0); out[edge] = s[edge]; return out


def apply_view(x, view, key):
    """E4 view of a 224 x 224 uint8 RGB image. "plain" is the image itself. The burned-in scale bar, whose type follows the class, leaves the
    other two: the corner RC that contains it is filled with background texture of the same image in "nobar" and is grey, like everything
    outside the cell mask, in "cells". The texture comes from outside both the cell mask (dilated 10 px) and RC, so it cannot copy a bar.
    `key` (class/filename) seeds the fill, so an image gets the same view whatever the order of the images or the restart."""
    if view in ("full", "plain"):
        return x
    from cellmask import cell_mask
    assert x.shape == (224, 224, 3), x.shape
    if view == "cells":                                 # every pixel outside the cell mask, and all of RC, one grey level
        out = x.copy()
        out[~cell_mask(x).astype(bool) | RC] = GREY
        return out
    if view != "nobar":
        raise ValueError(view)
    bad = cell_mask(x, DILATE_BG).astype(bool) | RC     # no texture is taken from here
    return patch(x, RC, bad, np.random.default_rng([0, zlib.crc32(key.encode())]))


def build_view(data, view, out):
    """Makes the E4 view of every image once: out/view_<view>.npy (uint8 N x 224 x 224 x 3, in the order of the keys), which the loader
    workers read by mmap. view_<view>.json records the SHA-1 of the keys, the view's parameters and code and the image source; the array is
    reused only if all of them match. Returns True if it was built."""
    import cellmask
    path, record = out / f"view_{view}.npy", out / f"view_{view}.json"
    shape = (len(data.keys), 224, 224, 3)
    code = inspect.getsource(cellmask) + inspect.getsource(patch) + inspect.getsource(apply_view)
    meta = json.dumps(dict(view=view, keys_sha1=hashlib.sha1("\n".join(data.keys).encode()).hexdigest(), shape=shape, source=data.source,
                           mask_dilation={"cells": cellmask.DILATE, "nobar": DILATE_BG}.get(view), grey=GREY, rc="rows 191-223, columns 189-223",
                           seed="[0, crc32(key)]",
                           code_sha1=hashlib.sha1(code.encode()).hexdigest()), sort_keys=True)
    built = not (path.exists() and record.exists() and record.read_text() == meta)
    t0 = time.time()
    if built:
        record.unlink(missing_ok=True)                  # first: an old record must never stand next to new pixels
        tmp = out / f"view_{view}.tmp.npy"
        x = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=shape)
        for i, key in enumerate(data.keys):
            x[i] = apply_view(data.image224(i), view, key)
        x.flush()
        del x
        os.replace(tmp, path)
        record.write_text(meta)
    data.views[view] = path
    data._views.pop(view, None)
    print(f"view {view}: {f'built in {time.time() - t0:.0f}s' if built else 'reused'}, {shape[0]} images, {path}", flush=True)
    return built


class Images(T.CustomDataset):
    """The CustomDataset of train.py over exactly the files of `data`. "full" is the manuscript's own path. The E4 views come from the
    array of build_view and are then augmented (training) or turned into a tensor (scoring) like any image."""

    def __init__(self, data, train, view="full"):
        assert view == "full" or view in data.views, f"build_view(data, {view!r}, out) must run first"
        train_tf, eval_tf = T.get_transforms()
        self.transform, self.train, self.view, self.data = train_tf if train else eval_tf, train, view, data
        self.images, self.labels, self.groups = data.paths, data.y.tolist(), data.groups.tolist()

    def __getitem__(self, i):
        if self.view != "full":
            x = self.data.view_pixels(self.view, i)
        elif self.data.cache:
            x = self.data.pixels(i)
        else:
            return super().__getitem__(i)               # the manuscript's own path
        return (self.transform(x) if self.train else transforms.functional.to_tensor(x)), self.labels[i]


# ---------------------------------------------------------------- splits

class _ArraySplit(StratifiedGroupKFold):
    """StratifiedGroupKFold with the choice of a fold for one group written with arrays: the same folds, about ten times faster, which matters
    for the hundreds of candidates behind each validation slice. balanced_split checks the slice it takes against the library itself."""

    def _find_best_fold(self, y_counts_per_fold, y_cnt, group_y_counts):
        k = self.n_splits
        x = (y_counts_per_fold + np.eye(k)[:, :, None] * group_y_counts) / y_cnt       # trial x fold x class
        d = x - x.sum(axis=1, keepdims=True) / k
        score = (np.sqrt((d * d).sum(axis=1) / k).sum(axis=1) / len(y_cnt)).tolist()
        size = y_counts_per_fold.sum(axis=1).tolist()
        best, low, fewest = None, np.inf, np.inf
        for i, value in enumerate(score):
            if value < low or (abs(value - low) <= 1e-8 + 1e-5 * low and size[i] < fewest):
                best, low, fewest = i, value, size[i]
        return best


def balanced_split(groups, labels, seed, n_classes=4):
    """(training positions, slice positions, how): the validation slice, made of whole groups. Candidates are the first fold of
    StratifiedGroupKFold(7 or 5, shuffle, seed + 1000 k), k < TRIES, that holds 10-20% of the images and all classes on both sides. The one
    with the best class balance is taken: the smallest maximum over the classes of |share of the class that falls in the slice - share of all
    images that does|, ties to the first (7 folds before 5, then k). Only labels and groups decide, no accuracy. Where no candidate holds
    10-20%, one of 10-30% is taken by the same rule and `how` says so."""
    n, total = len(labels), np.bincount(labels, minlength=n_classes)
    codes = np.unique(groups, return_inverse=True)[1]
    best = {}                                           # upper size limit -> (imbalance, folds, k, slice)
    for ns in (7, 5):
        for k in range(TRIES):
            try:
                tr, va = next(_ArraySplit(n_splits=ns, shuffle=True, random_state=seed + 1000 * k).split(np.zeros(n), labels, codes))
            except ValueError:                          # fewer groups, or images of each class, than folds
                break
            size = len(va) / n
            if not 0.10 <= size <= 0.30 or len(set(labels[tr])) != n_classes or len(set(labels[va])) != n_classes:
                continue
            off = float(np.abs(np.bincount(labels[va], minlength=n_classes) / total - size).max())
            top = 0.20 if size <= 0.20 else 0.30
            if top not in best or off < best[top][0] - 1e-12:
                best[top] = (off, ns, k, va)
    if not best:
        raise RuntimeError("no valid grouped split (10-30% of the images with all four classes on both sides)")
    _, ns, k, va = best[min(best)]
    tr, same = next(StratifiedGroupKFold(n_splits=ns, shuffle=True, random_state=seed + 1000 * k).split(np.zeros(n), labels, groups))
    assert np.array_equal(va, same), "_ArraySplit differs from the StratifiedGroupKFold of this scikit-learn version"
    assert not set(groups[tr]) & set(groups[va])
    return tr, va, f"{ns}folds/try{k}" + ("" if min(best) == 0.20 else " (10-30%)")


def per_class(y, idx):
    """The number of images of each class among `idx`, as one CSV value in the order of the classes, for example "46 86 68 88"."""
    return " ".join(str(n) for n in np.bincount(y[idx], minlength=4))


def fingerprint(*indices):
    """Short hash of a split, stored with each fit and compared on resume: shuffled scikit-learn splits differ between versions."""
    return hashlib.sha1(b"|".join(np.sort(np.asarray(i, dtype=np.int64)).tobytes() for i in indices)).hexdigest()[:10]


def load_labels(path, keys):
    """A grouping given as {"class/filename": label}: the label of every key, as strings."""
    with open(path) as f:
        label = json.load(f)
    missing = [k for k in keys if k not in label]
    assert not missing, f"{path}: no group for {len(missing)} files, e.g. {missing[:3]}"
    return np.array([str(label[k]) for k in keys])


def load_links(path, keys):
    """The pairs of --links (CSV columns a, b: class/filename of two images that show overlapping fields) as index pairs into `keys`, in both
    directions. A pair with a file outside the data set cannot count."""
    at = {k: i for i, k in enumerate(keys)}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        assert {"a", "b"} <= set(reader.fieldnames or []), f"{path}: the columns a and b are expected"
        rows = list(reader)
    pairs = [(at[r["a"]], at[r["b"]]) for r in rows if r["a"] in at and r["b"] in at]
    assert pairs or not rows, f"{path}: none of its {len(rows)} pairs names two files of --groups (class/filename expected)"
    print(f"links: {len(pairs)} of the {len(rows)} pairs of {path} join two files of the data set", flush=True)
    pairs = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    return np.concatenate([pairs, pairs[:, ::-1]])


def linked(links, a, b):
    """The images of `a` that a link joins to an image of `b`."""
    return np.unique(links[np.isin(links[:, 0], a) & np.isin(links[:, 1], b), 0])


def purge(side, others, links):
    """`side` without the images that a link joins to an image of `others`; unchanged without links."""
    return side if links is None else side[~np.isin(side, linked(links, side, others))]


def groups_sha(groups):
    """SHA-1 of a grouping, written into every result row: the labels in the order of the keys, as a JSON list of strings."""
    return hashlib.sha1(json.dumps([str(g) for g in groups]).encode()).hexdigest()


def check_split(a, b, y, groups=None):
    """Both sides hold all four classes and share no image; with `groups` (grouped arms) they share no group."""
    assert not set(a) & set(b), "an image is on both sides"
    assert groups is None or not set(groups[a]) & set(groups[b]), "a group is on both sides"
    assert len(set(y[a])) == 4 and len(set(y[b])) == 4, "a class is missing on one side"


def val_slice(side, y, groups, seed):
    """(training images, validation slice, how) of the training side `side` (image indices), split on whole `groups` by balanced_split."""
    tr, va, how = balanced_split(groups[side], y[side], seed)
    check_split(side[tr], side[va], y, groups)
    return side[tr], side[va], how


# ---------------------------------------------------------------- training and scoring

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def build_model(name, n_classes, pretrained):
    return timm.create_model(name, pretrained=pretrained, num_classes=n_classes)


def _loader(ds, idx, bs, a, train):
    return DataLoader(Subset(ds, idx), batch_size=bs, shuffle=train, num_workers=a.workers, pin_memory=a.device == "cuda",
                      persistent_workers=train and a.workers > 0)


def train_epoch(model, loader, optimizer, scaler, device):
    model.train()
    crit = nn.CrossEntropyLoss()
    for x, t in loader:
        x, t = x.to(device), t.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast("cuda", enabled=device == "cuda"):
            loss = crit(model(x), t)
        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()


def evaluate(model, loader, device):
    """Mean of the batch losses (as val_epoch of train.py), accuracy, predicted classes and probabilities."""
    model.eval()
    crit, loss, pred, prob, true = nn.CrossEntropyLoss(), 0.0, [], [], []
    with torch.no_grad():
        for x, t in loader:
            out = model(x.to(device))
            loss += crit(out, t.to(device)).item()
            pred += out.argmax(1).tolist(); prob += torch.softmax(out, 1).tolist(); true += t.tolist()
    return loss / len(loader), float(np.mean(np.array(pred) == np.array(true))), pred, prob


def run_fit(data, name, tr, va, lr, bs, seed, a, view="full", score=None, last=False):
    """One fit on the images `tr` with the epoch picked on `va`. The images `score` take no part in training or in that choice; they are
    predicted with the picked epoch (last=True also reports their accuracy after the last epoch)."""
    assert not set(tr) & set(va)
    assert score is None or not set(score) & (set(tr) | set(va)), "a scored image would take part in training or in the epoch choice"
    t0, dev = time.time(), a.device
    seed_all(seed)
    aug, plain = Images(data, True, view), Images(data, False, view)
    tl, vl = _loader(aug, tr, bs, a, True), _loader(plain, va, bs, a, False)
    model = build_model(name, len(data.classes), a.pretrained).to(dev)
    opt = optim.Adam(model.parameters(), lr=lr)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    best, best_loss, best_epoch, state = -1.0, 1e9, 0, None
    for ep in range(1, a.epochs + 1):
        train_epoch(model, tl, opt, scaler, dev)
        loss, acc, _, _ = evaluate(model, vl, dev)
        sched.step(loss)
        if (acc, -loss) > (best, -best_loss):
            best, best_loss, best_epoch = acc, loss, ep
            if score is not None:
                state = copy.deepcopy(model.state_dict())
    r = dict(best_val_acc=best, best_val_loss=best_loss, best_epoch=best_epoch, val_acc_last=acc)
    if score is not None:
        sl = _loader(plain, score, bs, a, False)
        if last:
            r["acc_last"] = evaluate(model, sl, dev)[1]
        model.load_state_dict(state)
        _, r["acc"], r["pred"], r["prob"] = evaluate(model, sl, dev)
    r["seconds"] = round(time.time() - t0, 1)
    del model, opt, sched, scaler, tl, vl, state
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    return r


# ---------------------------------------------------------------- results and resume

def pred_cols(key, data, *extra):
    return [*key, "file", "true", "pred", *(f"p_{c}" for c in data.classes), *extra]


def pred_rows(data, idx, pred, prob, **fit):
    return [dict(fit, file=data.keys[i], true=int(data.y[i]), pred=p, **{f"p_{c}": f"{v:.6f}" for c, v in zip(data.classes, q)})
            for i, p, q in zip(idx, pred, prob)]


def _key(values):
    """Canonical form of the columns that identify a fit, so that 1e-3 and "0.001" are equal."""
    def one(v):
        try:
            return float(v)
        except ValueError:
            return str(v)
    return tuple(one(v) for v in values)


def _text(cols, rows, header):
    buf = io.StringIO()
    w = csv.DictWriter(buf, cols, lineterminator="\n")
    if header:
        w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def _append(path, cols, rows):
    """All rows of one fit in a single write."""
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as f:
        f.write(_text(cols, rows, new)); f.flush(); os.fsync(f.fileno())


def _rewrite(path, cols, rows):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(_text(cols, rows, True))
    os.replace(tmp, path)


def _read(path, cols):
    """(rows, cut): the complete lines of a CSV; cut is True when a kill left an unfinished last line."""
    text = path.read_text() if path.exists() else ""
    whole = text[:text.rfind("\n") + 1]
    reader = csv.DictReader(io.StringIO(whole))
    rows = list(reader)
    assert not whole or reader.fieldnames == cols, f"{path}: unexpected columns"
    return rows, whole != text


class Log:
    """Resume record. `runs` has one row per finished fit, `preds` (optional) its per-image predictions. The predictions are written first and
    the row last: a fit counts only when its row is there, and whatever an interrupted fit left behind is removed at the next start.
    `expect(row)` gives values a finished row must show (grouping, split); a file that shows others is refused, not added to."""

    def __init__(self, a, runs, cols, key, preds=None, pcols=None, expect=None):
        self.runs, self.cols, self.key, self.preds, self.pcols = runs, cols, key, preds, pcols
        rows, cut = _read(runs, cols)
        for r in rows:
            assert _key([r["epochs"], r["pretrained"]]) == _key([a.epochs, int(a.pretrained)]), \
                f"{runs} was written with other --epochs / --no-pretrained settings; use another --out"
            for col, value in (expect(r) if expect else {}).items():
                assert r[col] == value, (f"{runs}: a finished fit has another {col} (another grouping or --groups, or another scikit-learn "
                                         "version): use another --out or arm name")
        if cut:
            _rewrite(runs, cols, rows)
        self.rows = {self._k(r): r for r in rows}
        if preds:
            old, cut = _read(preds, pcols)
            kept = [r for r in old if self._k(r) in self.rows]
            n = Counter(self._k(r) for r in kept)
            assert all(n[k] == int(r["n_score"]) for k, r in self.rows.items()), f"{preds} does not match {runs}"
            if cut or len(kept) != len(old):
                _rewrite(preds, pcols, kept)

    def _k(self, row):
        return _key(row[c] for c in self.key)

    def get(self, **fit):
        return self.rows.get(_key(fit[c] for c in self.key))

    def add(self, row, preds=()):
        assert set(row) == set(self.cols), set(row) ^ set(self.cols)
        if self.preds:
            _append(self.preds, self.pcols, preds)
        _append(self.runs, self.cols, [row])
        self.rows[self._k(row)] = {c: str(v) for c, v in row.items()}

    def amend(self, fit, column, value):
        """Rewrites one column of a finished fit that is computed from files alone, not from the training."""
        row = self.get(**fit)
        if row[column] != str(value):
            row[column] = str(value)
            _rewrite(self.runs, self.cols, list(self.rows.values()))


@contextlib.contextmanager
def locked(path):
    """One writer per set of result files: two would remove each other's unfinished fits."""
    with open(path.with_name(f".{path.name}.lock"), "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(f"another run is writing the {path.name} files in {path.parent}")
        yield
