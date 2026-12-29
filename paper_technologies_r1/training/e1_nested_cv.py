"""E1. Nested grouped cross-validation: the manuscript's Stage 2 accuracies come from the
folds that also chose the learning rate and batch size, so they do not estimate generalisation.

Outer folds: StratifiedGroupKFold(5), unshuffled. On the identity groups of --groups these are fold assignment 0 of the manuscript
(cv_grouped.py --cv_seed 0, ratio 1.0). --groups-map ({"class/filename": label}) makes the folds on another grouping instead (blocks.json).
Inner loop: StratifiedGroupKFold(3), unshuffled, on the outer-training side only, over 3 learning rates x 2 batch sizes.
Final fit: the selected pair on the outer-training side minus one validation slice of whole groups that picks the epoch; the outer fold is
then scored once. The slice is that of C.balanced_split (seed 42): of the seeded candidates that hold 10-20% of the images, the one with the
best class balance; 10-30% if there is none, and split_try says so. val_per_class: the images of each class in it.
--links (CSV, columns a, b: two images that show overlapping fields) purges every level: the outer-training side loses the images linked to
the outer fold, each inner training side also those linked to its inner validation fold, and the final training images those linked to the
validation slice. n_purged and n_purged_val count them; scored_with_field_link is then 0, which is asserted.
Writes nested_inner.csv, nested_outer.csv and nested_predictions.csv into --out; rerun the same command to resume. Every row carries
groups_sha (SHA-1 of the labels the folds are made on), and a folder with fits of another grouping or split is refused.

    python e1_nested_cv.py --groups-map blocks.json --links field_links.csv --out /out                 (workstation, see run_gpu.sh)
    python e1_nested_cv.py ... --cache x224.npy --index image_index.csv --groups groups_train.json --out DIR --device mps
"""
from collections import Counter, defaultdict

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

import common as C

GRID = [(lr, bs) for lr in (1e-3, 1e-4, 1e-5) for bs in (32, 64)]
SEED = 42
INNER = ["model", "fold", "inner", "lr", "batch", "best_val_acc", "best_val_loss", "best_epoch", "val_acc_last", "n_train", "n_val",
         "n_purged", "split", "groups_sha", "seed", "epochs", "pretrained", "seconds"]
OUTER = ["model", "fold", "lr", "batch", "inner_acc", "acc", "acc_last", "best_epoch", "best_val_acc", "best_val_loss", "val_acc_last",
         "n_train", "n_val", "val_per_class", "n_purged", "n_purged_val", "n_score", "groups_train", "groups_val", "groups_score",
         "scored_with_field_link", "split_try", "split", "groups_sha", "seed", "epochs", "pretrained", "seconds"]


def splits(y, groups, links=None):
    """Every outer fold with its inner folds and its final training / validation split, built and checked before anything is trained. With
    `links`, what is trained on is purged, at every level, of the images linked to what it is judged on. Groups that make a split impossible
    (a class missing on one side, no slice even of 10-30%) stop the run here."""
    plan = []
    try:
        for fold, (side, score) in enumerate(StratifiedGroupKFold(n_splits=5).split(np.zeros(len(y)), y, groups), 1):
            kept = C.purge(side, score, links)
            C.check_split(kept, score, y, groups)
            inner = []
            kf = StratifiedGroupKFold(n_splits=3)
            for j, (tr, va) in enumerate(kf.split(np.zeros(len(kept)), y[kept], groups[kept]), 1):
                tr, va = kept[tr], kept[va]
                fit = C.purge(tr, va, links)
                C.check_split(fit, va, y, groups)
                inner.append((j, fit, va, len(tr) - len(fit)))
            tr, va, how = C.val_slice(kept, y, groups, SEED)
            fit = C.purge(tr, va, links)
            C.check_split(fit, va, y, groups)
            chooses = set(fit) | set(va) | {i for _, a, b, _ in inner for i in (*a, *b)}
            assert not chooses & set(score), "the outer fold would take part in the choice of an epoch or a configuration"
            if links is not None:
                apart = [(score, np.r_[fit, va]), (va, fit), *((b, a) for _, a, b, _ in inner)]
                assert not any(len(C.linked(links, a, b)) for a, b in apart), "a link joins a training side to what it is judged on"
            plan.append(dict(fold=fold, score=score, inner=inner, train=fit, val=va, how=how, n_purged=len(side) - len(kept),
                             n_purged_val=len(tr) - len(fit)))
    except (AssertionError, RuntimeError, ValueError) as e:
        raise SystemExit(f"E1, outer fold {len(plan) + 1}: {e}. {len(set(groups))} groups, largest {max(Counter(groups).values())} "
                         "images. Nothing was trained.")
    return plan


def select_config(rows):
    """The manuscript's rule on the inner fits of one model and outer fold: highest mean best-epoch accuracy over the inner folds, ties to
    the lower learning rate, then the smaller batch. rows: dicts with lr, batch, best_val_acc. Returns (lr, batch)."""
    acc = defaultdict(list)
    for r in rows:
        acc[float(r["lr"]), int(r["batch"])].append(float(r["best_val_acc"]))
    mean = {c: round(sum(v) / len(v), 10) for c, v in acc.items()}   # rounded: equal means can differ in the last bit of the sum
    return min(mean, key=lambda c: (-mean[c], c[0], c[1]))


OTHER_SPLIT = "a finished fit used another split (other scikit-learn version or groups file): use another --out"


def main(argv=None):
    ap = C.parser(__doc__)
    ap.add_argument("--limit-grid", type=int, help="smoke test: only the first N of the 6 (lr, batch) pairs")
    ap.add_argument("--groups-map", help='{"class/filename": label} JSON: the grouping of the folds instead of that of --groups')
    ap.add_argument("--links", help="CSV with the columns a, b: pairs of images that show overlapping fields; purges every training side")
    a = ap.parse_args(argv)
    out = C.setup(a)
    data = C.Data(a)
    y, grid = data.y, GRID[:a.limit_grid]
    g = data.groups if a.groups_map is None else C.load_labels(a.groups_map, data.keys)
    links = C.load_links(a.links, data.keys) if a.links else None
    sha, plan = C.groups_sha(g), splits(y, g, links)
    for p in plan:
        print(f"outer fold {p['fold']}: scored {len(p['score'])}, purged {p['n_purged']} + {p['n_purged_val']} (validation), validation "
              f"{len(p['val'])} (per class {C.per_class(y, p['val'])}; {p['how']}), train {len(p['train'])}", flush=True)
    expect = lambda r: {"groups_sha": sha}
    with C.locked(out / "nested"):
        inner = C.Log(a, out / "nested_inner.csv", INNER, ["model", "fold", "inner", "lr", "batch"], expect=expect)
        outer = C.Log(a, out / "nested_outer.csv", OUTER, ["model", "fold"],
                      out / "nested_predictions.csv", C.pred_cols(["model", "fold"], data, "groups_sha"), expect=expect)
        same = dict(epochs=a.epochs, pretrained=int(a.pretrained), groups_sha=sha)
        for name in a.models:
            for p in plan:
                fold, rows = p["fold"], []
                for lr, bs in grid:
                    for j, tr, va, cut in p["inner"]:
                        fit, split = dict(model=name, fold=fold, inner=j, lr=lr, batch=bs), C.fingerprint(tr, va)
                        if inner.get(**fit) is None:
                            seed = SEED + fold + 100 * j      # the same for all pairs of an inner fold
                            r = C.run_fit(data, name, tr, va, lr, bs, seed, a)
                            inner.add(dict(fit, **r, n_train=len(tr), n_val=len(va), n_purged=cut, split=split, seed=seed, **same))
                            print(f"{name} outer {fold} inner {j} lr={lr} bs={bs}: {r['best_val_acc']:.4f} (ep {r['best_epoch']}) "
                                  f"{r['seconds']}s", flush=True)
                        assert inner.get(**fit)["split"] == split, OTHER_SPLIT
                        rows.append(inner.get(**fit))
                lr, bs = select_config(rows)
                tr, va, score = p["train"], p["val"], p["score"]
                done, split = outer.get(model=name, fold=fold), C.fingerprint(tr, va, score)
                if done:
                    assert (float(done["lr"]), int(done["batch"])) == (lr, bs), "the finished outer fit used another pair (--limit-grid?)"
                    assert done["split"] == split, OTHER_SPLIT
                    continue
                r = C.run_fit(data, name, tr, va, lr, bs, SEED + fold, a, score=score, last=True)
                preds = C.pred_rows(data, score, r.pop("pred"), r.pop("prob"), model=name, fold=fold, groups_sha=sha)
                chosen = [float(x["best_val_acc"]) for x in rows if (float(x["lr"]), int(x["batch"])) == (lr, bs)]
                outer.add(dict(model=name, fold=fold, lr=lr, batch=bs, inner_acc=float(np.mean(chosen)), **r, n_train=len(tr), n_val=len(va),
                               val_per_class=C.per_class(y, va), n_purged=p["n_purged"], n_purged_val=p["n_purged_val"], n_score=len(score),
                               groups_train=len(set(g[tr])), groups_val=len(set(g[va])), groups_score=len(set(g[score])),
                               scored_with_field_link="" if links is None else len(C.linked(links, score, np.r_[tr, va])),
                               split_try=p["how"], split=split, seed=SEED + fold, **same), preds)
                print(f"{name} outer {fold}: lr={lr} bs={bs} acc {r['acc']:.4f} last epoch {r['acc_last']:.4f} {r['seconds']}s", flush=True)
    print("E1 done", flush=True)


if __name__ == "__main__":
    main()
