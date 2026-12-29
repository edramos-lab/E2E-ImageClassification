"""E2, E4: the leakage control in which only the splitter changes, the sensitivity to the grouping in the absence of
patient identifiers and morphology or stain.

Arms (--arms): `image` = StratifiedKFold(5, shuffle, 0), images split one by one as in the original protocol; `grouped` =
StratifiedGroupKFold(5), unshuffled, on the identity groups; `name=path.json` = the same on other groups ({"class/filename": label}), for
example field or blocks. Per fold:
1. the training side of the arm; for the arms in --purge, without the images that --links joins to a scored image of the fold;
2. for a ratio below 1, images drawn at random within each class from that side, one by one: round(ratio x the smallest count of the class
   among the --reference arms) of each class (--reference: same syntax as --arms; default: the arms run);
3. the validation slice, whole groups of the arm among these images (C.balanced_split: of the seeded candidates that hold 10-20%, the one with
   the best class balance; 10-30% if there is none, and split_try says so);
4. every arm cut, image by image, to the smallest training count of each class among the reference arms, so that all arms train on the same
   number of images of each class.
Draws and cuts remove training images only, so they cannot create a leak, and each is seeded by seed, fold and class, so it does not depend on
which other arms are run. The scored fold is predicted once. Where a draw or a slice is impossible, the run stops before any training.

Writes control_runs.csv and control_predictions.csv into --out; rerun to resume. Every row carries groups_sha (SHA-1 of the arm's labels):
finished fits of another grouping or split are refused. n_purged: images removed by the purge. val_per_class: images of each class in the
validation slice. scored_with_sibling: scored images whose identity group is in training or validation. scored_with_field_link: scored images
that --links (CSV, columns a, b) joins to a training or validation image (empty without --links); it is asserted to be 0 for the purged arms
and for the arm `field`.

    E2: --arms image grouped field=F.json blocks=B.json --links L.csv --purge blocks --ratios 1.0
        --arms image grouped field=F.json --links L.csv --ratios 0.1      (no blocks arm at this ratio, so none in the reference either)
    E4: --arms blocks=B.json --reference (the arms of the r = 1.0 call) --links L.csv --purge blocks --view plain|nobar|cells --ratios 1.0

E4 views, applied in training and in scoring, all made from the 224 px image of the evaluation resize (torchvision Resize((224, 224)) of the
PIL image), once, into --out/view_<name>.npy (`full`, the default, keeps the path of train.py): `plain` = that image, nothing masked; `nobar` =
the corner that holds every burned-in scale bar (rows 191-223, columns 189-223), whose type follows the class, filled with background texture
of the same image (patch of b15_scale_bar_exchange.py, taken from outside the 10 px cell mask and the corner); `cells` = every pixel outside
the cell mask (4 px), and the corner, grey 235. plain - nobar is the use of the scale bar, nobar - cells that of all that lies outside the
leukocytes.
"""
import json
from collections import Counter

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

import common as C

RUNS = ["arm", "view", "ratio", "model", "seed", "fold", "lr", "batch", "acc", "best_epoch", "best_val_acc", "best_val_loss", "val_acc_last",
        "n_train", "n_val", "val_per_class", "n_score", "groups_train", "groups_val", "groups_score", "scored_with_sibling", "n_purged",
        "scored_with_field_link", "split_try", "split", "groups_sha", "epochs", "pretrained", "seconds"]
KEY = ["arm", "view", "ratio", "model", "seed", "fold"]


def arm_groups(spec, data):
    """(arm name, group of every image, grouped arm?)"""
    if spec == "image":
        return "image", np.arange(len(data.y)), False
    if spec == "grouped":
        return "grouped", data.groups, True
    name, sep, path = spec.partition("=")
    assert sep and name not in ("", "image", "grouped"), f"--arms: '{spec}' is not image, grouped or name=path.json"
    return name, C.load_labels(path, data.keys), True


def folds(y, groups, grouped):
    """(training side, scored fold) for the five folds of an arm."""
    kf = StratifiedGroupKFold(n_splits=5) if grouped else StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    return list(kf.split(np.zeros(len(y)), y, groups if grouped else None))


def draw(data, idx, counts, key):
    """counts[c] images of each class c, drawn at random from the images `idx`. `key` and the class seed each draw."""
    out = []
    for c, n in enumerate(counts):
        of = idx[data.y[idx] == c]
        if len(of) < n:
            raise ValueError(f"{n} images of class {data.classes[c]} are needed and the arm has {len(of)}")
        out.append(np.random.default_rng([*key, c]).choice(of, n, replace=False))
    return np.sort(np.concatenate(out))


def fewest(y, sets):
    """The smallest number of images of each class among several sets of images."""
    return np.min([np.bincount(y[i], minlength=4) for i in sets], axis=0)


def refuse(data, groups, idx, where, why):
    """Stops the run, with what is needed to see why the groups make the split impossible."""
    per = {c: (int((data.y[idx] == i).sum()), len(set(groups[idx][data.y[idx] == i]))) for i, c in enumerate(data.classes)}
    raise SystemExit(f"{where}: {why}. Training side: {len(idx)} images, (images, groups) per class {per}, largest group "
                     f"{max(Counter(groups[idx]).values())} images. Nothing was trained.")


def arm_sides(data, arm, groups, grouped, links=None, purge=False):
    """The five folds of one arm: the training side (purged, if asked) and the scored fold."""
    y, out = data.y, []
    try:
        five = folds(y, groups, grouped)
    except ValueError as e:                             # for example fewer than five groups
        refuse(data, groups, np.arange(len(y)), f"arm {arm}", e)
    for fold, (side, score) in enumerate(five, 1):
        kept = C.purge(side, score, links) if purge else side
        try:
            C.check_split(kept, score, y, groups if grouped else None)
        except AssertionError as e:
            refuse(data, groups, kept, f"arm {arm}, fold {fold}", f"{e} (scored fold per class: {C.per_class(y, score)})")
        out.append(dict(fold=fold, kept=kept, score=score, n_purged=len(side) - len(kept)))
    return out


def plan(data, arms, ratios, seed, reference=None, links=None, purge=()):
    """{(arm, ratio): five fold splits} for the requested and the reference arms, built, matched and checked before anything is trained."""
    reference = arms if reference is None else reference
    specs = {}
    for name, groups, grouped in [*reference, *arms]:
        assert name not in specs or np.array_equal(specs[name][0], groups), f"arm {name} is given twice, with different groups"
        specs[name] = (groups, grouped)
    assert set(purge) <= set(specs), f"--purge: no arm of --arms or --reference is called {sorted(set(purge) - set(specs))}"
    assert links is not None or not purge, "--purge needs --links"
    y, ref = data.y, [n for n, _, _ in reference]
    sides = {n: arm_sides(data, n, g, k, links, n in purge) for n, (g, k) in specs.items()}
    result = {}
    for ratio in ratios:
        result.update({(n, ratio): [] for n in specs})
        for f in range(5):
            quota = None if ratio >= 1 else np.round(ratio * fewest(y, [sides[n][f]["kept"] for n in ref])).astype(int)
            for name, (groups, _) in specs.items():
                s = sides[name][f]
                drawn = s["kept"]
                try:
                    if quota is not None:
                        drawn = draw(data, drawn, quota, (seed, s["fold"], 0))
                    tr, va, how = C.val_slice(drawn, y, groups, seed)
                except (AssertionError, RuntimeError, ValueError) as e:
                    refuse(data, groups, drawn, f"arm {name}, ratio {ratio}, fold {s['fold']}", e)
                result[name, ratio].append(dict(s, train=tr, val=va, how=how, side=len(s["kept"]), drawn=len(drawn)))
            target = fewest(y, [result[n, ratio][f]["train"] for n in ref])
            for name, (groups, _) in specs.items():
                s = result[name, ratio][f]
                where = f"arm {name}, ratio {ratio}, fold {s['fold']}"
                try:
                    s["train"] = draw(data, s["train"], target, (seed, s["fold"], 1))
                    C.check_split(s["train"], s["val"], y, groups)
                except (AssertionError, ValueError) as e:
                    refuse(data, groups, s["train"], where, e)
                n = None if links is None else len(C.linked(links, s["score"], np.r_[s["train"], s["val"]]))
                assert not n or not (name in purge or name == "field"), \
                    f"{where}: {n} scored images are linked to a training or validation image"
        for name in specs:
            five = result[name, ratio]
            column = lambda key: [s[key] for s in five]
            print(f"arm {name}, ratio {ratio}, folds 1-5: purged {column('n_purged')}, training side {column('side')}, drawn {column('drawn')}, "
                  f"validation {[len(s['val']) for s in five]} (per class {[C.per_class(y, s['val']) for s in five]}), "
                  f"train {[len(s['train']) for s in five]}", flush=True)
        print(f"ratio {ratio}: training images of each class, the same in every arm, folds 1-5: "
              f"{[C.per_class(y, s['train']) for s in result[ref[0], ratio]]}", flush=True)
    return result


def main(argv=None):
    ap = C.parser(__doc__)
    ap.add_argument("--arms", nargs="+", default=["image", "grouped"])
    ap.add_argument("--reference", nargs="+", help="arms (same syntax) that set the number of training images; default: --arms")
    ap.add_argument("--links", help="CSV with the columns a, b: pairs of images (class/filename) that show overlapping fields")
    ap.add_argument("--purge", nargs="+", default=[], metavar="ARM",
                    help="arms whose training side loses the images that --links joins to a scored image of the fold")
    ap.add_argument("--view", choices=["full", "plain", "nobar", "cells"], default="full")
    ap.add_argument("--ratios", nargs="+", type=float, default=[1.0, 0.1])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default="/w/selection.json", help="selection.json with the locked lr and batch per model")
    a = ap.parse_args(argv)
    out = C.setup(a)
    data = C.Data(a)
    with open(a.config) as f:
        config = json.load(f)["config"]
    links = C.load_links(a.links, data.keys) if a.links else None
    arms = [arm_groups(s, data) for s in a.arms]
    assert len({n for n, _, _ in arms}) == len(arms), "two arms have the same name"
    reference = None if a.reference is None else [arm_groups(s, data) for s in a.reference]
    splits = plan(data, arms, a.ratios, a.seed, reference, links, a.purge)
    shas = {n: C.groups_sha(g) for n, g, _ in [*(reference or []), *arms]}
    prints = {(n, q, s["fold"]): C.fingerprint(s["train"], s["val"], s["score"]) for (n, q), five in splits.items() for s in five}

    def expect(r):                                      # a finished row must come from the same grouping and the same split
        k = (r["arm"], float(r["ratio"]), int(r["fold"]))
        want = {"groups_sha": shas[r["arm"]]} if r["arm"] in shas else {}
        return dict(want, split=prints[k]) if k in prints and int(r["seed"]) == a.seed else want

    with C.locked(out / "control"):
        if a.view != "full":
            C.build_view(data, a.view, out)             # once, before any fit
        log = C.Log(a, out / "control_runs.csv", RUNS, KEY, out / "control_predictions.csv", C.pred_cols(KEY, data, "groups_sha"),
                    expect=expect)
        for name in a.models:
            lr, bs = config[name]["lr"], config[name]["batch"]
            for ratio in a.ratios:
                for arm, _, _ in arms:
                    for s in splits[arm, ratio]:
                        tr, va, score = s["train"], s["val"], s["score"]
                        fit = dict(arm=arm, view=a.view, ratio=ratio, model=name, seed=a.seed, fold=s["fold"])
                        linked = "" if links is None else len(C.linked(links, score, np.r_[tr, va]))
                        done = log.get(**fit)
                        if done:
                            assert (float(done["lr"]), int(done["batch"])) == (lr, bs), \
                                f"{fit} was finished with another lr / batch: use another arm name or --out"
                            if links is not None:       # counted from file names only, so a finished fit can still get it
                                log.amend(fit, "scored_with_field_link", linked)
                            continue
                        r = C.run_fit(data, name, tr, va, lr, bs, a.seed + s["fold"], a, view=a.view, score=score)
                        preds = C.pred_rows(data, score, r.pop("pred"), r.pop("prob"), **fit, groups_sha=shas[arm])
                        sibling = int(np.isin(data.groups[score], data.groups[np.r_[tr, va]]).sum())
                        identity = {f"groups_{k}": len(set(data.groups[i])) for k, i in (("train", tr), ("val", va), ("score", score))}
                        log.add(dict(fit, lr=lr, batch=bs, **r, **identity, n_train=len(tr), n_val=len(va), val_per_class=C.per_class(data.y, va),
                                     n_score=len(score), scored_with_sibling=sibling, n_purged=s["n_purged"], scored_with_field_link=linked,
                                     split_try=s["how"], split=prints[arm, ratio, s["fold"]], groups_sha=shas[arm], epochs=a.epochs,
                                     pretrained=int(a.pretrained)), preds)
                        print(f"{name} {arm} {a.view} r={ratio} fold {s['fold']}: acc {r['acc']:.4f} (ep {r['best_epoch']}) "
                              f"n_train {len(tr)} {r['seconds']}s", flush=True)
    print("done", a.arms, a.view, a.ratios, flush=True)


if __name__ == "__main__":
    main()
