"""E5: on the test set the eight architectures were compared only at their own data fractions. Here train_locked_v3.py
itself runs with r = 1.0 for every model and writes to a new folder; nothing else is changed.
THIS IS THE ONLY SCRIPT OF THE REVISION THAT READS THE 325 TEST IMAGES. A post hoc set: all 24 runs (8 models, seeds 42, 43, 44) are
reported and none is used to select anything.

    python e5_full_data.py --model efficientvit_b0 --seed 42 --out /out/e5
    --w DIR stands in for /w in a smoke test (with --dry): train_locked_v3.py opens /w/selection.json, /w/rstar.json and /w/cv_out/ itself.
    Other arguments (--dry, --epochs, --workers) go to train_locked_v3.py. A run that already has test_result.json is not repeated.
"""
import argparse, builtins, importlib.util, sys
from pathlib import Path

import common as C


def load_locked(w="/w"):
    """train_locked_v3.py as a module with r = 1.0 for every model; `w` replaces /w in the paths that module opens."""
    found = [Path(d) / "train_locked_v3.py" for d in sys.path if (Path(d) / "train_locked_v3.py").is_file()]
    assert found, "train_locked_v3.py not found (set HELPERS)"
    spec = importlib.util.spec_from_file_location("train_locked_v3", found[0])
    mod = importlib.util.module_from_spec(spec)
    if w != "/w":
        mod.open = lambda f, *a, **k: builtins.open(w.rstrip("/") + str(f)[2:] if str(f).startswith("/w/") else f, *a, **k)
    spec.loader.exec_module(mod)
    mod.CONFIG = {m: (lr, bs, 1.0) for m, (lr, bs, _) in mod.CONFIG.items()}
    return mod


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="/w/r1_out/e5")
    ap.add_argument("--w", default="/w")
    a, rest = ap.parse_known_args(argv)
    out = C.check_out(a.out)
    if "--dry" not in rest and (out / a.model / f"seed{a.seed}" / "test_result.json").exists():
        print(f"E5 {a.model} seed {a.seed}: already evaluated, skipped")
        return
    mod = load_locked(a.w)
    args = ["--model", a.model, "--seed", str(a.seed), "--out", str(out)]
    if a.w != "/w":
        args += ["--train_dir", f"{a.w}/split_out/train", "--test_dir", f"{a.w}/split_out/test"]
    old, sys.argv = sys.argv, ["train_locked_v3.py", *args, *rest]
    try:
        mod.main()
    finally:
        sys.argv = old


if __name__ == "__main__":
    main()
