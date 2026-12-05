"""Pack the locked (seed 42) models for the Jetson: ONNX (opset 17, batch 1, input/output names as trt_g.py expects),
the 325 test inputs exactly as the evaluation saw them, labels, PyTorch FP32 reference logits, a 128-image
INT8 calibration set drawn from the training files of the locked EfficientViT-B0 run, and the state dicts."""
import sys, types, json, os, hashlib
for n in ("wandb", "seaborn"): sys.modules.setdefault(n, types.ModuleType(n))
import numpy as np, torch, timm, pandas as pd
import train as T

RUNS, OUT = "/w/runs_v2", "/w/jetson_pack_v2"
MODELS = ["efficientnet_b0", "efficientvit_b0", "xception41", "convnextv2_tiny", "swin_tiny_patch4_window7_224",
          "inception_v4", "nextvit_base", "deit3_base_patch16_224"]
os.makedirs(OUT, exist_ok=True)
class_names = T.get_class_names("/w/split_out/train")
_, eval_tf = T.get_transforms()
ds = T.CustomDataset("/w/split_out/test", class_names, eval_tf)
X = torch.stack([ds[i][0] for i in range(len(ds))]).numpy().astype(np.float32); y = np.array(ds.labels)
assert X.shape == (325, 3, 224, 224) and X.min() >= 0 and X.max() <= 1
np.save(f"{OUT}/test_x.npy", X); np.save(f"{OUT}/test_y.npy", y)

# INT8 calibration images: 32 per class from the training files of the locked EfficientViT-B0 run (never validation/test)
lock = json.load(open(f"{RUNS}/efficientvit_b0/seed42/lock.json"))
rng = np.random.default_rng(0); cal = []
tr = [f for f in lock["train_files"]]
by = {c: [f for f in tr if f"/{cn}/" in f] for c, cn in enumerate(class_names)}
for c in range(4):
    for f in rng.choice(by[c], 32, replace=False):
        cal.append(eval_tf(T.Image.open(f).convert("RGB")).numpy())
np.save(f"{OUT}/calib_x.npy", np.stack(cal).astype(np.float32))

dev = "cuda"; rows = []
for m in MODELS:
    model = timm.create_model(m, pretrained=False, num_classes=4)
    model.load_state_dict(torch.load(f"{RUNS}/{m}/seed42/best.pt", map_location="cpu")); model.eval().to(dev)
    with torch.no_grad():
        lg = torch.cat([model(torch.from_numpy(X[i:i + 25]).to(dev)).cpu() for i in range(0, 325, 25)]).numpy()
    pred = lg.argmax(1)
    csv = pd.read_csv(f"{RUNS}/{m}/seed42/test_predictions.csv")
    assert (pred == csv.pred.to_numpy()).all(), f"{m}: reference logits disagree with the locked test predictions"
    np.save(f"{OUT}/logits_pt_{m}.npy", lg.astype(np.float32))
    torch.onnx.export(model.cpu(), torch.zeros(1, 3, 224, 224), f"{OUT}/{m}.onnx", input_names=["input"],
                      output_names=["output"], opset_version=17, dynamo=False)
    torch.save(model.state_dict(), f"{OUT}/{m}.pth")
    h = hashlib.sha256(open(f"{RUNS}/{m}/seed42/best.pt", "rb").read()).hexdigest()
    rows.append(dict(model=m, acc=float((pred == y).mean()), sha256=h, onnx_mb=round(os.path.getsize(f"{OUT}/{m}.onnx") / 1e6, 1)))
    print(rows[-1], flush=True)
json.dump(rows, open(f"{OUT}/pack.json", "w"), indent=1)
