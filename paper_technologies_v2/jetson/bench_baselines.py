"""PyTorch (CUDA, FP32) and ONNX Runtime (CUDA EP, FP32) baselines for the locked models, same protocol as trt_g.py:
batch 1, input resident on the GPU, 200 warm-up + 2000 timed inferences (perf_counter, synchronized), then a
sustained phase. Also parity on the 325 test images against the reference logits.
usage: bench_baselines.py <model> {torch|ort} [secs]"""
import sys, json, time, numpy as np
m, be = sys.argv[1], sys.argv[2]; secs = float(sys.argv[3]) if len(sys.argv) > 3 else 30
X, y, ref = np.load("test_x.npy"), np.load("test_y.npy"), np.load(f"logits_pt_{m}.npy").argmax(1)
if be == "torch":
    import torch, timm
    net = timm.create_model(m, pretrained=False, num_classes=4); net.load_state_dict(torch.load(f"{m}.pth", map_location="cpu"))
    net = net.eval().cuda(); xs = torch.from_numpy(X).cuda()
    def run(i=0):
        with torch.no_grad(): o = net(xs[i:i + 1])
        torch.cuda.synchronize(); return o
    pred = np.array([int(run(i).argmax(1)) for i in range(len(X))])
else:
    import onnxruntime as ort
    so = ort.SessionOptions(); s = ort.InferenceSession(f"{m}.onnx", so, providers=["CUDAExecutionProvider"])
    assert "CUDAExecutionProvider" in s.get_providers()
    xin = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(X[:1]), "cuda", 0)
    oval = ort.OrtValue.ortvalue_from_numpy(np.zeros((1, 4), np.float32), "cuda", 0)
    def run(i=0):
        b = s.io_binding(); b.bind_ortvalue_input("input", xin); b.bind_ortvalue_output("output", oval)
        s.run_with_iobinding(b); b.synchronize_outputs()
    pred = np.array([int(s.run(None, {"input": X[i:i + 1]})[0].argmax(1)) for i in range(len(X))])
for _ in range(200): run()
lat = []
for _ in range(2000):
    t = time.perf_counter(); run(); lat.append((time.perf_counter() - t) * 1e3)
lat = np.array(lat); t0 = time.time(); n = 0
while time.time() - t0 < secs: run(); n += 1
print(json.dumps(dict(model=m, prec=be + "_fp32", warmup=200, iters=2000, mean_ms=round(float(lat.mean()), 3), std_ms=round(float(lat.std()), 3),
      p99_ms=round(float(np.percentile(lat, 99)), 3), fps=round(1000 / float(lat.mean()), 1), sustained_fps=round(n / (time.time() - t0), 1),
      eval_acc=round(float((pred == y).mean()), 4), correct=int((pred == y).sum()), agree_pt_fp32=round(float((pred == ref).mean()), 4))))
