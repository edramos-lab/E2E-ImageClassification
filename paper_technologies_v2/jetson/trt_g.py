"""Generic TensorRT build/bench for <model>.onnx on the Jetson (system tensorrt + numpy + ctypes).
usage: trt_g.py build MODEL {fp32|fp16|int8} | bench MODEL PREC WARMUP ITERS SECONDS"""
import ctypes, sys, time, json, os
import numpy as np
import tensorrt as trt

cudart = ctypes.CDLL("/usr/local/cuda/lib64/libcudart.so")
LOG = trt.Logger(trt.Logger.WARNING)
NCAL = 128


def chk(r):
    assert r == 0, f"cuda error {r}"


def malloc(n):
    p = ctypes.c_void_p(); chk(cudart.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(n))); return p


def h2d(dst, arr):
    arr = np.ascontiguousarray(arr)
    chk(cudart.cudaMemcpy(dst, arr.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(arr.nbytes), 1))


class Calib(trt.IInt8EntropyCalibrator2):
    def __init__(self, data, cache):
        super().__init__(); self.data, self.i, self.cache = data, 0, cache
        self.buf = malloc(3 * 224 * 224 * 4)

    def get_batch_size(self): return 1

    def get_batch(self, names):
        if self.i >= len(self.data): return None
        h2d(self.buf, self.data[self.i:self.i + 1]); self.i += 1
        return [int(self.buf.value)]

    def read_calibration_cache(self):
        return open(self.cache, "rb").read() if os.path.exists(self.cache) else None

    def write_calibration_cache(self, c): open(self.cache, "wb").write(c)


def build(model, prec):
    b = trt.Builder(LOG); net = b.create_network(0); p = trt.OnnxParser(net, LOG)
    assert p.parse(open(f"{model}.onnx", "rb").read()), [p.get_error(i) for i in range(p.num_errors)]
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(os.environ.get("WS_MB", 1024)) << 20)
    if prec in ("fp16", "int8"): cfg.set_flag(trt.BuilderFlag.FP16)
    if prec == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)
        cfg.int8_calibrator = Calib(np.load(f"calib_{model}.npy")[:NCAL], f"calib_{model}.bin")
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if os.environ.get("OPT_LVL"): cfg.builder_optimization_level = int(os.environ["OPT_LVL"])
    t = time.time(); plan = b.build_serialized_network(net, cfg); assert plan is not None, "build failed"
    open(f"engine_{model}_{prec}.plan", "wb").write(plan)
    info = json.loads(trt.Runtime(LOG).deserialize_cuda_engine(plan).create_engine_inspector()
                      .get_engine_information(trt.LayerInformationFormat.JSON))
    cnt = {k: sum(k in json.dumps(l) for l in info.get("Layers", [])) for k in ("Int8", "Half", "Float")}
    print(json.dumps(dict(model=model, prec=prec, build_s=round(time.time() - t, 1), plan_mb=round(plan.nbytes / 1e6, 2),
                          layers=len(info.get("Layers", [])), precision_mentions=cnt)))


def bench(model, prec, warm, iters, secs):
    eng = trt.Runtime(LOG).deserialize_cuda_engine(open(f"engine_{model}_{prec}.plan", "rb").read())
    ctx = eng.create_execution_context()
    din, dout = malloc(3 * 224 * 224 * 4), malloc(16)
    ctx.set_tensor_address("input", int(din.value)); ctx.set_tensor_address("output", int(dout.value))
    st = ctypes.c_void_p(); chk(cudart.cudaStreamCreate(ctypes.byref(st)))
    h2d(din, np.load(f"test_{model}.npy")[:1])

    def infer(): assert ctx.execute_async_v3(st.value); chk(cudart.cudaStreamSynchronize(st))
    for _ in range(warm): infer()
    lat = []
    for _ in range(iters):
        t = time.perf_counter(); infer(); lat.append((time.perf_counter() - t) * 1e3)
    lat = np.array(lat)
    r = dict(model=model, prec=prec, warmup=warm, iters=iters, mean_ms=round(lat.mean(), 3), std_ms=round(lat.std(), 3),
             p50_ms=round(float(np.percentile(lat, 50)), 3), p99_ms=round(float(np.percentile(lat, 99)), 3),
             fps=round(1000 / lat.mean(), 1))
    t0 = time.time(); n = 0
    while time.time() - t0 < secs: infer(); n += 1
    if secs: r["sustained_fps"] = round(n / (time.time() - t0), 1)
    print(json.dumps(r))


def evaluate(model, prec):
    eng = trt.Runtime(LOG).deserialize_cuda_engine(open(f"engine_{model}_{prec}.plan", "rb").read())
    ctx = eng.create_execution_context()
    din, dout = malloc(3 * 224 * 224 * 4), malloc(16)
    ctx.set_tensor_address("input", int(din.value)); ctx.set_tensor_address("output", int(dout.value))
    st = ctypes.c_void_p(); chk(cudart.cudaStreamCreate(ctypes.byref(st)))
    X, y, ref = np.load(f"test_{model}.npy"), np.load("test_y.npy"), np.load(f"logits_pt_{model}.npy").argmax(1)
    out = np.zeros((len(X), 4), np.float32)
    for i in range(len(X)):
        h2d(din, X[i:i + 1]); assert ctx.execute_async_v3(st.value); chk(cudart.cudaStreamSynchronize(st))
        o = np.zeros((1, 4), np.float32); chk(cudart.cudaMemcpy(o.ctypes.data_as(ctypes.c_void_p), dout, ctypes.c_size_t(16), 2)); out[i] = o[0]
    p = out.argmax(1)
    print(json.dumps(dict(model=model, prec=prec, eval_acc=round(float((p == y).mean()), 4), correct=int((p == y).sum()), n=len(y),
                          agree_pt_fp32=round(float((p == ref).mean()), 4))))


if __name__ == "__main__":
    if sys.argv[1] == "build": build(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "eval": evaluate(sys.argv[2], sys.argv[3])
    else: bench(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]))
