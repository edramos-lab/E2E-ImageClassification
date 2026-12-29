"""Continuous inference with the throughput of every 10 s window (trt_g.py prints totals only).
usage, in a folder with engine_MODEL_PREC.plan and test_MODEL.npy: long_bench.py TRT_G_DIR MODEL PREC MINUTES"""
import ctypes, json, sys, time
import numpy as np

sys.dont_write_bytecode = True  # leave no __pycache__ in the engine folder
sys.path.insert(0, sys.argv[1])
import trt_g as g  # noqa: E402  (the helpers of the existing script; not a copy)

model, prec, minutes = sys.argv[2], sys.argv[3], float(sys.argv[4])
eng = g.trt.Runtime(g.LOG).deserialize_cuda_engine(open(f"engine_{model}_{prec}.plan", "rb").read())
ctx = eng.create_execution_context()
din, dout = g.malloc(3 * 224 * 224 * 4), g.malloc(16)
ctx.set_tensor_address("input", int(din.value)); ctx.set_tensor_address("output", int(dout.value))
st = ctypes.c_void_p(); g.chk(g.cudart.cudaStreamCreate(ctypes.byref(st)))
g.h2d(din, np.load(f"test_{model}.npy")[:1])


def infer():
    assert ctx.execute_async_v3(st.value)
    g.chk(g.cudart.cudaStreamSynchronize(st))


for _ in range(200):
    infer()
start = window = time.time(); n = 0
while True:
    infer(); n += 1
    now = time.time()
    done = now - start >= 60 * minutes
    if done or now - window >= 10:
        # "end" uses the time stamp format of tegrastats so that the two logs can be joined
        print(json.dumps(dict(t_s=round(now - start, 1), dt_s=round(now - window, 2), end=time.strftime("%m-%d-%Y %H:%M:%S"),
                              fps=round(n / (now - window), 1))), flush=True)
        window, n = now, 0
    if done:
        break
