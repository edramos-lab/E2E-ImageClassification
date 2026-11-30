"""Export locked DeiT-III in ONNX variants and check each against the PyTorch reference logits with ONNX Runtime (CPU)."""
import os, sys, numpy as np, torch, timm
sys.path.insert(0, "/w/pylibs")
import onnxruntime as ort
m = "deit3_base_patch16_224"
X = np.load("/w/jetson_pack/test_x.npy"); ref = np.load(f"/w/jetson_pack/logits_pt_{m}.npy"); y = np.load("/w/jetson_pack/test_y.npy")
net = timm.create_model(m, pretrained=False, num_classes=4); net.load_state_dict(torch.load(f"/w/jetson_pack/{m}.pth", map_location="cpu")); net.eval()
def check(path, tag):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    lg = np.concatenate([s.run(None, {"input": X[i:i + 1]})[0] for i in range(0, 325, 5)])  # every 5th image, batch 1
    idx = np.arange(0, 325, 5)
    print(tag, "agree", float((lg.argmax(1) == ref[idx].argmax(1)).mean()), "maxabs", float(np.abs(lg - ref[idx]).max()), flush=True)
for tag, opset, fused in [("fused_op17", 17, True), ("unfused_op17", 17, False), ("unfused_op13", 13, False)]:
    timm.layers.set_fused_attn(fused) if hasattr(timm.layers, "set_fused_attn") else None
    for mod in net.modules():
        if hasattr(mod, "fused_attn"): mod.fused_attn = fused
    p = f"/w/jetson_pack/deit_{tag}.onnx"
    torch.onnx.export(net, torch.zeros(1, 3, 224, 224), p, input_names=["input"], output_names=["output"], opset_version=opset, dynamo=False)
    check(p, tag)
