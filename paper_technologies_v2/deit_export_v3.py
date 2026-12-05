"""Re-export the locked DeiT-III (v3) with explicit attention (opset 17, no fused scaled-dot-product attention), as in the
first locked set, and check it against the PyTorch reference logits with ONNX Runtime (CPU) on every 5th test image."""
import sys, numpy as np, torch, timm
sys.path.insert(0, "/w/pylibs")
import onnxruntime as ort
P = "/w/jetson_pack_v3"; m = "deit3_base_patch16_224"
X = np.load(f"{P}/test_x.npy"); ref = np.load(f"{P}/logits_pt_{m}.npy")
net = timm.create_model(m, pretrained=False, num_classes=4); net.load_state_dict(torch.load(f"{P}/{m}.pth", map_location="cpu")); net.eval()
for mod in net.modules():
    if hasattr(mod, "fused_attn"): mod.fused_attn = False
torch.onnx.export(net, torch.zeros(1, 3, 224, 224), f"{P}/deit_unfused_op17.onnx", input_names=["input"], output_names=["output"], opset_version=17, dynamo=False)
s = ort.InferenceSession(f"{P}/deit_unfused_op17.onnx", providers=["CPUExecutionProvider"])
idx = np.arange(0, 325, 5); lg = np.concatenate([s.run(None, {"input": X[i:i + 1]})[0] for i in idx])
print("agree", float((lg.argmax(1) == ref[idx].argmax(1)).mean()), "maxabs", float(np.abs(lg - ref[idx]).max()))
