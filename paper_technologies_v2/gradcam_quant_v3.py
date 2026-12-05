"""Quantitative checks of the saved Grad-CAM maps of the locked (seed 42) models on the 325 test images, without expert masks:
 (1) deletion / insertion faithfulness against a random-saliency baseline;
 (2) share of Grad-CAM energy in the scale-bar corner (bottom 10% x right 30% of the image, 3% of the area);
 (3) effect of blanking the scale-bar corner (and a same-size control corner, bottom-left) on the predictions."""
import json, numpy as np, torch, timm, torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur
MODELS = ["efficientnet_b0", "efficientvit_b0", "xception41", "convnextv2_tiny", "swin_tiny_patch4_window7_224",
          "inception_v4", "nextvit_base", "deit3_base_patch16_224"]
X = torch.from_numpy(np.load("/w/jetson_pack_v3/test_x.npy")); y = np.load("/w/jetson_pack_v3/test_y.npy")
dev = "cuda"; STEPS = 21; N = 224 * 224
fr = torch.linspace(0, 1, STEPS)
out = {}


def probs_of(model, imgs, cls, bs=84):
    ps = []
    with torch.no_grad():
        for i in range(0, len(imgs), bs):
            ps.append(F.softmax(model(imgs[i:i + bs].to(dev)), 1)[:, cls].cpu())
    return torch.cat(ps)


def curves(model, x, sal, cls, base):
    """returns deletion and insertion probability curves (STEPS,) for one saliency map"""
    order = torch.argsort(sal.flatten() + 1e-9 * torch.rand(N), descending=True)
    rank = torch.empty(N, dtype=torch.long); rank[order] = torch.arange(N)
    masks = (rank[None, :] < (fr * N).round().long()[:, None]).reshape(STEPS, 1, 224, 224).float()
    dele = x[None] * (1 - masks) + base[None] * masks          # remove the most salient pixels first
    ins = base[None] * (1 - masks) + x[None] * masks           # reveal the most salient pixels first
    p = probs_of(model, torch.cat([dele, ins]), cls)
    return p[:STEPS].numpy(), p[STEPS:].numpy()


def auc(c): return float(np.trapz(c, np.linspace(0, 1, len(c))))


for m in MODELS:
    model = timm.create_model(m, pretrained=False, num_classes=4)
    model.load_state_dict(torch.load(f"/w/jetson_pack_v3/{m}.pth", map_location="cpu")); model.eval().to(dev)
    z = np.load(f"/w/runs_v3/{m}/seed42/gradcam_test.npz"); cams = z["cams"].astype(np.float32); pred = z["pred"]
    g = torch.Generator().manual_seed(0); torch.manual_seed(0)
    dc, ic, dr, ir, corner = [], [], [], [], []
    for i in range(len(X)):
        x = X[i]; base = gaussian_blur(x[None], 51, 15.0)[0]; cls = int(pred[i])
        d1, i1 = curves(model, x, torch.from_numpy(cams[i]), cls, base)
        rnd = F.interpolate(torch.rand(1, 1, 7, 7), size=(224, 224), mode="bilinear", align_corners=False)[0, 0]  # random map at the resolution of Grad-CAM
        d2, i2 = curves(model, x, rnd, cls, base)
        dc.append(auc(d1)); ic.append(auc(i1)); dr.append(auc(d2)); ir.append(auc(i2))
        corner.append(float(cams[i][201:, 157:].sum() / (cams[i].sum() + 1e-9)))
    dc, ic, dr, ir, corner = map(np.array, (dc, ic, dr, ir, corner))
    # blanking experiments: replace the region with the mean colour of the image
    def blank(rows, cols):
        Z = X.clone()
        for i in range(len(Z)): Z[i][:, rows, cols] = Z[i].mean((1, 2), keepdim=True)
        with torch.no_grad(): return torch.cat([model(Z[j:j + 50].to(dev)).argmax(1).cpu() for j in range(0, len(Z), 50)]).numpy()
    sb = blank(slice(201, 224), slice(157, 224)); ctl = blank(slice(201, 224), slice(0, 67))
    def diff(a): return dict(acc=float((a == y).mean()), flips=int((a != pred).sum()))
    def se(a): return float(a.std(ddof=1) / np.sqrt(len(a)))
    out[m] = dict(
        deletion_auc_cam=float(dc.mean()), deletion_auc_random=float(dr.mean()), deletion_diff=float((dc - dr).mean()), deletion_diff_se=se(dc - dr),
        deletion_cam_better=float((dc < dr).mean()),
        insertion_auc_cam=float(ic.mean()), insertion_auc_random=float(ir.mean()), insertion_diff=float((ic - ir).mean()), insertion_diff_se=se(ic - ir),
        insertion_cam_better=float((ic > ir).mean()),
        corner_share_mean=float(corner.mean()), corner_share_median=float(np.median(corner)), corner_area=(23 * 67) / N,
        corner_share_over_2x_area=float((corner > 2 * (23 * 67) / N).mean()),
        scalebar_masked=diff(sb), control_masked=diff(ctl), acc_original=float((pred == y).mean()))
    print(m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[m].items()}, flush=True)
json.dump(out, open("/w/gradcam_quant_v3.json", "w"), indent=1)
