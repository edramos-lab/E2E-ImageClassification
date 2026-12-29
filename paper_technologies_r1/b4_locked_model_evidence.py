"""B4. What the eight locked models (seed 42) use on the 325 test images. Nothing is trained or selected.

Gate: the predictions must match the archived test_predictions.csv.
(1) Non-cellular regions. The cell mask (cellmask.py) splits every image into leukocytes and the rest (red cells, plasma, glass, scale bar).
    cells_grey      everything outside the cells set to one grey level (235), equal for all images: no stain tint, no red cells, no scale bar
    cells_tint      everything outside the cells set to the median background colour of the same image: tint kept, structure removed
    wrongmask_grey  control for cells_grey: the mask of another test image, so a similar area is kept, but not the cells
    background      cells replaced by the median background colour of the same image
    swap_same/other the cells of the image on the background of a random image of the same / of another class (3 donors per image)
    stain_same/other LAB mean and SD of the image matched to a random image of the same / of another class (3 donors per image)
    grayscale       colour removed
    For the *_other conditions the share of predictions that follow the donor's class is reported.
(2) Grad-CAM: share of the map's energy inside the cells against the share of the area that is cells.
(3) Deletion and insertion against random maps drawn on the native grid of each Grad-CAM map (--faith models only).

Usage: python b4_locked_model_evidence.py --x224 x224.npy --index image_index.csv --runs <runs> --ckpt <folder> --out <dir> [--models ...] [--faith ...]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2, numpy as np, pandas as pd, timm, torch, torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur
from cellmask import cell_mask

ALL = ['efficientvit_b0', 'efficientnet_b0', 'swin_tiny_patch4_window7_224', 'xception41', 'convnextv2_tiny', 'inception_v4', 'nextvit_base', 'deit3_base_patch16_224']
CAM = {'efficientnet_b0': lambda m: m.blocks[-1], 'efficientvit_b0': lambda m: m.stages[-1], 'xception41': lambda m: m.blocks[-1], 'convnextv2_tiny': lambda m: m.stages[-1],
       'swin_tiny_patch4_window7_224': lambda m: m.layers[-1], 'inception_v4': lambda m: m.features[-1], 'nextvit_base': lambda m: m.stages[-1], 'deit3_base_patch16_224': lambda m: m.blocks[-1].norm1}
ap = argparse.ArgumentParser()
for x in ('x224', 'index', 'runs', 'ckpt', 'out'): ap.add_argument('--' + x, required=True)
ap.add_argument('--models', nargs='*', default=ALL); ap.add_argument('--faith', nargs='*', default=[]); ap.add_argument('--no_masks', action='store_true'); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
P0 = {m: pd.read_csv(f'{a.runs}/{m}/seed42/test_predictions.csv') for m in a.models}; files = P0[a.models[0]].file.tolist(); y = P0[a.models[0]].true.to_numpy()
pos = {f: i for i, f in enumerate(pd.read_csv(a.index).file)}; X = np.load(a.x224, mmap_mode='r')[[pos[f] for f in files]]; n = len(X)
M = np.stack([cell_mask(x) for x in X]).astype(bool); Mk = M[..., None]
med = np.stack([np.median(x[~m], axis=0) if (~m).any() else np.array([235] * 3) for x, m in zip(X, M)]).astype(np.uint8)[:, None, None]
BG = np.where(Mk, med, X).astype(np.uint8); rng = np.random.default_rng(0)
lab = np.stack([cv2.cvtColor(x.astype(np.float32) / 255, cv2.COLOR_RGB2LAB) for x in X]); mu, sd = lab.mean((1, 2), keepdims=True), lab.std((1, 2), keepdims=True) + 1e-3


def donors(same):
    return np.stack([[rng.choice([j for j in np.where((y == y[i]) if same else (y != y[i]))[0] if j != i]) for i in range(n)] for _ in range(3)])


def restain(d):
    z = (lab - mu) / sd * sd[d] + mu[d]; return np.stack([np.clip(cv2.cvtColor(v.astype(np.float32), cv2.COLOR_LAB2RGB) * 255, 0, 255).round().astype(np.uint8) for v in z])


ds, do = donors(True), donors(False); wm = donors(False)
u8 = lambda v: v.astype(np.uint8)
C = {'full': (1, lambda k: X), 'cells_grey': (1, lambda k: u8(np.where(Mk, X, 235))), 'cells_tint': (1, lambda k: u8(np.where(Mk, X, med))), 'background': (1, lambda k: BG),
     'grayscale': (1, lambda k: np.repeat(np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in X])[..., None], 3, 3)), 'wrongmask_grey': (3, lambda k: u8(np.where(Mk[wm[k]], X, 235))),
     'swap_same': (3, lambda k: u8(np.where(Mk, X, BG[ds[k]]))), 'swap_other': (3, lambda k: u8(np.where(Mk, X, BG[do[k]]))), 'stain_same': (3, lambda k: restain(ds[k])), 'stain_other': (3, lambda k: restain(do[k]))}      # built one at a time
if a.no_masks: C = {'full': C['full']}
print(f'test images {n}; cells cover {100 * M.mean():.1f}% of the pixels (by class {[round(100 * float(M[y == c].mean()), 1) for c in range(4)]}); device {dev}', flush=True)


def T(u): return torch.from_numpy(np.ascontiguousarray(u)).permute(0, 3, 1, 2).float().div(255)


@torch.no_grad()
def probs(net, t, bs=64): return torch.cat([F.softmax(net(t[i:i + bs].to(dev)), 1).float().cpu() for i in range(0, len(t), bs)]).numpy()


def nchw(f):
    if f.dim() == 3:
        k = f.shape[1]; h = int(round(k ** .5))
        if h * h != k: f = f[:, 1:]; h = int(round((k - 1) ** .5))
        return f.transpose(1, 2).reshape(f.shape[0], f.shape[2], h, h)
    return f.permute(0, 3, 1, 2) if f.shape[1] == f.shape[2] and f.shape[3] != f.shape[1] else f


def gradcam(net, name, t):
    st = {}; h = CAM[name](net).register_forward_hook(lambda m, i, o: st.__setitem__('f', o)); raw = []
    for i in range(0, len(t), 16):
        v = t[i:i + 16].to(dev).requires_grad_(True); o = net(v); g = torch.autograd.grad(o.gather(1, o.argmax(1, keepdim=True)).sum(), st['f'])[0]
        f, g = nchw(st['f'].detach()), nchw(g); raw.append(torch.relu((g.mean((2, 3), keepdim=True) * f).sum(1)).cpu())
    h.remove(); raw = torch.cat(raw).numpy(); return raw.shape[1:], np.stack([cv2.resize((c / (c.max() + 1e-6)).astype(np.float32), (224, 224)) for c in raw])


def faith(net, t, cams, pred, grid, steps=21):
    """deletion / insertion AUC of Grad-CAM and of one random map on the same grid, as gradcam_quant.py (blurred baseline, 21 steps)"""
    N = 224 * 224; fr = (torch.linspace(0, 1, steps) * N).round().long(); torch.manual_seed(0); r = {k: [] for k in ('dc', 'ic', 'dr', 'ir')}
    for i in range(len(t)):
        x = t[i]; base = gaussian_blur(x[None], 51, 15.0)[0]; batch = []
        rnd = F.interpolate(torch.rand(1, 1, *grid), size=(224, 224), mode='bilinear', align_corners=False)[0, 0]
        for s in (torch.from_numpy(cams[i]), rnd):
            o = torch.argsort(s.flatten() + 1e-9 * torch.rand(N), descending=True); rank = torch.empty(N, dtype=torch.long); rank[o] = torch.arange(N)
            m = (rank[None] < fr[:, None]).reshape(steps, 1, 224, 224).float(); batch += [x[None] * (1 - m) + base[None] * m, base[None] * (1 - m) + x[None] * m]
        p = probs(net, torch.cat(batch), 84)[:, pred[i]].reshape(4, steps); auc = np.trapezoid(p, np.linspace(0, 1, steps), axis=1) if hasattr(np, 'trapezoid') else np.trapz(p, np.linspace(0, 1, steps), axis=1)
        for k, v in zip(('dc', 'ic', 'dr', 'ir'), auc): r[k].append(float(v))
    q = {k: np.array(v) for k, v in r.items()}; se = lambda d: float(d.std(ddof=1) / np.sqrt(len(d)))
    return dict(grid=list(grid), deletion_cam=float(q['dc'].mean()), deletion_random=float(q['dr'].mean()), deletion_diff=float((q['dc'] - q['dr']).mean()), deletion_se=se(q['dc'] - q['dr']),
                insertion_cam=float(q['ic'].mean()), insertion_random=float(q['ir'].mean()), insertion_diff=float((q['ic'] - q['ir']).mean()), insertion_se=se(q['ic'] - q['ir']))


rows = []
for name in a.models:
    dev = 'mps' if torch.backends.mps.is_available() and not name.startswith('efficientvit') else 'cpu'      # timm's EfficientViT calls an autocast that torch 2.4 lacks on mps
    t0 = time.time(); net = timm.create_model(name, pretrained=False, num_classes=4); net.load_state_dict(torch.load(f'{a.ckpt}/{name}/seed42/best.pt', map_location='cpu', weights_only=True)); net.eval().to(dev)
    out = dict(model=name); p = probs(net, T(X)); pred = p.argmax(1); ref = P0[name]; out['gate_argmax_equal'] = int((pred == ref.pred).sum()); out['gate_max_prob_diff'] = float(np.abs(p - ref.iloc[:, 3:7].to_numpy()).max())
    print(f"{name}: gate {out['gate_argmax_equal']}/{n} predictions equal, largest probability difference {out['gate_max_prob_diff']:.4f}", flush=True)
    for c, (draws, make) in C.items():
        dn = {'swap_same': ds, 'swap_other': do, 'stain_same': ds, 'stain_other': do, 'wrongmask_grey': wm}.get(c)
        for k in range(draws):
            q = pred if c == 'full' else probs(net, T(make(k))).argmax(1); rows += [dict(model=name, condition=c, draw=k, file=files[i], true=int(y[i]), pred=int(q[i]), donor_class=int(y[dn[k][i]]) if dn is not None else -1) for i in range(n)]
    grid, cams = gradcam(net, name, T(X)); e = np.array([c[m].sum() / (c.sum() + 1e-9) for c, m in zip(cams, M)]); ar = M.mean((1, 2)); v = cams.sum((1, 2)) > 0
    out.update(cam_grid=list(grid), cam_energy_in_cells=float(e[v].mean()), cell_area=float(ar[v].mean()), cam_enrichment=float(e[v].mean() / ar[v].mean()), images_enriched=float((e[v] > ar[v]).mean()), cam_peak_in_cells=float(np.mean([m.flat[c.argmax()] for c, m, k in zip(cams, M, v) if k])), empty_maps=int((~v).sum()))
    if name in a.faith: out['faithfulness'] = faith(net, T(X), cams, pred, grid)
    out['seconds'] = round(time.time() - t0, 1); json.dump(out, open(f'{a.out}/{name}.json', 'w'), indent=1); print('  ', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items() if k != 'model'}, flush=True); del net
R = pd.DataFrame(rows); f = f"{a.out}/predictions_{'_'.join(m.split('_')[0] for m in a.models)}{'_faith' if a.no_masks else ''}.csv"
if not a.no_masks:
    R.to_csv(f, index=False); R['ok'] = 100 * (R.pred == R.true); R['donor'] = 100 * (R.pred == R.donor_class); print(R.pivot_table(index='model', columns='condition', values='ok').round(1).to_string())
    print('follows the donor class (%):'); print(R[R.condition.isin(['swap_other', 'stain_other'])].pivot_table(index='model', columns='condition', values='donor').round(1).to_string())
