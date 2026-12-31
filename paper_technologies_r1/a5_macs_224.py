"""A5. Multiply-accumulate operations (MACs) of the eight architectures, the compute term of NetScore.

One forward pass at 224 x 224 px with the four-class head, as in the article. Counted: every convolution and every matrix product that is executed (linear layers and attention).
Not counted: normalization, activations, pooling, and element-wise operations. No weights are needed.
Check: the number of parameters must be the one of the article. The count at the native input size is there to compare it with the values that timm publishes.
This analysis was not planned: it was added on 30 December 2026, after the results of the revision were known.

Usage: python a5_macs_224.py --methods selection_methods.csv --out <dir>      (PyTorch and timm; selection_methods.csv is written by a3)
"""
import argparse, os, warnings
warnings.filterwarnings('ignore'); os.environ['TIMM_FUSED_ATTN'] = '0'      # attention as explicit matrix products
import csv
import torch, timm
from torch.utils._python_dispatch import TorchDispatchMode

NAME = {'efficientvit_b0': 'EfficientViT-B0', 'efficientnet_b0': 'EfficientNet-B0', 'convnextv2_tiny': 'ConvNeXt V2-Tiny', 'xception41': 'Xception41',
        'swin_tiny_patch4_window7_224': 'Swin-Tiny', 'nextvit_base': 'NextViT-Base', 'inception_v4': 'Inception-v4', 'deit3_base_patch16_224': 'DeiT-III-Base/16'}
NATIVE = {'xception41': 299, 'inception_v4': 299}       # 224 for the others


class Count(TorchDispatchMode):
    def __init__(self): super().__init__(); self.n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        r = func(*args, **(kwargs or {})); op = func._schema.name.split('::')[-1]
        if 'conv' in op: w = args[1]; self.n += r.shape[0] * r.shape[1] * r.shape[2] * r.shape[3] * w.shape[1] * w.shape[2] * w.shape[3]
        elif op == 'addmm': self.n += args[1].shape[0] * args[1].shape[1] * args[2].shape[1]
        elif op == 'mm': self.n += args[0].shape[0] * args[0].shape[1] * args[1].shape[1]
        elif op == 'bmm': self.n += args[0].shape[0] * args[0].shape[1] * args[0].shape[2] * args[1].shape[2]
        else: assert op not in ('baddbmm', 'einsum', 'matmul', 'linear', 'scaled_dot_product_attention'), f'not counted: {op}'
        return r


def gmacs(net, size, dev):
    with torch.no_grad(), Count() as c: net(torch.empty(1, 3, size, size, device=dev))
    return c.n / 1e9


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--methods', required=True); ap.add_argument('--out', required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    paper = {r['name']: float(r['params_M']) for r in csv.DictReader(open(a.methods, encoding='utf-8'))}; rows = []
    for m, name in NAME.items():
        dev = 'cpu' if m == 'efficientvit_b0' else 'meta'                    # its attention asks for the type of the device, which 'meta' does not have
        net = timm.create_model(m, pretrained=False, num_classes=4).to(dev).eval(); p = sum(q.numel() for q in net.parameters()) / 1e6
        assert abs(p - paper[name]) < 6e-4, (name, p, paper[name]); size = NATIVE.get(m, 224)
        rows.append(dict(model=m, name=name, params_M=f'{p:.3f}', gmacs_224=f'{gmacs(net, 224, dev):.4f}', native_size=size, gmacs_native=f'{gmacs(net, size, dev):.4f}'))
    with open(f'{a.out}/macs_224.csv', 'w', newline='', encoding='utf-8') as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    print('torch', torch.__version__, '| timm', timm.__version__); [print(r) for r in rows]
