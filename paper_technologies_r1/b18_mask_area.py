"""B18. Area of the leukocyte mask by class on the 325 test images (224 x 224): 4 px margin (leukocytes kept) and 10 px margin (leukocytes removed).
Usage: python b18_mask_area.py <x224.npy> <image_index.csv> <File_S1_test_files.txt> <out.csv>"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from cellmask import cell_mask
X = np.load(sys.argv[1], mmap_mode='r'); pos = {f: i for i, f in enumerate(pd.read_csv(sys.argv[2]).file)}; F = [l.strip() for l in open(sys.argv[3]) if l.strip()]; assert len(F) == 325
D = pd.DataFrame([dict(file=f, cls=f.split('/')[0], area_4px=100 * float(cell_mask(X[pos[f]], 4).mean()), area_10px=100 * float(cell_mask(X[pos[f]], 10).mean())) for f in F]); D.round(2).to_csv(sys.argv[4], index=False)
print(D.groupby('cls')[['area_4px', 'area_10px']].median().round(1).to_string()); print('mean', D[['area_4px', 'area_10px']].mean().round(1).to_dict())
