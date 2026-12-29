"""B7. The order of capture from the file names: name series and position of every image (names.csv, read by b9).

A file name has the form <prefix>_<number><suffix>, for example Snap_045.jpg, Snap_045 (2).jpg or Snap_045 - Copy.jpg; the microscope software numbers the captures. A series is one prefix with one suffix inside a
class, and the number is the position in it. In the files that share one base name with a long crop index (Sap_013 (1), Sap_013 (2), ...), the index is the position. That the numbers follow the order of capture is
supported by the content: consecutive numbers share part of their field far more often than other pairs (b9).

Usage: python b7_capture_series.py <image_index.csv> <names.csv>
"""
import re, sys
import pandas as pd


def parse(f):
    c, n = f.split('/'); n = n.rsplit('.', 1)[0]; m = re.match(r'^(.*?)_?(\d+)((?: ?\(\d+\)| - Copy(?: \(\d+\))?)*)$', n)
    if not m: return c, n, -1, ''
    p, k, s = m.group(1), int(m.group(2)), m.group(3).strip(); w = re.match(r'^\((\d+)\)$', s)
    if w and int(w.group(1)) > 9 or p.lower() in ('sap', 'snp', 'snap1'): return c, f'{p}_{k:03d} (n)', int(w.group(1)) if w else 0, ''
    return c, p, k, s


T = pd.read_csv(sys.argv[1]); P = pd.DataFrame([parse(f) for f in T.file], columns=['cls', 'prefix', 'num', 'suffix']); P['file'] = T.file; P.to_csv(sys.argv[2], index=False)
S = P.groupby(['cls', 'prefix', 'suffix']).agg(n=('num', 'size'), lo=('num', 'min'), hi=('num', 'max')).reset_index().sort_values(['cls', 'n'], ascending=[True, False]); print(len(S), 'name series'); print(S[S.n >= 5].to_string(index=False)); print('files in series of fewer than 5:', int(S[S.n < 5].n.sum()))
