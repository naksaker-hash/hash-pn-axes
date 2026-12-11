"""Revision 1, Medium comment 7: the three summary accuracies of the cross validation (seed 0, mean of the five
seed medians, median of the seed averaged errors) per class. Output: data/seed_summary.json"""
import json, pathlib
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]; D = ROOT / 'data'
wrap = lambda a: (a + 90) % 180 - 90
S = [pd.read_csv(D / 'pa_cnn_cv.csv')] + [pd.read_csv(D / f'pa_cnn_cv_s{s}.csv') for s in range(1, 5)]
ids = S[0].idPNMain.values; cls = S[0].set_index('idPNMain').mainClass
E = np.array([np.abs(wrap(s.set_index('idPNMain').loc[ids, 'cnn_pa'] - s.set_index('idPNMain').loc[ids, 'EPA'])).values for s in S])
out = {}
for c in ['all', 'B', 'E']:
    m = np.ones(len(ids), bool) if c == 'all' else (cls.loc[ids].values == c)
    med = np.median(E[:, m], 1); g = np.mean(E[:, m] > 60, 1) * 100
    out[c] = dict(n=int(m.sum()), seed0=float(med[0]), seed_medians=med.tolist(), mean_of_medians=float(med.mean()), sd=float(med.std(ddof=1)),
                  gross_mean_pct=float(g.mean()), median_of_seed_avg=float(np.median(E[:, m].mean(0))))
json.dump(out, open(D / 'seed_summary.json', 'w'), indent=1)
for k, v in out.items():
    print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items() if a != 'seed_medians'}, [round(x, 1) for x in v['seed_medians']])
