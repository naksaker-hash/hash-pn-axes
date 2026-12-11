"""Revision 1, Medium comment 14: cross validation error by survey (five seeds) and the survey mix of the labelled
set, the selected catalogue and all axes. Output: data/survey_accuracy.json"""
import json, pathlib
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]; D = ROOT / 'data'
wrap = lambda a: (a + 90) % 180 - 90
S = [pd.read_csv(D / 'pa_cnn_cv.csv')] + [pd.read_csv(D / f'pa_cnn_cv_s{s}.csv') for s in range(1, 5)]
ids = S[0].idPNMain.values
E = np.array([np.abs(wrap(s.set_index('idPNMain').loc[ids, 'cnn_pa'] - s.set_index('idPNMain').loc[ids, 'EPA'])).values for s in S])
sv = pd.read_csv(D / 'pseudolabels.csv').drop_duplicates('idPNMain').set_index('idPNMain').loc[ids, 'survey'].values
cls = S[0].set_index('idPNMain').loc[ids, 'mainClass'].values
rng = np.random.default_rng(14); out = {'cv': {}}
for s_ in ['IPHAS', 'VPHAS', 'SHS']:
    m = sv == s_; med = np.median(E[:, m], 1); avg = E[:, m].mean(0)
    bs = [np.median(avg[rng.integers(0, m.sum(), m.sum())]) for _ in range(4000)]
    out['cv'][s_] = dict(n=int(m.sum()), n_B=int((cls[m] == 'B').sum()), n_E=int((cls[m] == 'E').sum()), mean_seed_median=float(med.mean()), sd=float(med.std(ddof=1)),
                         seed_avg_median=float(np.median(avg)), ci95=[float(v) for v in np.percentile(bs, [2.5, 97.5])],
                         gross_pct=float(np.mean(E[:, m] > 60) * 100))
c = pd.read_csv(D / 'catalogue_pa.csv')
mix = lambda s: {k: dict(n=int(v), pct=float(100 * v / len(s))) for k, v in s.survey.value_counts().items()}
out['mix'] = dict(labelled=mix(pd.DataFrame({'survey': sv})), selected=mix(c[c.flag_reliable == 1]), all_axes=mix(c))
json.dump(out, open(D / 'survey_accuracy.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
