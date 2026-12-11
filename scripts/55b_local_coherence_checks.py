"""Revision 1, Major comment 1: is the local sky coherence of the elliptical axes instrumental?
Same pair statistic (mean cos 2 dPA over pairs closer than theta on the sky, permutation null) for subsets.
Output: data/local_coherence_checks.json"""
import json, pathlib
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]; D = ROOT / 'data'
x = pd.read_csv(D / 'pa_final.csv')
base = (x.MajDiam >= 2) & (x.R_tta >= 0.8) & (x.survey != 'SHS')
rng = np.random.default_rng(551)


def coh(s, th, nperm=5000, col='gpa'):
    s = s.dropna(subset=[col]); n = len(s)
    if n < 10:
        return dict(n=n)
    l, b = np.radians(s.Glon.values), np.radians(s.Glat.values)
    u = np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], 1)
    iu = np.triu_indices(n, 1); m = np.degrees(np.arccos(np.clip((u @ u.T)[iu], -1, 1))) < th
    i, j = iu[0][m], iu[1][m]; pa = s[col].values
    if not len(i):
        return dict(n=n, n_pairs=0)
    C = np.mean(np.cos(np.radians(2 * (pa[i] - pa[j]))))
    Cn = np.array([np.mean(np.cos(np.radians(2 * (q[i] - q[j])))) for q in (pa[rng.permutation(n)] for _ in range(nperm))])
    return dict(n=n, n_pairs=int(len(i)), C=float(C), p=float((np.sum(Cn >= C) + 1) / (nperm + 1)))


E = base & (x.mainClass == 'E') & (x.q_mask < 0.85) & ~x.bulge_sky
B = base & (x.mainClass == 'B') & ~x.bulge_sky
RS = base & x.mainClass.isin(['R', 'S']) & ~x.bulge_sky
sub = {'E all': E, 'E IPHAS': E & (x.survey == 'IPHAS'), 'E VPHAS': E & (x.survey == 'VPHAS'),
       'E < 10 arcsec': E & (x.MajDiam < 10), 'E >= 10 arcsec': E & (x.MajDiam >= 10),
       'E with visual axis': E & x.EPA.notna(), 'B all': B, 'R and S selected (no axis)': RS,
       'R and S < 10 arcsec': RS & (x.MajDiam < 10), 'E and B < 6 arcsec': (E | B) & (x.MajDiam < 6)}
out = {}
for th in (5.0, 10.0):
    out[f'theta {th:g}'] = {k: coh(x[m], th) for k, m in sub.items()}
# visual axes of ellipticals (HASH EPA converted to GPA is not stored; use EPA minus local north offset via gpa - pa)
Ev = x[E & x.EPA.notna()].copy(); Ev['gpa_vis'] = (Ev.gpa - Ev.pa + Ev.EPA) % 180
out['E visual axes, theta 10'] = coh(Ev, 10.0, col='gpa_vis')
# mean resultant of position angles in the equatorial frame (instrumental axes are fixed on the detector, i.e. in RA/Dec)
for k, m in (('E all', E), ('R and S selected (no axis)', RS), ('B all', B)):
    s = x[m]; z = np.mean(np.exp(2j * np.radians(s.pa.values)))
    n = len(s); R = abs(z)
    out[f'equatorial PA {k}'] = dict(n=n, R=float(R), mean=float(np.degrees(np.angle(z)) / 2 % 180),
                                      rayleigh_p=float(min(1, np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - (n * R) ** 2)) - (1 + 2 * n)))))
json.dump(out, open(D / 'local_coherence_checks.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
