"""Revision 1, Major comment 3: the possible excess near GPA = 100 deg towards the Galactic centre reported by
Weidmann & Diaz (2008) in their region I (|l| < 30, |b| < 20), tested with the selected network axes.
Output: data/region1_excess.json"""
import json, pathlib
import numpy as np, pandas as pd
from scipy import stats
ROOT = pathlib.Path(__file__).resolve().parents[1]; D = ROOT / 'data'
x = pd.read_csv(D / 'pa_final.csv')
base = (x.MajDiam >= 2) & (x.R_tta >= 0.8) & (x.survey != 'SHS')
lw = (x.Glon + 180) % 360 - 180
reg = (lw.abs() < 30) & (x.Glat.abs() < 20)
B = base & (x.mainClass == 'B'); E = base & (x.mainClass == 'E') & (x.q_mask < 0.85)


def test(pa, mu=100.0):
    pa = np.asarray(pa, float); n = len(pa); th = np.radians(2 * pa)
    z = np.mean(np.exp(1j * th)); R = abs(z)
    V = float(np.mean(np.cos(th - np.radians(2 * mu))))
    k = int(np.sum(np.abs((pa - mu + 90) % 180 - 90) < 20))  # within +-20 deg of mu, uniform expectation 40/180
    return dict(n=n, R=float(R), mean=float(np.degrees(np.angle(z)) / 2 % 180),
                rayleigh_p=float(min(1, np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - (n * R) ** 2)) - (1 + 2 * n)))),
                V100=V, V100_p=float(stats.norm.sf(V * np.sqrt(2 * n))),
                n_within_20_of_100=k, expected=n * 40 / 180, binom_p=float(stats.binom.sf(k - 1, n, 40 / 180)))


out = {}
for name, m in {'B, region I': B & reg, 'B, region I, bulge box': B & reg & x.bulge_sky, 'B, region I, outside bulge box': B & reg & ~x.bulge_sky,
                'B and E, region I': (B | E) & reg, 'B and E, region I, outside bulge box': (B | E) & reg & ~x.bulge_sky}.items():
    out[name] = test(x[m].gpa)
json.dump(out, open(D / 'region1_excess.json', 'w'), indent=1)
for k, v in out.items():
    print(k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})
