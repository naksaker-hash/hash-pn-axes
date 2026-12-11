"""Revision 1, Minor comment 4: uncertainties of the 112 deg axis of the central sources of the SHS stellar PNe
(bootstrap, as in 46_revision9.py c) and of the 122 deg H alpha elongation of the SHS field stars (from n and R of
38_revision7_analyses.py h, Monte Carlo of a von Mises distribution of doubled angles). Output: data/shs_direction_errors.json"""
import json, pathlib
import numpy as np, pandas as pd
from astropy.io import fits
from scipy.special import i0, i1
from scipy.optimize import brentq
ROOT = pathlib.Path(__file__).resolve().parents[1]; D = ROOT / 'data'
rng = np.random.default_rng(62)
wrap = lambda a: (a + 90) % 180 - 90
ax = lambda a_: (float(np.degrees(np.angle(np.mean(np.exp(2j * np.radians(a_))))) / 2 % 180), float(abs(np.mean(np.exp(2j * np.radians(a_))))))
def pa_of(c):
    n0, n1 = c.shape; gy, gx = np.mgrid[:n0, :n1]; w = c.sum()
    mx, my = (gx * c).sum() / w, (gy * c).sum() / w; dx, dy = gx - mx, gy - my
    sxx = (dx * dx * c).sum() / w; syy = (dy * dy * c).sum() / w; sxy = (dx * dy * c).sum() / w
    return (90 + 0.5 * np.degrees(np.arctan2(2 * sxy, sxx - syy))) % 180
def central(fn):
    im = np.nan_to_num(fits.getdata(D / 'cutouts' / fn).astype(float)); n = im.shape[0]
    gy, gx = np.mgrid[:n, :n] - (n - 1) / 2
    return pa_of(np.clip(im - np.median(im), 0, None) * (np.hypot(gx, gy) < n / 6))
x = pd.read_csv(D / 'pa_final.csv')
st = x[(x.mainClass == 'S') & (x.survey == 'SHS') & x.MajDiam.notna()]
cen = np.array([central(f) for f in st.file]); m0, R0 = ax(cen)
bm = np.array([m0 + wrap(ax(cen[rng.integers(0, len(cen), len(cen))])[0] - m0) for _ in range(4000)])
def vm_sd(n, R, ns=4000):
    k = brentq(lambda k: i1(k) / i0(k) - R, 1e-6, 50)
    z = rng.vonmises(0, k, (ns, n)); mu = np.degrees(np.angle(np.exp(1j * z).mean(1))) / 2
    return float(np.std(mu))
psf = json.load(open(D / 'rev7.json'))['psf_channels']['SHS']['ha']
out = dict(central=dict(n=len(cen), mean=m0, R=R0, boot_sd=float(np.std(bm)), boot68=[float(v) for v in np.percentile(bm, [16, 84])], vm_sd=vm_sd(len(cen), R0)),
           stars=dict(n=psf['n'], mean=psf['mean_pa'], R=psf['R'], vm_sd=vm_sd(psf['n'], psf['R'])))
d = abs(wrap(out['stars']['mean'] - m0)); s = np.hypot(out['central']['boot_sd'], out['stars']['vm_sd'])
out['difference'] = dict(deg=float(d), combined_sd=float(s), in_sd=float(d / s))
json.dump(out, open(D / 'shs_direction_errors.json', 'w'), indent=1); print(json.dumps(out, indent=1))
