"""MNRAS MN-26-3658-P revision 1, reviewer Major comment 1.

Alignment tests that account for the position of the observer:
  a) sky sectors of Weidmann & Diaz (2008) and the two hemispheres b > 0 and b < 0, Rayleigh test of the doubled
     angles plus V tests parallel and perpendicular to the plane, Holm correction over the family;
  b) three dimensional orientation models projected from the Sun (fixed directions, a scan over all fixed
     directions, Galactocentric azimuthal, spiral and radial directions) and a model free test of local coherence;
  c) injections of three dimensional alignments projected from the Sun, with the visibility selection of bipolars,
     giving upper limits as a function of the alignment model;
  d) the projection example of the reviewer (axis tilted 40 deg out of the plane).
Output: data/projection_alignment.json
"""
import json, os, pathlib, zlib
import numpy as np, pandas as pd
from scipy import stats

CUT = float(os.environ.get('CUT', '2'))
NS = int(os.environ.get('NS', '400'))
ROOT = pathlib.Path(__file__).resolve().parents[1]
D = ROOT / 'data'
R0 = 8.2
wrap = lambda a: (a + 90) % 180 - 90
out = {}

x = pd.read_csv(D / 'pa_final.csv')
cv = pd.read_csv(D / 'pa_cnn_cv.csv')
mres = (cv.mainClass == 'B') & (cv.MajDiam >= CUT) & (cv.cnn_R >= 0.8) & (cv.survey != 'SHS')
err = wrap(cv[mres].cnn_pa - cv[mres].EPA).dropna().values
base = (x.MajDiam >= CUT) & (x.R_tta >= 0.8) & (x.survey != 'SHS')
samples = {'B': x[base & (x.mainClass == 'B') & ~x.bulge_sky].reset_index(drop=True),
           'E': x[base & (x.mainClass == 'E') & (x.q_mask < 0.85) & ~x.bulge_sky].reset_index(drop=True)}


def rayleigh_p(pa):
    n = len(pa); R = np.abs(np.mean(np.exp(2j * np.radians(pa))))
    return float(min(1.0, np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - (n * R) ** 2)) - (1 + 2 * n))))


def circ(pa):
    pa = np.asarray(pa, float); n = len(pa)
    z = np.mean(np.exp(2j * np.radians(pa))); R = float(np.abs(z))
    V90 = float(np.mean(np.cos(np.radians(2 * pa) - np.pi)))
    return dict(n=n, R=R, mean=float(np.degrees(np.angle(z)) / 2 % 180), rayleigh_p=rayleigh_p(pa),
                V90=V90, V90_p_parallel=float(stats.norm.sf(V90 * np.sqrt(2 * n))),
                V90_p_perpendicular=float(stats.norm.cdf(V90 * np.sqrt(2 * n))))


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def geometry(s):
    l = np.radians(s.Glon.values); b = np.radians(s.Glat.values)
    u = np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], 1)
    nh = np.stack([-np.sin(b) * np.cos(l), -np.sin(b) * np.sin(l), np.cos(b)], 1)
    eh = np.stack([-np.sin(l), np.cos(l), np.zeros_like(l)], 1)
    return u, nh, eh


def project(ax, nh, eh):
    """GPA (deg, from Galactic north towards increasing l) of 3D axes ax (..., 3) at positions with unit vectors nh, eh."""
    return np.degrees(np.arctan2(np.sum(ax * eh, -1), np.sum(ax * nh, -1))) % 180


def hemisphere_grid(n=800):
    k = np.arange(n) + 0.5; z = k / n; ph = np.pi * (1 + 5 ** 0.5) * k
    r = np.sqrt(1 - z ** 2)
    return np.stack([r * np.cos(ph), r * np.sin(ph), z], 1)


def galacto(dist, u):
    P = np.array([-R0, 0, 0]) + dist[:, None] * u
    ph = np.stack([-P[:, 1], P[:, 0], np.zeros(len(P))], 1); ph /= np.linalg.norm(ph, axis=1, keepdims=True)
    rh = np.stack([P[:, 0], P[:, 1], np.zeros(len(P))], 1); rh /= np.linalg.norm(rh, axis=1, keepdims=True)
    return P, ph, rh


def sectors(s):
    l = s.Glon.values; lw = (l + 180) % 360 - 180; b = s.Glat.values
    return {'I (|l| < 30)': np.abs(lw) < 30, 'II (60 < l < 120)': (l >= 60) & (l < 120),
            'III (150 < l < 210)': (l >= 150) & (l < 210), 'IV (240 < l < 300)': (l >= 240) & (l < 300),
            'b > 0': b > 0, 'b < 0': b < 0}


def analyses():
    global out
    # ---------------- a) sectors and hemispheres ----------------
    for cl, s in samples.items():
        sec = sectors(s); rows = {}; fam = []
        for name, m in sec.items():
            r = circ(s.gpa.values[m]); rows[name] = r
            if r['n'] >= 5:
                fam += [(name, 'rayleigh_p', r['rayleigh_p']), (name, 'V90_p_parallel', r['V90_p_parallel']),
                        (name, 'V90_p_perpendicular', r['V90_p_perpendicular'])]
        # mirrored combinations of opposite sectors (Weidmann & Diaz 2008, GPA -> 180 - GPA)
        for name, a, c in (('I + mirrored III', 'I (|l| < 30)', 'III (150 < l < 210)'),
                           ('II + mirrored IV', 'II (60 < l < 120)', 'IV (240 < l < 300)')):
            pa = np.concatenate([s.gpa.values[sec[a]], 180 - s.gpa.values[sec[c]]]); r = circ(pa); rows[name] = r
            fam.append((name, 'rayleigh_p', r['rayleigh_p']))
        adj = holm([f[2] for f in fam])
        for (name, key, p), a in zip(fam, adj):
            rows[name][key + '_holm'] = float(a)
        out[f'sectors_{cl}'] = dict(rows=rows, n_tests=len(fam), min_p=float(min(f[2] for f in fam)),
                                   min_p_holm=float(adj.min()))

    # Weidmann & Diaz region I with the bulge box included, compared with their excess near GPA 100 deg
    reg1 = x[base & (x.mainClass == 'B') & (((x.Glon + 180) % 360 - 180).abs() < 30) & (x.Glat.abs() < 20)]
    pa = reg1.gpa.values; n = len(pa); V100 = float(np.mean(np.cos(np.radians(2 * pa) - np.radians(200))))
    out['region_I_with_bulge_B'] = dict(**circ(pa), V100=V100, V100_p=float(stats.norm.sf(V100 * np.sqrt(2 * n))),
                                        frac_80_120=float(np.mean((pa > 80) & (pa < 120))))

    # ---------------- b) three dimensional models ----------------
    grid = hemisphere_grid()
    rng0 = np.random.default_rng(55)
    for cl, s in samples.items():
        u, nh, eh = geometry(s); pa = s.gpa.values; n = len(pa)
        Pgrid = project(grid[:, None, :], nh[None], eh[None])  # (ndir, n)
        Vfix = lambda p: np.mean(np.cos(np.radians(2 * (p[None, :] - Pgrid))), 1)
        Vobs = Vfix(pa); iobs = int(np.argmax(Vobs))
        null = np.array([Vfix(rng0.uniform(0, 180, n)).max() for _ in range(3000)])
        res = dict(scan=dict(V_max=float(Vobs[iobs]), direction_lb=[float(np.degrees(np.arctan2(grid[iobs, 1], grid[iobs, 0])) % 360),
                                                                     float(np.degrees(np.arcsin(grid[iobs, 2])))],
                             p_look_elsewhere=float(np.mean(null >= Vobs[iobs])), n_directions=len(grid),
                             V_max_null_95=float(np.quantile(null, 0.95))))
        fixed = {'Galactic pole (z)': [0, 0, 1.0], 'towards the Galactic centre (x)': [1.0, 0, 0],
                 'direction of rotation (y)': [0, 1.0, 0]}
        for name, v in fixed.items():
            pred = project(np.array(v), nh, eh); V = float(np.mean(np.cos(np.radians(2 * (pa - pred)))))
            res[name] = dict(n=n, V=V, p_parallel=float(stats.norm.sf(V * np.sqrt(2 * n))), p_perpendicular=float(stats.norm.cdf(V * np.sqrt(2 * n))))
        known = np.isfinite(s.rgeo_kpc.values); dk = s.rgeo_kpc.values[known]
        P3, ph, rh = galacto(dk, u[known])
        pit = np.radians(11)
        for name, v in (('Galactocentric azimuthal', ph), ('spiral field, pitch 11 deg', np.cos(pit) * ph + np.sin(pit) * rh),
                        ('Galactocentric radial', rh)):
            pred = project(v, nh[known], eh[known]); m = known.sum()
            V = float(np.mean(np.cos(np.radians(2 * (pa[known] - pred)))))
            res[name] = dict(n=int(m), V=V, p_parallel=float(stats.norm.sf(V * np.sqrt(2 * m))), p_perpendicular=float(stats.norm.cdf(V * np.sqrt(2 * m))))
        # model free local coherence: pairs close on the sky or in space, permutation null
        lr, br = np.radians(s.Glon.values), np.radians(s.Glat.values)
        cossep = np.clip(u @ u.T, -1, 1); sep = np.degrees(np.arccos(cossep))
        iu = np.triu_indices(n, 1)
        pairs = {}
        for th in (2.0, 5.0, 10.0):
            m = sep[iu] < th; pairs[f'sky separation < {th:g} deg'] = (iu[0][m], iu[1][m])
        Pk = P3 if True else None
        idx = np.flatnonzero(known); d3 = np.linalg.norm(P3[:, None] - P3[None], axis=-1); iuk = np.triu_indices(len(idx), 1)
        for r3 in (0.5, 1.0, 2.0):
            m = d3[iuk] < r3; pairs[f'3D separation < {r3:g} kpc'] = (idx[iuk[0][m]], idx[iuk[1][m]])
        perm = np.array([rng0.permutation(n) for _ in range(5000)])
        loc = {}
        for name, (i, j) in pairs.items():
            C = float(np.mean(np.cos(np.radians(2 * (pa[i] - pa[j])))))
            Cn = np.mean(np.cos(np.radians(2 * (pa[perm][:, i] - pa[perm][:, j]))), 1)
            loc[name] = dict(n_pairs=int(len(i)), C=C, p=float(np.mean(Cn >= C)))
        res['local_coherence'] = loc
        fam = [res['scan']['p_look_elsewhere']] + [res[k][q] for k in list(fixed) + ['Galactocentric azimuthal', 'spiral field, pitch 11 deg', 'Galactocentric radial'] for q in ('p_parallel', 'p_perpendicular')] + [v['p'] for v in loc.values()]
        res['family'] = dict(n_tests=len(fam), min_p=float(min(fam)), min_p_holm=float(holm(fam).min()))
        out[f'models_{cl}'] = res

    # ---------------- d) projection example of the reviewer ----------------
    u, nh, eh = geometry(samples['B']); s = samples['B']
    ex = {}
    for tilt in (0, 20, 40, 60):
        Rs, means = [], []
        for az in np.arange(0, 180, 5):
            t, a = np.radians(tilt), np.radians(az)
            p = project(np.array([np.cos(t) * np.cos(a), np.cos(t) * np.sin(a), np.sin(t)]), nh, eh)
            z = np.mean(np.exp(2j * np.radians(p))); Rs.append(abs(z)); means.append(np.degrees(np.angle(z)) / 2 % 180)
        ex[f'tilt {tilt}'] = dict(R_min=float(min(Rs)), R_median=float(np.median(Rs)), R_max=float(max(Rs)),
                                  mean_at_Rmin=float(means[int(np.argmin(Rs))]))
    out['projection_example_fully_aligned_no_errors'] = ex



s = samples["B"]
grid = hemisphere_grid()
# ---------------- c) injections projected from the Sun ----------------
uB, nhB, ehB = geometry(s); nB = len(s)
PgridB = project(grid[:, None, :], nhB[None], ehB[None])
cosPg, sinPg = np.cos(np.radians(2 * PgridB)), np.sin(np.radians(2 * PgridB))
knownB = np.isfinite(s.rgeo_kpc.values); logd = np.log(s.rgeo_kpc.values[knownB])
secB = sectors(s); secm = [m for m in secB.values()]
skyp = pairs_B = None


def stats_of(pa, Pfix=None):
    th = np.radians(2 * pa); c, sn = np.cos(th), np.sin(th)
    R = np.hypot(c.mean(), sn.mean()); V90 = -c.mean()
    Vscan = (cosPg @ c + sinPg @ sn).max() / len(pa)
    zsec = max(len(m.nonzero()[0]) * (np.hypot(c[m].mean(), sn[m].mean())) ** 2 for m in secm)
    return np.array([R, V90, -V90, Vscan, zsec])


obsB = stats_of(s.gpa.values)
sky5 = np.triu_indices(nB, 1); sep5 = np.degrees(np.arccos(np.clip(uB @ uB.T, -1, 1)))[sky5] < 5
pi5, pj5 = sky5[0][sep5], sky5[1][sep5]
Cobs5 = np.mean(np.cos(np.radians(2 * (s.gpa.values[pi5] - s.gpa.values[pj5]))))


def fisher(mu, kappa, rng):
    k = len(mu); xi = rng.random(k); w = 1 + np.log(xi + (1 - xi) * np.exp(-2 * kappa)) / kappa
    ph = rng.uniform(0, 2 * np.pi, k); sq = np.sqrt(np.clip(1 - w ** 2, 0, None))
    t1 = np.where((np.abs(mu[:, 0]) < 0.9)[:, None], np.cross(mu, [1, 0, 0]), np.cross(mu, [0, 1, 0]))
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True); t2 = np.cross(mu, t1)
    return w[:, None] * mu + sq[:, None] * (np.cos(ph)[:, None] * t1 + np.sin(ph)[:, None] * t2)


def realisation(model, kappa, f, cut, rng):
    dist = np.where(knownB, s.rgeo_kpc.values, np.exp(rng.choice(logd, nB)))
    P, ph, rh = galacto(dist, uB)
    if model.startswith('fixed'):
        tilt = np.radians(float(model.split()[1])); az = rng.uniform(0, 2 * np.pi)
        mu = np.tile([np.cos(tilt) * np.cos(az), np.cos(tilt) * np.sin(az), np.sin(tilt)], (nB, 1))
    elif model == 'spiral field':
        mu = np.cos(np.radians(11)) * ph + np.sin(np.radians(11)) * rh
    elif model == 'radial':
        mu = rh
    elif model.startswith('domains'):
        L = float(model.split()[1]); cell = np.floor(P / L).astype(int)
        keys, inv = np.unique(cell, axis=0, return_inverse=True)
        dirs = rng.normal(size=(len(keys), 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True); mu = dirs[inv.ravel()]
    pa = np.full(nB, np.nan); alv = np.zeros(nB, bool); todo = np.ones(nB, bool); cosc = np.cos(np.radians(cut))
    while todo.any():
        k = np.flatnonzero(todo); al = rng.random(len(k)) < f
        iso = rng.normal(size=(len(k), 3)); iso /= np.linalg.norm(iso, axis=1, keepdims=True)
        ax = np.where(al[:, None], fisher(mu[k], kappa, rng), iso)
        vis = np.abs(np.sum(ax * uB[k], 1)) < cosc
        kk = k[vis]; pa[kk] = project(ax[vis], nhB[kk], ehB[kk]); alv[kk] = al[vis]; todo[kk] = False
    return pa, alv.mean()


def crossing(fg, P, level=0.05):
    i = np.flatnonzero(P < level)
    if not len(i):
        return None
    j = i[0]
    return float(fg[0]) if j == 0 else float(fg[j - 1] + (P[j - 1] - level) * (fg[j] - fg[j - 1]) / (P[j - 1] - P[j]))


FG = np.round(np.arange(0, 0.801, 0.025), 3)
NAMES = ['pooled Rayleigh', 'V test parallel to the plane', 'V test perpendicular to the plane',
         'scan over fixed directions', 'largest sector Rayleigh', 'sky pairs within 5 deg']


def run(cfg):
    model, kappa, cut = cfg
    rng = np.random.default_rng(zlib.crc32(f'{model}{kappa}{cut}'.encode()))
    P, FV = [], []
    for f in FG:
        T, fv = [], []
        for _ in range(NS):
            pa, fa = realisation(model, kappa, f, cut, rng); pa = pa + rng.choice(err, nB); fv.append(fa)
            C5 = np.mean(np.cos(np.radians(2 * (pa[pi5] - pa[pj5]))))
            T.append(np.append(stats_of(pa), C5))
        T = np.array(T); obs = np.append(obsB, Cobs5)
        P.append(np.mean(T <= obs, 0)); FV.append(float(np.mean(fv)))
    P = np.array(P)
    res = {nm: crossing(FG, P[:, i]) for i, nm in enumerate(NAMES)}
    vis = {nm: (None if c is None else float(np.interp(c, FG, FV))) for nm, c in res.items()}
    print(model, kappa, cut, {k: (None if v is None else round(v, 3)) for k, v in vis.items()}, flush=True)
    return f'{model} | kappa {kappa:g} | cut {cut}', dict(f95=res, f95_visible=vis, f_visible=FV, P=P.tolist())


if __name__ == '__main__':
    from multiprocessing import Pool
    analyses()
    print(json.dumps({k: v for k, v in out.items()}, indent=1, default=str)[:6000], flush=True)
    models = ['fixed 0', 'fixed 20', 'fixed 40', 'fixed 60', 'fixed 90', 'spiral field', 'radial',
              'domains 0.5', 'domains 1', 'domains 2']
    cfgs = [(m, 20.0, 45) for m in models] + [(m, 5.0, 45) for m in ('fixed 0', 'fixed 40', 'fixed 90')] \
        + [(m, 20.0, c) for m in ('fixed 0', 'fixed 40') for c in (30, 60)]
    with Pool(6) as p:
        inj = dict(p.map(run, cfgs))
    inj['meta'] = dict(n_samples=NS, f_grid=FG.tolist(), tests=NAMES,
                       note='f95 = intrinsic aligned fraction above which a statistic as small as observed occurs in less than 5 per cent of realisations; cut = minimum angle between axis and line of sight for a bipolar to be recognised; kappa = Fisher concentration of the aligned axes; fixed t = common direction tilted t deg from the plane with random azimuth')
    out['injections_B'] = inj
    out['meta'] = dict(cut_arcsec=CUT, n_B=len(samples['B']), n_E=len(samples['E']), n_err=len(err), R0_kpc=R0)
    json.dump(out, open(D / 'projection_alignment.json', 'w'), indent=1)
    print('written')
