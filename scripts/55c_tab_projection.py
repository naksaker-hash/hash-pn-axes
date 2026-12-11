"""Revision 1: LaTeX rows of the table of upper limits for three dimensional alignments (main text) and of the
sector and model tests (supplement S4), from data/projection_alignment.json. Output: paper_mnras_ac/revision1/tab_proj*.tex"""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
d = json.load(open(ROOT / 'data/projection_alignment.json'))
inj = d['injections_B']
fmt = lambda v: '$>80$' if v is None else f'{100 * v:.0f}'
rows = [('In the plane', 'fixed 0', 20, 45), ('Inclined by $20\\degr$', 'fixed 20', 20, 45), ('Inclined by $40\\degr$', 'fixed 40', 20, 45),
        ('Inclined by $60\\degr$', 'fixed 60', 20, 45), ('Galactic pole', 'fixed 90', 20, 45), ('Galactocentric radial', 'radial', 20, 45),
        ('Spiral field', 'spiral field', 20, 45), ('Domains of 0.5 kpc', 'domains 0.5', 20, 45), ('Domains of 1 kpc', 'domains 1', 20, 45),
        ('Domains of 2 kpc', 'domains 2', 20, 45), ('In the plane', 'fixed 0', 5, 45), ('Inclined by $40\\degr$', 'fixed 40', 5, 45),
        ('Galactic pole', 'fixed 90', 5, 45), ('In the plane, cut $30\\degr$', 'fixed 0', 20, 30), ('In the plane, cut $60\\degr$', 'fixed 0', 20, 60),
        ('Inclined by $40\\degr$, cut $30\\degr$', 'fixed 40', 20, 30), ('Inclined by $40\\degr$, cut $60\\degr$', 'fixed 40', 20, 60)]
L = []
for lab, m, k, c in rows:
    v = inj[f'{m} | kappa {k} | cut {c}']['f95_visible']
    V = [x for x in (v['V test parallel to the plane'], v['V test perpendicular to the plane']) if x is not None]
    L.append(f"{lab} & {k} & {fmt(v['pooled Rayleigh'])} & {fmt(min(V) if V else None)} & {fmt(v['scan over fixed directions'])} & {fmt(v['largest sector Rayleigh'])} & {fmt(v['sky pairs within 5 deg'])} \\\\")
open(ROOT / 'paper_mnras_ac/revision1/tab_proj_rows.tex', 'w').write('\n'.join(L) + '\n')
S = []
for cl in 'BE':
    for name, r in d[f'sectors_{cl}']['rows'].items():
        nm = name.replace('|l| < 30', '$|l| < 30\\degr$').replace('60 < l < 120', '$60\\degr < l < 120\\degr$').replace('150 < l < 210', '$150\\degr < l < 210\\degr$').replace('240 < l < 300', '$240\\degr < l < 300\\degr$').replace('b > 0', '$b > 0$').replace('b < 0', '$b < 0$')
        S.append(f"{cl} & {nm} & {r['n']} & {r['R']:.2f} & {r['mean']:.0f} & {r['rayleigh_p']:.2f} & {r['V90_p_parallel']:.2f} & {r['V90_p_perpendicular']:.2f} \\\\")
open(ROOT / 'paper_mnras_ac/revision1/tab_sectors_rows.tex', 'w').write('\n'.join(S) + '\n')
M = []
DEG11 = 'pitch $11\\degr$'; DEG = '$\\degr$'
for cl in 'BE':
    m = d[f'models_{cl}']
    M.append(f"{cl} & best common direction (scan) & {m['scan']['n_directions']} dir. & {m['scan']['V_max']:.3f} & {m['scan']['p_look_elsewhere']:.2f} & \\\\")
    for k in ('Galactic pole (z)', 'towards the Galactic centre (x)', 'direction of rotation (y)', 'Galactocentric azimuthal', 'spiral field, pitch 11 deg', 'Galactocentric radial'):
        r = m[k]; kk = k.replace(' (z)', '').replace(' (x)', '').replace(' (y)', '').replace('pitch 11 deg', DEG11); M.append(f"{cl} & {kk} & {r['n']} & {r['V']:.3f} & {r['p_parallel']:.2f} & {r['p_perpendicular']:.2f} \\\\")
    for k, r in m['local_coherence'].items():
        kk = k.replace('sky separation < ', 'sky $<$ ').replace('3D separation < ', 'space $<$ ').replace(' deg', DEG); M.append(f"{cl} & pairs, {kk} & {r['n_pairs']} pairs & {r['C']:.3f} & {max(r['p'], 1/5001):.4f} & \\\\")
open(ROOT / 'paper_mnras_ac/revision1/tab_models_rows.tex', 'w').write('\n'.join(M) + '\n')
print(open(ROOT / 'paper_mnras_ac/revision1/tab_proj_rows.tex').read())
