"""Revision 1, Medium comment 1 and Minor comment 8 (panel title): Fig. 6 of MN-26-3658-P with the mean resultant lengths of both the visual and the
network axes of the PNe of Tan et al. (2023). Same as fig_rev6.fig_alignment otherwise.
Output: paper_mnras_ac/revision1/figures/alignment.pdf"""
import sys, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fig_rev6 as F
import matplotlib.pyplot as plt
ROOT = F.ROOT; OUT = ROOT / 'paper_mnras_ac' / 'revision1' / 'figures'
x = pd.read_csv(ROOT / 'data' / 'pa_final.csv'); tan = pd.read_csv(ROOT / 'data' / 'tan_comparison.csv')
base = (x.MajDiam >= F.CUT) & (x.R_tta >= 0.8) & (x.survey != 'SHS')
B = base & (x.mainClass == 'B'); E = base & (x.mainClass == 'E') & (x.q_mask < 0.85)
rzc = x[(x.morph_class == 'bipolar') & base]
tv = tan[tan.GPA_deg.notna()]
panels = [('Rees & Zijlstra bipolars, visual', rzc.gpa_rz, F.HAND, 90, False),
          ('Same objects, network', rzc.gpa, F.CNN, 90, False),
          ('Tan et al. short period binary sample', tv.gpa, F.CNN, 107.5, False),
          ('Bulge region, other bipolars', x[B & x.bulge_sky & x.morph_class.isna()].gpa, F.CNN, 90, True),
          ('Outside bulge region, bipolars', x[B & ~x.bulge_sky].gpa, F.CNN, 90, True),
          ('Outside bulge region, ellipticals', x[E & ~x.bulge_sky].gpa, F.CNN, 90, True)]
f, ax = plt.subplots(2, 3, figsize=(F.COL2, 4.0))
bins = np.arange(0, 181, 15)
for a, (tt, v, c, mu, showp) in zip(ax.flat, panels):
    v = np.asarray(pd.Series(v).dropna())
    n, R, pv = F._circ(v, mu)
    if tt.startswith('Tan et al.'):
        vis = np.asarray(tv.GPA_deg) % 180
        a.hist(vis, bins=bins, density=True, color=F.HAND, alpha=0.45, edgecolor='white', linewidth=1)
        a.hist(v, bins=bins, density=True, histtype='step', color=c, linewidth=1.8)
        Rv = F._circ(vis, mu)[1]
        lab = f"$n$ = {n}   $R$ = {Rv:.2f} visual, {R:.2f} network"
    else:
        a.hist(v, bins=bins, density=True, color=c, edgecolor='white', linewidth=1)
        lab = f"$n$ = {n}   $R$ = {R:.2f}"
        if showp:
            lab += f"   $p_V$ = {pv:.2g}" if pv >= 0.001 else "   $p_V$ < 0.001"
    a.axhline(1 / 180, color=F.MUTED, ls='--', lw=0.8)
    a.axvline(mu, color=F.MUTED, lw=0.6)
    a.set_xlim(0, 180); a.set_xticks([0, 45, 90, 135, 180]); a.set_yticks([])
    a.set_xlabel('GPA (deg)', fontsize=8)
    a.set_title(tt, fontsize=8, pad=14)
    a.text(0.5, 1.02, lab, transform=a.transAxes, ha='center', va='bottom', fontsize=7 if tt.startswith('Tan') else 7.5)
for a in ax[:, 0]:
    a.set_ylabel('Relative frequency', fontsize=8)
plt.tight_layout(); plt.savefig(OUT / 'alignment.pdf'); plt.savefig(OUT / 'alignment.png', dpi=130); plt.close()
print('written')
