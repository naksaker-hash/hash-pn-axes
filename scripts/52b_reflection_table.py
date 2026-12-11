"""Revision 1, Medium comment 11: the guided reflection scan of 52_reflection_baseline.py by class for Table 1, and
how the guide by the flux weighted moment fails for waist dominated bipolars. Output: data/reflection_table.json"""
import json, pathlib, re
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]; D = ROOT / 'data'
wrap = lambda a: (np.asarray(a, float) + 90) % 180 - 90
dpa = lambda a, b: np.abs(wrap(np.asarray(a, float) - np.asarray(b, float)))
b = pd.read_csv(D / 'reflection_baseline.csv')
bp = pd.read_csv(D / 'baselines_pa.csv')[['idPNMain', 'mainClass', 'MajDiam', 'pa_eq', 'pa_flux']]
def guided(df):
    pick = np.where(dpa(df.pa_refl, df.pa_flux) <= dpa(df.pa_refl2, df.pa_flux), df.pa_refl, df.pa_refl2)
    return np.where(df.pa_flux.notna(), pick, df.pa_refl)
def summ(d): d = np.asarray(d); return dict(n=int(len(d)), median=float(np.median(d)), gt60=float(np.mean(d > 60) * 100))
out = {}
cv = pd.read_csv(D / 'pa_cnn_cv.csv')[['idPNMain', 'EPA', 'cnn_pa']].merge(bp, on='idPNMain').merge(b, on='idPNMain')
cv = cv[cv.pa_refl.notna()]
cv['dg'] = dpa(guided(cv), cv.EPA); cv['dflux'] = dpa(cv.pa_flux, cv.EPA); cv['dn'] = dpa(cv.cnn_pa, cv.EPA)
cv['dplain'] = dpa(cv.pa_refl, cv.EPA)
for cl in ['all', 'B', 'E']:
    s = cv if cl == 'all' else cv[cv.mainClass == cl]
    out[f'cv {cl}'] = summ(s.dg)
B = cv[cv.mainClass == 'B']; w = B.dflux > 45
out['B waist'] = dict(n_flux_gt45=int(w.sum()), guided_gt60_of_those=float((B[w].dg > 60).mean() * 100), guided_median_of_those=float(B[w].dg.median()),
                      network_seed0_median_of_those=float(B[w].dn.median()), guided_gt60_rest=float((B[~w].dg > 60).mean() * 100),
                      share_of_guided_gross_from_waist=float(((B.dg > 60) & w).sum() / max((B.dg > 60).sum(), 1) * 100),
                      plain_deepest_is_waist_pct=float((B.dplain > 70).mean() * 100))
m = pd.read_csv(D / 'hash_master.csv', dtype=str).drop_duplicates('idPNMain'); m['idPNMain'] = m.idPNMain.astype(int)
m['EPA'] = pd.to_numeric(m.EPA, errors='coerce'); m['png'] = 'PN G' + m.PNG; m['nkey'] = m.Name.map(lambda s: re.sub(r'[^a-z0-9]', '', str(s).lower()))
rz = pd.read_csv(ROOT / 'refs' / 'pa_tables' / 'rees_zijlstra2013_bulge.csv')
co = pd.read_csv(ROOT / 'refs' / 'pa_tables' / 'corradi1998.csv'); co['nkey'] = co.Name.map(lambda s: re.sub(r'[^a-z0-9]', '', str(s).lower()))
jr = m[['png', 'idPNMain', 'EPA']].merge(rz[['PNG', 'EPA_deg']].rename(columns={'PNG': 'png'}), on='png')
j1 = m[['nkey', 'png', 'idPNMain', 'EPA']].merge(co[['nkey', 'EPA_deg']], on='nkey')
j2 = m[['png', 'idPNMain', 'EPA']].merge(co[['PNG_approx_from_lb', 'EPA_deg']].rename(columns={'PNG_approx_from_lb': 'png'}), on='png')
jc = pd.concat([j1, j2[~j2.idPNMain.isin(j1.idPNMain)]]).drop_duplicates('idPNMain')
for name, j in [('RZ13', jr), ('Corradi98', jc)]:
    j = j[j.EPA.isna()].merge(bp, on='idPNMain').merge(b, on='idPNMain')
    j = j[(j.MajDiam >= 4) & j.pa_refl.notna()]
    j['dg'] = dpa(guided(j), j.EPA_deg)
    for cl in ['all', 'B', 'E']:
        s = j if cl == 'all' else j[j.mainClass == cl]
        out[f'{name} {cl}'] = summ(s.dg)
json.dump(out, open(D / 'reflection_table.json', 'w'), indent=1)
for k, v in out.items(): print(k, {a: round(c, 1) for a, c in v.items()})
