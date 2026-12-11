"""Revision 1, Major comment 4: cross validation error by the image on which the visual label was measured
(Weidmann & Diaz 2008 sources), and size distribution of the 350 labels against the selected catalogue.
Output: data/label_sources.json, paper_mnras_ac/revision1/figures/label_sizes.pdf"""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parents[1]; D = ROOT / 'data'
wrap = lambda a: (a + 90) % 180 - 90
prov = pd.read_csv(D / 'label_provenance.csv')[['idPNMain', 'label_source']]
seeds = [pd.read_csv(D / 'pa_cnn_cv.csv')] + [pd.read_csv(D / f'pa_cnn_cv_s{s}.csv') for s in range(1, 5)]
E = []
for s in seeds:
    s = s.merge(prov, on='idPNMain', how='left'); s['err'] = np.abs(wrap(s.cnn_pa - s.EPA)); E.append(s)
base = E[0][['idPNMain', 'label_source', 'MajDiam', 'survey', 'mainClass']].copy()
base['err_mean'] = np.mean([e.set_index('idPNMain').loc[base.idPNMain, 'err'].values for e in E], 0)
out = {}
for src in ['MASH', 'DSS2', 'HST', 'CAM98', 'other', 'all']:
    m = base.label_source == src if src != 'all' else np.ones(len(base), bool)
    ids = base.idPNMain[m]
    med = [np.median(e.set_index('idPNMain').loc[ids, 'err']) for e in E]
    gross = [np.mean(e.set_index('idPNMain').loc[ids, 'err'] > 60) for e in E]
    sz = base.MajDiam[m]
    out[src] = dict(n=int(m.sum()), median_mean_of_seeds=float(np.mean(med)), median_seed_sd=float(np.std(med, ddof=1)),
                    gross_pct_mean_of_seeds=float(100 * np.mean(gross)), n_gross_seed_avg=float(np.sum(base.err_mean[m] > 60)),
                    size_median=float(sz.median()), size_q25=float(sz.quantile(.25)), size_q75=float(sz.quantile(.75)),
                    n_below_10=int((sz < 10).sum()), surveys=base.survey[m].value_counts().to_dict(),
                    n_round=int((base.mainClass[m] == 'R').sum()))
cat = pd.read_csv(D / 'catalogue_pa.csv'); cat = cat[cat.flag_reliable == 1].rename(columns={'HASH_MajDiam': 'MajDiam'})
out['catalogue'] = dict(n=len(cat), size_median=float(cat.MajDiam.median()), n_below_4=int((cat.MajDiam < 4).sum()),
                        n_below_10=int((cat.MajDiam < 10).sum()), frac_below_10=float((cat.MajDiam < 10).mean()))
out['labels_frac_below_10'] = float((base.MajDiam < 10).mean())
json.dump(out, open(D / 'label_sources.json', 'w'), indent=1)
for k, v in out.items():
    print(k, v)
fig, ax = plt.subplots(figsize=(3.4, 2.6))
bins = np.logspace(np.log10(2), np.log10(400), 30)
ax.hist(cat.MajDiam, bins, histtype='step', color='0.4', lw=1.2, label=f'Selected catalogue ({len(cat)})')
ax.hist(base.MajDiam, bins, color='tab:blue', alpha=0.6, label='Labelled set (350)')
ax.hist(base.MajDiam[base.label_source.isin(['DSS2'])], bins, histtype='step', color='tab:orange', lw=1.2, label='Labels on DSS2 (121)')
ax.hist(base.MajDiam[base.label_source.isin(['HST'])], bins, histtype='step', color='tab:red', lw=1.2, ls='--', label='Labels on HST (19)')
ax.axvline(4, color='k', lw=0.6, ls=':'); ax.axvline(10, color='k', lw=0.6, ls=':')
ax.set_xscale('log'); ax.set_xlabel('HASH major diameter (arcsec)'); ax.set_ylabel('Number of PNe')
ax.set_ylim(0, 150); ax.legend(fontsize=6, frameon=False, loc='upper left'); fig.tight_layout()
fig.savefig(ROOT / 'paper_mnras_ac/revision1/figures/label_sizes.pdf'); fig.savefig(ROOT / 'paper_mnras_ac/revision1/figures/label_sizes.png', dpi=150)
