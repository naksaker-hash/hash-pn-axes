"""Revision 1, Medium comment 16: the classification network trained on all 2332 R, E, B and S PNe with the settings of
09_morph_classifier.py (as in 33_morph_full_IA.py), saved for release, with a check of its agreement with the
out-of-fold classes. Output: data/morph_full.pt, data/morph_full_check.json"""
import sys, pathlib, importlib, json
import numpy as np, pandas as pd, torch
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
mc = importlib.import_module('09_morph_classifier'); pa = mc.pa
t = pd.read_csv(ROOT / 'data' / 'pseudolabels.csv')
tr = t[t.mainClass.isin(mc.CLASSES)].reset_index(drop=True)
x = pa.load_images(tr); y = torch.tensor([mc.CLASSES.index(c) for c in tr.mainClass])
m = mc.train(x, y)
torch.save(m.state_dict(), ROOT / 'data' / 'morph_full.pt')
P = mc.predict(m, x); cls = np.array(mc.CLASSES)[P.argmax(1)]
cv = pd.read_csv(ROOT / 'data' / 'morph_cv.csv').set_index('idPNMain').loc[tr.idPNMain]
ia_old = pd.read_csv(ROOT / 'data' / 'morph_IA.csv'); ia = t[t.mainClass.isin(['I', 'A'])].reset_index(drop=True)
Pia = mc.predict(m, pa.load_images(ia)); ia_cls = np.array(mc.CLASSES)[Pia.argmax(1)]
out = dict(n_train=len(tr), train_agree_HASH=float((cls == tr.mainClass.values).mean()), agree_with_out_of_fold=float((cls == cv.cnn_class.values).mean()),
           IA_agree_with_earlier_full_run=float((ia_cls == ia_old.set_index('idPNMain').loc[ia.idPNMain, 'cnn_class'].values).mean()), n_IA=len(ia))
json.dump(out, open(ROOT / 'data' / 'morph_full_check.json', 'w'), indent=1); print(out)
