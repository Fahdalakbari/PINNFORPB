"""
Check that the app (pb_model.py + models/) reproduces the notebook PINN_ANN_5fold.

For every fold k, the app's fold model (mean of its 5 seeds) is applied to all samples and compared with the
notebook's saved predictions of the same fold (cv_predictions/..., averaged over the seeds as in Part 7).
Then the out-of-fold (test) AAPRE of the hybrid is recomputed from the app and compared with the notebook's value.
Needs, in the same folder: PINN_ANN_5fold.py, datapb_with_SG.xlsx, cv_predictions/ (from the notebook), models/.
"""
import numpy as np

# Parts 1-5 of the notebook (data, physics, settings and cache names; no training)
exec(open("PINN_ANN_5fold.py", encoding="utf-8").read().split("# %% ===================== Part 6")[0], globals())
from pb_model import HybridModel

rows = D[BASE].to_dict("records")
m = HybridModel()
out = m.predict_rows(rows)                                     # hybrid_folds: (5 folds, all samples)
folds = list(KFold(N_FOLDS, shuffle=True, random_state=SPLITS[0]).split(y))
path = lambda name, f, s: f"{CACHE_DIR}/{DATA_TAG}/s{SPLITS[0]}/{name}_{CFG_TAG[name]}_f{f}_s{s}.npy"   # as in Part 6
load = lambda name, f: np.mean([np.load(path(name, f, s)) for s in SEEDS], axis=0)

worst, oof_app, oof_nb = 0.0, np.zeros(len(y)), np.zeros(len(y))
for f, (tr, va) in enumerate(folds):
    nb = m.w * load("PINN", f) + (1 - m.w) * load("ANN", f)          # notebook, Part 7
    worst = max(worst, np.max(np.abs(out["hybrid_folds"][f] / nb - 1)))
    oof_app[va], oof_nb[va] = out["hybrid_folds"][f][va], nb[va]
aapre = lambda p: np.mean(np.abs(p / y - 1)) * 100
print(f"app blend {m.w:.2f} PINN + {1 - m.w:.2f} ANN, {len(y)} samples")
print(f"largest relative difference app vs notebook (all folds, all samples): {worst:.2e}")
print(f"out-of-fold test AAPRE (all samples together): app {aapre(oof_app):.4f} %  |  notebook {aapre(oof_nb):.4f} %")
print(f"sample 1 (measured {y[0]:.0f} psia): app prediction (mean of the 5 fold models) = {out['Pb'][0]:.1f} psia")
