"""
Check that the app (pb_model.py + models/) reproduces the notebook PINN_ANN_5fold exactly.

For every fold k, the app's fold model (mean of its 5 seeds) is applied to the 207 samples and compared with the
notebook's saved predictions of the same fold (cv_predictions/s42/*.npy, averaged over the seeds as in Part 7).
Then the out-of-fold (test) AAPRE of the hybrid is recomputed from the app and compared with the notebook's value.
Needs: datapb_with_SG.xlsx, cv_predictions/ (from the notebook), models/.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from pb_model import HybridModel

STD = ["T", "N2", "C1", "C2", "C3", "C4", "C5", "C6", "C7+", "MW C7+", "SG C7+", "H2S", "CO2", "Pb, psi"]
d = pd.read_excel("datapb_with_SG.xlsx", sheet_name=0, usecols="A:N"); d.columns = STD
y = d["Pb, psi"].values.astype(float)
rows = d.drop(columns="Pb, psi").to_dict("records")

m = HybridModel()
out = m.predict_rows(rows)                                    # hybrid_folds: (5 folds, 207 samples)
folds = list(KFold(5, shuffle=True, random_state=42).split(y))
load = lambda name, f: np.mean([np.load(f"cv_predictions/s42/{name}_f{f}_s{s}.npy") for s in m.seeds], axis=0)

worst, oof_app, oof_nb = 0.0, np.zeros(len(y)), np.zeros(len(y))
for f, (tr, va) in enumerate(folds):
    nb = m.w * load("PINN", f) + (1 - m.w) * load("ANN", f)       # notebook, Part 7
    worst = max(worst, np.max(np.abs(out["hybrid_folds"][f] / nb - 1)))
    oof_app[va], oof_nb[va] = out["hybrid_folds"][f][va], nb[va]
aapre = lambda p: np.mean(np.abs(p / y - 1)) * 100
print(f"largest relative difference app vs notebook (all folds, all samples): {worst:.2e}")
print(f"out-of-fold test AAPRE: app {aapre(oof_app):.4f} %  |  notebook {aapre(oof_nb):.4f} %")
print(f"sample 1 (measured {y[0]:.0f} psia): app prediction (mean of the 5 fold models) = {out['Pb'][0]:.1f} psia, "
      f"test prediction of its own fold = {oof_app[0]:.1f} psia")
