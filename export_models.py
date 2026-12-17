"""
Export the trained networks of PINN_ANN_5fold so that the app gives the SAME predictions as the notebook.

The notebook saves only predictions (cv_predictions/*.npy), not the network weights. This script trains the same
50 networks again (2 models x 5 folds x 5 seeds) with exactly the code and settings of PINN_ANN_5fold.py
(Parts 1-5 are executed unchanged), and saves for every network its weights and its MinMax scalers:

    models/PINN_fold1_s42.npz ... PINN_fold5_s442.npz   25 PINN networks (one small file each)
    models/ANN_fold1_s42.npz  ... ANN_fold5_s442.npz    25 ANN networks  (one small file each)
    models/meta.npz              input ranges of the samples, blend weight, number of samples, 95 % interval half-width

Check: the prediction of every exported network for all samples is compared with the notebook's saved
prediction (cv_predictions/s42/<model>_f<fold>_s<seed>.npy). Run this script ON THE SAME COMPUTER where the
notebook was run: training is deterministic there (one BLAS thread), so the weights reproduce the notebook exactly.

Needs, in the same folder: PINN_ANN_5fold.py, datapb_with_SG.xlsx, and (for the check) cv_predictions/.
Run time: about the same as Part 6 of the notebook.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"; os.environ["OMP_NUM_THREADS"] = "1"
import sys, time
import numpy as np
from joblib import Parallel, delayed

CODE_FILE = "PINN_ANN_5fold.py"
OUT_DIR = "models"
TMP_DIR = os.path.join(OUT_DIR, "tmp")   # per-network files; a sub-folder per data set and settings is used (see below)

# ---------------- Parts 1-5 of the notebook, unchanged ----------------
src = open(CODE_FILE, encoding="utf-8").read().split("# %% ===================== Part 6")[0]
exec(src, globals())
FOLDS = list(KFold(N_FOLDS, shuffle=True, random_state=SPLITS[0]).split(y))      # same folds as Part 6


def sk(scaler):
    """MinMaxScaler -> the two numbers sklearn uses: X_scaled = X * scale_ + min_."""
    return scaler.scale_.astype(np.float64), scaler.min_.astype(np.float64)


def export_pinn(tr, seed):
    """Same lines as train_pinn (Part 5); also returns the network and the scalers."""
    c = PINN_CFG
    xs = MinMaxScaler((-1, 1)).fit(D.loc[tr, PHYS].values)
    t = np.log(y / PB_PR)
    ys = MinMaxScaler().fit(t[tr].reshape(-1, 1))
    Xtr = xs.transform(D.loc[tr, PHYS].values).astype(np.float32)
    Ytr = ys.transform(t[tr].reshape(-1, 1)).astype(np.float32)
    net = Net(len(PHYS), c["sizes"], c["acts"], seed=seed)
    with np.errstate(all="ignore"):
        train_adam_pinn(net, Xtr, Ytr, c["lr"], c["epochs"], c["l2"], huber=c["huber"])
    r_hat = ys.inverse_transform(net.predict(xs.transform(D[PHYS].values).astype(np.float32)).astype(float)).ravel()
    return net, xs, ys, PB_PR * np.exp(r_hat)


def export_ann(tr, seed):
    """Same lines as train_ann (Part 5); also returns the network and the scalers."""
    c = ANN_CFG
    xs = MinMaxScaler().fit(D.loc[tr, BASE].values); ys = MinMaxScaler().fit(y[tr].reshape(-1, 1))
    X = xs.transform(D[BASE].values).astype(np.float32); Y = ys.transform(y.reshape(-1, 1)).astype(np.float32)
    net = Net(len(BASE), c["sizes"], c["acts"], seed=seed)
    with np.errstate(all="ignore"):
        train_adam_best(net, X[tr], Y[tr], c["lr"], c["epochs"], huber=c["huber"])
        train_lbfgs(net, X[tr], Y[tr], wd=0.0, maxiter=c["lbfgs_iter"], huber=c["huber"])
    return net, xs, ys, ys.inverse_transform(net.predict(X).astype(np.float64)).ravel()


def job(model, f, seed):
    fn = os.path.join(TMP_DIR, f"{DATA_TAG}_{CFG_TAG[model]}", f"{model}_f{f}_s{seed}.npz")
    if os.path.exists(fn):
        return
    t0 = time.time(); tr, va = FOLDS[f]
    net, xs, ys, p = (export_pinn if model == "PINN" else export_ann)(tr, seed)
    xsc, xmn = sk(xs); ysc, ymn = sk(ys)
    np.savez(fn, **{f"P{i}": w for i, w in enumerate(net.P)}, x_scale=xsc, x_min=xmn, y_scale=ysc, y_min=ymn, pred=p)
    print(f"{model} fold {f + 1} seed {seed} done ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    for m in ("PINN", "ANN"):
        os.makedirs(os.path.join(TMP_DIR, f"{DATA_TAG}_{CFG_TAG[m]}"), exist_ok=True)
    jobs = [(m, f, sd) for m in ("PINN", "ANN") for f in range(N_FOLDS) for sd in SEEDS]
    Parallel(n_jobs=N_JOBS)(delayed(job)(*j) for j in jobs)

    # ---- pack into one file per model + compare with the notebook's saved predictions ----
    worst = {}
    for m in ("PINN", "ANN"):
        pack, diffs = {}, []
        for f in range(N_FOLDS):
            for sd in SEEDS:
                z = np.load(os.path.join(TMP_DIR, f"{DATA_TAG}_{CFG_TAG[m]}", f"{m}_f{f}_s{sd}.npz"))
                for k in z.files:
                    if k != "pred":
                        pack[f"f{f}_s{sd}_{k}"] = z[k]
                cache = f"{CACHE_DIR}/{DATA_TAG}/s{SPLITS[0]}/{m}_{CFG_TAG[m]}_f{f}_s{sd}.npy"   # same path as Part 6
                if os.path.exists(cache):
                    diffs.append(np.max(np.abs(z["pred"] / np.load(cache) - 1)))
        for f in range(N_FOLDS):                       # one small file per network (1-3 MB, easy to upload to GitHub)
            for sd in SEEDS:
                np.savez_compressed(os.path.join(OUT_DIR, f"{m}_fold{f + 1}_s{sd}.npz"),
                                    **{k: v for k, v in pack.items() if k.startswith(f"f{f}_s{sd}_")})
        worst[m] = max(diffs) if diffs else None
        print(f"{m}: largest relative difference to the notebook's saved predictions = "
              + (f"{worst[m]:.2e}" if diffs else "no cv_predictions found"))

    # ---- input ranges (applicability check in the app) and 95 % interval from the out-of-fold errors ----
    oof = np.zeros(len(y))
    for f, (tr, va) in enumerate(FOLDS):
        P = np.mean([np.load(os.path.join(TMP_DIR, f"{DATA_TAG}_{CFG_TAG['PINN']}", f"PINN_f{f}_s{sd}.npz"))["pred"] for sd in SEEDS], axis=0)
        A = np.mean([np.load(os.path.join(TMP_DIR, f"{DATA_TAG}_{CFG_TAG['ANN']}", f"ANN_f{f}_s{sd}.npz"))["pred"] for sd in SEEDS], axis=0)
        oof[va] = (W_BEST * P + (1 - W_BEST) * A)[va]
    R = np.sort(np.abs(np.log(y / oof)))
    q = R[int(np.ceil((len(R) + 1) * 0.95)) - 1]                # conformal quantile of all out-of-fold errors
    np.savez(os.path.join(OUT_DIR, "meta.npz"), base=np.array(BASE), phys=np.array(PHYS),
             x_min=D[BASE].min().values, x_max=D[BASE].max().values, q95=q, w_best=W_BEST, n_samples=len(y),
             folds=N_FOLDS, seeds=np.array(SEEDS), aapre_oof=np.mean(np.abs(oof / y - 1)) * 100,
             data_x=D[BASE].values.astype(float), data_row=np.arange(len(y)) + 2, data_pb=y,
             data_fold=np.array([next(f for f, (tr, va) in enumerate(FOLDS) if i in va) for i in range(len(y))]))
    print(f"out-of-fold AAPRE of the exported models = {np.mean(np.abs(oof / y - 1)) * 100:.2f} %, "
          f"95 % interval = ±{(np.exp(q) - 1) * 100:.1f} %")
    print(f"saved: 50 network files and meta.npz in {OUT_DIR}/")
