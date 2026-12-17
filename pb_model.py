"""
Bubble-point pressure model used by the app: the hybrid PINN + ANN of PINN_ANN_5fold.

    Pb_hat = W_PINN * PINN + (1 - W_PINN) * ANN      (W_PINN is read from models/meta.npz; currently 0.98)

* Physics (Peng-Robinson bubble point, Wilson, EOS quantities, Watson factor): copied unchanged from Part 3/4
  of PINN_ANN_5fold.py.
* Networks: the 25 PINN and 25 ANN networks of the 5-fold cross-validation (5 folds x 5 seeds), exported by
  export_models.py together with the MinMax scalers fitted on the training rows of each fold.
* Prediction for a new oil = mean over the 5 folds of (W_PINN * PINN_fold + (1 - W_PINN) * ANN_fold), where each fold
  model is the mean of its 5 seeds (exactly as in the notebook).
Only numpy is needed.
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")


def _find(model_dir, name):
    """Path of a weight file: looked for in model_dir and in every folder next to it whose name starts with
    'models' (e.g. models_part1_PINN/, created when the upload zips are extracted one by one)."""
    first = os.path.join(model_dir, name)
    if os.path.exists(first):
        return first
    base = os.path.dirname(os.path.abspath(model_dir))
    for d in sorted(os.listdir(base)):
        p = os.path.join(base, d, name)
        if d.lower().startswith("models") and os.path.isdir(os.path.join(base, d)) and os.path.exists(p):
            return p
    raise FileNotFoundError(f"{name} not found in {model_dir} or in any 'models*' folder next to it")

# ===================== Physics (Part 3 of PINN_ANN_5fold, unchanged) : Physics - bubble point from the Peng-Robinson equation of state =====================
# From the composition and the temperature only (no measured Pb is used here), the bubble-point pressure is computed
# with the Peng-Robinson EOS. The PINN then learns only the CORRECTION to this physical estimate.

# Critical properties: Tc [K], Pc [bar], acentric factor omega
# Source: Poling, Prausnitz & O'Connell (2001), The Properties of Gases and Liquids, 5th ed., Appendix A, Section A
PROPS = {
    "N2":  (126.20, 33.98, 0.037),   # nitrogen          (No. 455)
    "CO2": (304.12, 73.74, 0.225),   # carbon dioxide
    "H2S": (373.40, 89.63, 0.090),   # hydrogen sulfide  (No. 441)
    "C1":  (190.56, 45.99, 0.011),   # methane           (No. 26)
    "C2":  (305.32, 48.72, 0.099),   # ethane            (No. 65)
    "C3":  (369.83, 42.48, 0.152),   # propane           (No. 95)
    "C4":  (425.12, 37.96, 0.200),   # n-butane          (No. 127)
    "C5":  (469.70, 33.70, 0.252),   # n-pentane         (No. 166)
    "C6":  (507.60, 30.25, 0.300),   # n-hexane          (No. 216)
}
LIGHT = ["N2", "CO2", "H2S", "C1", "C2", "C3", "C4", "C5", "C6"]


def c7_props(mw, sg):
    """C7+ properties from its molecular weight and MEASURED specific gravity:
       Tb (Soreide 1989, Eq. 3.59), Tc and Pc (Kesler-Lee), omega (Lee-Kesler)."""
    tb = 1928.3 - 1.695e5 * mw ** -0.03522 * sg ** 3.266 * np.exp(-4.922e-3 * mw - 4.7685 * sg + 3.462e-3 * mw * sg)  # Rankine
    tc = 341.7 + 811 * sg + (0.4244 + 0.1174 * sg) * tb + (0.4669 - 3.2623 * sg) * 1e5 / tb  # Rankine
    lnpc = (8.3634 - 0.0566 / sg - (0.24244 + 2.2898 / sg + 0.11857 / sg**2) * 1e-3 * tb
            + (1.4685 + 3.648 / sg + 0.47227 / sg**2) * 1e-7 * tb**2 - (0.42019 + 1.6977 / sg**2) * 1e-10 * tb**3)
    pc = np.exp(lnpc)  # psia
    tbr = tb / tc
    if tbr < 0.8:
        th = np.log(pc / 14.696)
        om = (-th - 5.92714 + 6.09648 / tbr + 1.28862 * np.log(tbr) - 0.169347 * tbr**6) / \
             (15.2518 - 15.6875 / tbr - 13.4721 * np.log(tbr) + 0.43577 * tbr**6)
    else:
        kw = tb ** (1 / 3) / sg
        om = -7.904 + 0.1352 * kw - 0.007465 * kw**2 + 8.359 * tbr + (1.408 - 0.01063 * kw) / tbr
    return tc / 1.8, pc / 14.5038, om  # K, bar


def comp_arrays(row):
    z = np.array([row[c] for c in LIGHT] + [row["C7+"]], float)
    z = np.maximum(z, 1e-8); z = z / z.sum()                      # normalise the composition to 1
    tc7, pc7, om7 = c7_props(float(row["MW C7+"]), float(row["SG C7+"]))   # measured SG of C7+
    Tc = np.array([PROPS[c][0] for c in LIGHT] + [tc7])
    Pc = np.array([PROPS[c][1] for c in LIGHT] + [pc7])
    om = np.array([PROPS[c][2] for c in LIGHT] + [om7])
    return z, Tc, Pc, om


def wilson_pb(row):
    """Bubble point from the Wilson K-value correlation (ideal-solution estimate)."""
    z, Tc, Pc, om = comp_arrays(row)
    T = (row["T"] + 459.67) / 1.8                                  # F -> K
    return float(np.sum(z * Pc * np.exp(5.373 * (1 + om) * (1 - Tc / T)))) * 14.5038  # psia


# Binary interaction coefficients of the Peng-Robinson package, Table A1 of
# Sabbagh, O., Fanaei, M.A., Arjomand, A. (2020). Oil Gas Sci. Technol. - Rev. IFP Energies nouvelles 75, 27.
# https://doi.org/10.2516/ogst/2020018
# Order: N2, CO2, H2S, C1, C2, C3, C4, C5, C6, C7+.
# C4 = mean of i-C4 and n-C4, C5 = mean of i-C5 and n-C5 (the data give C4 and C5 as one lump each);
# the C7 values of the table (n-heptane) are used for the C7+ fraction.
KIJ_TABLE = np.array([
    #  N2       CO2      H2S      C1       C2       C3       C4       C5       C6       C7+
    [0.0000, -0.0200,  0.1676,  0.0360,  0.0500,  0.0800,  0.0925,  0.0975,  0.1490,  0.1439],  # N2
    [-0.0200, 0.0000,  0.1000,  0.1000,  0.1298,  0.1350,  0.1298,  0.1250,  0.1250,  0.1199],  # CO2
    [0.1676,  0.1000,  0.0000,  0.0850,  0.0840,  0.0750,  0.0550,  0.0625,  0.0600,  0.0600],  # H2S
    [0.0360,  0.1000,  0.0850,  0.0000,  0.0022,  0.0068,  0.0127,  0.01775, 0.0235,  0.0289],  # C1
    [0.0500,  0.1298,  0.0840,  0.0022,  0.0000,  0.0013,  0.00435, 0.0075,  0.0114,  0.0153],  # C2
    [0.0800,  0.1350,  0.0750,  0.0068,  0.0013,  0.0000,  0.0009,  0.00265, 0.0051,  0.0079],  # C3
    [0.0925,  0.1298,  0.0550,  0.0127,  0.00435, 0.0009,  0.0000,  0.000425, 0.00175, 0.0034],  # C4
    [0.0975,  0.1250,  0.0625,  0.01775, 0.0075,  0.00265, 0.000425, 0.0000, 0.0004,  0.00145],  # C5
    [0.1490,  0.1250,  0.0600,  0.0235,  0.0114,  0.0051,  0.00175, 0.0004,  0.0000,  0.0003],  # C6
    [0.1439,  0.1199,  0.0600,  0.0289,  0.0153,  0.0079,  0.0034,  0.00145, 0.0003,  0.0000],  # C7+
])


def kij_matrix(n):
    """Binary interaction coefficients k_ij (symmetric, k_ii = 0), Table A1 of Sabbagh et al. (2020)."""
    return KIJ_TABLE[:n, :n].copy()


def pr_lnphi(x, T, P, Tc, Pc, om, K, phase):
    """ln(fugacity coefficients) of all components from the Peng-Robinson EOS (liquid root 'L' or vapour root 'V')."""
    R = 8.314e-5  # m3 bar / (mol K)
    m = np.where(om <= 0.49, 0.37464 + 1.54226 * om - 0.26992 * om**2,
                 0.379642 + 1.48503 * om - 0.164423 * om**2 + 0.016666 * om**3)
    a = 0.45724 * R**2 * Tc**2 / Pc * (1 + m * (1 - np.sqrt(T / Tc))) ** 2
    b = 0.07780 * R * Tc / Pc
    aij = np.sqrt(np.outer(a, a)) * (1 - K)
    am = x @ aij @ x; bm = x @ b
    A = am * P / (R * T) ** 2; B = bm * P / (R * T)
    roots = np.roots([1, -(1 - B), A - 3 * B**2 - 2 * B, -(A * B - B**2 - B**3)])
    roots = np.real(roots[np.abs(np.imag(roots)) < 1e-9]); roots = roots[roots > B]
    Z = roots.min() if phase == "L" else roots.max()
    s2 = np.sqrt(2)
    sa = aij @ x
    return (b / bm * (Z - 1) - np.log(Z - B)
            - A / (2 * s2 * B) * (2 * sa / am - b / bm) * np.log((Z + (1 + s2) * B) / (Z + (1 - s2) * B)))


def _pr_pb(row, f, maxit):
    """Successive substitution: P_new = P * sum(z_i K_i) until sum(z_i K_i) = 1 (bubble-point condition)."""
    z, Tc, Pc, om = comp_arrays(row)
    T = (row["T"] + 459.67) / 1.8
    K = kij_matrix(len(z))
    P = f * wilson_pb(row) / 14.5038
    Kv = Pc / P * np.exp(5.373 * (1 + om) * (1 - Tc / T))
    for _ in range(maxit):
        try:
            yv = z * Kv; yv = yv / yv.sum()
            lphiL = pr_lnphi(z, T, P, Tc, Pc, om, K, "L")
            lphiV = pr_lnphi(yv, T, P, Tc, Pc, om, K, "V")
        except Exception:
            return np.nan
        Kv = np.exp(lphiL - lphiV)
        S = np.sum(z * Kv)
        P_new = P * S
        if not np.isfinite(P_new) or P_new <= 0:
            return np.nan
        if abs(S - 1) < 1e-8:
            P = P_new; break
        P = P_new
        if np.max(np.abs(np.log(Kv))) < 1e-3:                      # trivial solution (K = 1)
            return np.nan
    return P * 14.5038  # psia


def pr_pb(row, maxit=1000):
    """Peng-Robinson bubble-point pressure (psia); several starting points for robustness."""
    for f in (1.0, 0.5, 0.3, 0.7, 1.5, 0.2):
        p = _pr_pb(row, f, maxit)
        if np.isfinite(p):
            return p
    return np.nan


def pr_internals(row, pb_psia):
    """EOS quantities at the bubble point: ln K of C1/C2/C3/C7+, incipient-gas composition, reduced temperature."""
    z, Tc, Pc, om = comp_arrays(row)
    T = (row["T"] + 459.67) / 1.8; P = pb_psia / 14.5038
    K = kij_matrix(len(z))
    Kv = Pc / P * np.exp(5.373 * (1 + om) * (1 - Tc / T))
    for _ in range(200):
        yv = z * Kv; yv /= yv.sum()
        Kv = np.exp(pr_lnphi(z, T, P, Tc, Pc, om, K, "L") - pr_lnphi(yv, T, P, Tc, Pc, om, K, "V"))
    yv = z * Kv; yv /= yv.sum()
    mw = np.array([28.014, 44.01, 34.082, 16.043, 30.07, 44.097, 58.123, 72.15, 86.177, row["MW C7+"]])  # Poling et al. (2001)
    return dict(lnK_C1=np.log(Kv[3]), lnK_C2=np.log(Kv[4]), lnK_C3=np.log(Kv[5]), lnK_C7=max(np.log(Kv[9]), -6.0),
                y_C1=yv[3], MW_vap=float(yv @ mw), Tr_mix=T / float(z @ Tc))


# ===================== Physics inputs of one sample (Part 4 of PINN_ANN_5fold, for a single row) =====================
def physics_inputs(row):
    """row: dict with T (F), N2, C1..C6, C7+, H2S, CO2 (mol%), MW C7+, SG C7+.  Returns the 15 PINN inputs and Pb_PR."""
    pb = pr_pb(row)
    if not np.isfinite(pb):
        raise ValueError("Peng-Robinson bubble point did not converge for this composition.")
    pw = wilson_pb(row)
    internals = pr_internals(row, pb)
    mw, sg = float(row["MW C7+"]), float(row["SG C7+"])
    tb7 = 1928.3 - 1.695e5 * mw ** -0.03522 * sg ** 3.266 * np.exp(-4.922e-3 * mw - 4.7685 * sg + 3.462e-3 * mw * sg)
    v = dict(row, ln_PbPR=np.log(pb), ln_PbW=np.log(pw), Kw=tb7 ** (1 / 3) / sg, **internals)
    return v, pb, pw


# ===================== Networks (forward pass of Part 2 of PINN_ANN_5fold) =====================
ACT = {"Tribas": lambda z: np.maximum(0, 1 - np.abs(z)), "Radbas": lambda z: np.exp(-z * z)}
ACTS = ("Tribas", "Tribas", "Radbas")


def forward(P, X):
    h = X
    for L in range(3):
        h = ACT[ACTS[L]](h @ P[2 * L] + P[2 * L + 1])
    return np.logaddexp(0, h @ P[6] + P[7])                      # softplus output


class HybridModel:
    def __init__(self, model_dir=MODEL_DIR):
        m = np.load(_find(model_dir, "meta.npz"))
        self.BASE, self.PHYS = list(m["base"]), list(m["phys"])
        self.x_min, self.x_max = dict(zip(self.BASE, m["x_min"])), dict(zip(self.BASE, m["x_max"]))
        self.q95, self.w = float(m["q95"]), float(m["w_best"])
        self.aapre_oof = float(m["aapre_oof"])                 # test (out-of-fold) AAPRE of these networks, %
        self.n_samples = int(m["n_samples"]) if "n_samples" in m.files else None
        # the data set itself (13 inputs, test fold, Excel row and measured Pb of every sample): an oil that is one of
        # these samples gets the out-of-fold TEST prediction, exactly as in the notebook (sheet Test_pred_OOF)
        self.data_x = m["data_x"] if "data_x" in m.files else None
        self.data_fold = m["data_fold"] if "data_fold" in m.files else None
        self.data_row = m["data_row"] if "data_row" in m.files else None
        self.data_pb = m["data_pb"] if "data_pb" in m.files else None
        self.folds, self.seeds = int(m["folds"]), [int(s) for s in m["seeds"]]
        self.nets = {}
        for name in ("PINN", "ANN"):
            # Accepted layouts of the weight files (the first one found is used):
            #   models/PINN_fold1_s42.npz ...  one small file per network (about 1-3 MB, easiest to upload to GitHub)
            #   models/PINN_fold1.npz ...      one file per fold
            #   models/PINN_weights.npz        one single file
            self.nets[name] = {}
            single = os.path.join(model_dir, f"{name}_weights.npz")
            z_all = np.load(single) if os.path.exists(single) else None
            for f in range(self.folds):
                per_fold = os.path.join(model_dir, f"{name}_fold{f + 1}.npz")
                z_fold = z_all if z_all is not None else (np.load(per_fold) if os.path.exists(per_fold) else None)
                for s in self.seeds:
                    z = z_fold if z_fold is not None else np.load(_find(model_dir, f"{name}_fold{f + 1}_s{s}.npz"))
                    self.nets[name][(f, s)] = dict(P=[z[f"f{f}_s{s}_P{i}"] for i in range(8)],
                                                   xs=z[f"f{f}_s{s}_x_scale"], xm=z[f"f{f}_s{s}_x_min"],
                                                   ys=z[f"f{f}_s{s}_y_scale"], ym=z[f"f{f}_s{s}_y_min"])

    @staticmethod
    def _run(n, X):
        """MinMax scaling exactly as sklearn (X * scale_ + min_), network, inverse scaling ((y - min_) / scale_)."""
        Xs = (X * n["xs"] + n["xm"]).astype(np.float32)
        out = forward(n["P"], Xs).astype(np.float64)
        return ((out - n["ym"]) / n["ys"]).ravel()

    def predict_rows(self, rows):
        """rows: list of input dicts. Returns a dict of arrays: Pb (hybrid), PINN, ANN, Pb_PR, Pb_Wilson, per-fold values."""
        phys, pbpr, pbw = zip(*[physics_inputs(r) for r in rows])
        pbpr = np.array(pbpr)
        Xp = np.array([[v[c] for c in self.PHYS] for v in phys], float)
        Xa = np.array([[r[c] for c in self.BASE] for r in rows], float)
        pinn_f, ann_f = [], []
        for f in range(self.folds):
            # each seed: Pb_PR * exp(r_hat); fold model = mean of the 5 seeds (as load() in Part 7)
            pinn_f.append(np.mean([pbpr * np.exp(self._run(self.nets["PINN"][(f, s)], Xp)) for s in self.seeds], axis=0))
            ann_f.append(np.mean([self._run(self.nets["ANN"][(f, s)], Xa) for s in self.seeds], axis=0))
        pinn_f, ann_f = np.array(pinn_f), np.array(ann_f)
        hyb_f = self.w * pinn_f + (1 - self.w) * ann_f
        # new oil: mean of the 5 fold models.  Oil of the data set: the test prediction of the one fold model that was
        # trained WITHOUT it (identical to the notebook's out-of-fold prediction).
        mean5 = hyb_f.mean(axis=0)
        pb, pinn, ann = mean5.copy(), pinn_f.mean(0), ann_f.mean(0)
        match_row, match_fold, measured = np.full(len(rows), -1), np.full(len(rows), -1), np.full(len(rows), np.nan)
        if self.data_x is not None:
            for j, x in enumerate(Xa):
                hit = np.where(np.all(np.isclose(self.data_x, x, rtol=1e-6, atol=1e-6), axis=1))[0]
                if len(hit):
                    i, k = hit[0], int(self.data_fold[hit[0]])
                    pb[j], pinn[j], ann[j] = hyb_f[k, j], pinn_f[k, j], ann_f[k, j]
                    match_row[j], match_fold[j], measured[j] = self.data_row[i], k + 1, self.data_pb[i]
        return dict(Pb=pb, PINN=pinn, ANN=ann, Pb_PR=pbpr, Pb_Wilson=np.array(pbw), hybrid_folds=hyb_f, mean5=mean5,
                    match_row=match_row, match_fold=match_fold, measured=measured,
                    lo=pb * np.exp(-self.q95), hi=pb * np.exp(self.q95))

    def predict(self, row):
        out = self.predict_rows([row])
        return {k: (v[:, 0] if v.ndim == 2 else float(v[0])) for k, v in out.items()}

    def out_of_range(self, row):
        """Inputs outside the range of the training samples."""
        return [(c, row[c], self.x_min[c], self.x_max[c]) for c in self.BASE
                if not (self.x_min[c] <= row[c] <= self.x_max[c])]
