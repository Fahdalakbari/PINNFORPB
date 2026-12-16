# Bubble-Point Pressure Prediction – Hybrid PINN–ANN (Streamlit app)

Predicts the bubble-point pressure Pb (psia) of a crude oil from its temperature, composition and C7+ properties with the
hybrid model of `PINN_ANN_5fold` (204 samples):

    Pb_hat = 0.98 × PINN + 0.02 × ANN

* **PINN**: 15 physics inputs from the Peng–Robinson equation of state; network 300/400/400, Huber 0.04 + L2 7e-4;
  the network learns r = ln(Pb / Pb_PR).
* **ANN**: 13 raw inputs; network 700/600/500.
* **Networks**: the 50 networks of the 5-fold cross-validation (2 models × 5 folds × 5 seeds), with the MinMax scalers
  fitted on the training rows of each fold. The app returns the mean of the 5 fold models (each fold model = mean of its 5 seeds).
* **95 % prediction interval**: Pb_hat × exp(± q), with q the conformal 95 % quantile of the out-of-fold log errors.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface |
| `pb_model.py` | Peng–Robinson physics (copied unchanged from the notebook) + forward pass of the networks |
| `models/PINN_fold1_s42.npz` … `ANN_fold5_s442.npz` | weights and scalers of the 50 networks (one file per network, 1–3 MB each) |
| `models/meta.npz` | input ranges of the samples, number of samples, interval half-width, blend weight |
| `export_models.py` | re-creates the files in `models/` from `PINN_ANN_5fold.py` and `datapb_with_SG.xlsx` (run on the computer where the notebook was run) |
| `check_app_vs_notebook.py` | checks that the app reproduces the notebook's predictions |
| `requirements.txt`, `.streamlit/config.toml` | packages and colour theme |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Put all files of this folder (including `models/` and `.streamlit/`) in a GitHub repository.
   Each weight file is 1–3 MB, so the `models/` folder can be uploaded from the browser (upload it in two or three batches).
2. On https://share.streamlit.io choose *New app*, select the repository and `app.py`.
