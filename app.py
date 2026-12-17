import hashlib
import importlib
import streamlit as st
import pb_model

# Streamlit keeps imported modules and cached objects between updates of the repository; reloading pb_model and keying
# the cached model on the content of pb_model.py and of the weight files makes the app always use the files on disk.
importlib.reload(pb_model)
HybridModel = pb_model.HybridModel

# ==========================================================
# Page configuration
# ==========================================================
st.set_page_config(
    page_title="Bubble-Point Pressure Prediction using PINN-ANN",
    page_icon="🛢️",
    layout="centered",
)

# ==========================================================
# Colours (amber / rust / navy theme)
# ==========================================================
st.markdown("""
<style>
.stApp { background: linear-gradient(180deg, #FFFBF5 0%, #FFF3E2 100%); }

/* Input labels */
[data-testid="stWidgetLabel"] p {
    color: #1E3A5F !important;          /* navy */
    font-size: 19px !important;
    font-weight: 800 !important;
    font-family: "Segoe UI", sans-serif !important;
}

/* Input values */
.stTextInput input {
    color: #B4361C !important;          /* rust red */
    font-size: 19px !important;
    font-weight: 800 !important;
    font-family: "Segoe UI", sans-serif !important;
    background-color: #FFFFFF !important;
    border: 1.5px solid #F2C894 !important;
    border-radius: 8px !important;
}

/* Buttons */
.stButton > button {
    width: 100%;
    height: 60px !important;
    background: linear-gradient(90deg, #F59E0B, #D97706) !important;   /* amber -> orange */
    border: none !important;
    border-radius: 12px !important;
    box-shadow: 0 4px 12px rgba(217, 119, 6, 0.35) !important;
}
.stButton > button p {
    color: #FFFFFF !important;
    font-size: 20px !important;
    font-weight: 800 !important;
    font-family: "Segoe UI", sans-serif !important;
}
.stButton > button:hover { background: linear-gradient(90deg, #D97706, #B45309) !important; }

/* Section titles */
.section {
    color: #7C2D12; font-size: 22px; font-weight: 800; margin: 6px 0 4px 0;
    border-left: 6px solid #F59E0B; padding-left: 10px;
}

/* Result card */
.result-card {
    background: #1E3A5F; border-radius: 16px; padding: 22px 24px; margin-top: 8px;
    box-shadow: 0 6px 18px rgba(30, 58, 95, 0.30); text-align: center;
}
.result-card .lab  { color: #FCD9A8; font-size: 19px; font-weight: 700; }
.result-card .val  { color: #FFFFFF; font-size: 46px; font-weight: 900; line-height: 1.15; }
.result-card .unit { color: #FCD9A8; font-size: 24px; font-weight: 700; }
.result-card .sub  { color: #E5E7EB; font-size: 16px; margin-top: 6px; }
</style>
""", unsafe_allow_html=True)


# ==========================================================
# Model
# ==========================================================
def files_version():
    import os, glob
    files = [pb_model.__file__] + sorted(glob.glob(os.path.join(os.path.dirname(pb_model.__file__), "models*", "*.npz")))
    h = hashlib.md5()
    for f in files:
        h.update(f.encode()); h.update(str(os.path.getmtime(f)).encode()); h.update(str(os.path.getsize(f)).encode())
    return h.hexdigest()


@st.cache_resource
def initialize(version):
    return HybridModel()


model = initialize(files_version())

# (key, label) in the order of the data file; composition in mol %
FIELDS = [
    ("T", "Temperature (°F)"),
    ("N2", "N₂ (mol%)"), ("C1", "C₁ (mol%)"), ("C2", "C₂ (mol%)"), ("C3", "C₃ (mol%)"),
    ("C4", "C₄ (mol%)"), ("C5", "C₅ (mol%)"), ("C6", "C₆ (mol%)"), ("C7+", "C₇₊ (mol%)"),
    ("MW C7+", "MW of C₇₊ (lb/lb-mol)"), ("SG C7+", "SG of C₇₊"),
    ("H2S", "H₂S (mol%)"), ("CO2", "CO₂ (mol%)"),
]
COMP = ["N2", "C1", "C2", "C3", "C4", "C5", "C6", "C7+", "H2S", "CO2"]

# Example = sample 1 of the data set (measured Pb = 3466 psia)
EXAMPLE = {"T": "160", "N2": "0.4", "C1": "45.4", "C2": "4.2", "C3": "0.89", "C4": "1.08", "C5": "0.94",
           "C6": "1.01", "C7+": "45.08", "MW C7+": "250", "SG C7+": "0.888", "H2S": "0.0", "CO2": "1.0"}

for k, v in EXAMPLE.items():
    st.session_state.setdefault(k, v)

# ==========================================================
# Header
# ==========================================================
st.markdown("""
<h1 style="text-align:center; color:#7C2D12; font-size:40px; font-weight:900; margin-bottom:0.1em;">
    Bubble-Point Pressure Prediction using a Hybrid PINN–ANN Model
</h1>
<p style="text-align:center; color:#B45309; font-size:19px; font-weight:700; margin-top:-6px; margin-bottom:16px;">
    Predict the bubble-point pressure of crude oil from its composition, C₇₊ properties and temperature
    ({W_TXT}, Peng–Robinson-based physics).
</p>
""".replace("{W_TXT}", f"{model.w:.2f} PINN + {1 - model.w:.2f} ANN"), unsafe_allow_html=True)
st.divider()

# ==========================================================
# Inputs
# ==========================================================
st.markdown('<div class="section">Reservoir temperature and C₇₊ properties</div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
for col, key in zip((c1, c2, c3), ("T", "MW C7+", "SG C7+")):
    with col:
        st.session_state[key] = st.text_input(dict(FIELDS)[key], value=st.session_state[key])

st.markdown('<div class="section">Composition (mol %)</div>', unsafe_allow_html=True)
cols = st.columns(2)
for i, key in enumerate(COMP):
    with cols[i % 2]:
        st.session_state[key] = st.text_input(dict(FIELDS)[key], value=st.session_state[key])

try:
    total = sum(float(st.session_state[k]) for k in COMP)
    color = "#15803D" if abs(total - 100) <= 2 else "#B4361C"
    st.markdown(f'<p style="color:{color}; font-size:17px; font-weight:700;">Sum of the composition: {total:.2f} mol%</p>',
                unsafe_allow_html=True)
except ValueError:
    pass
st.divider()

# ==========================================================
# Buttons
# ==========================================================
b1, b2, b3 = st.columns(3)
with b1:
    predict_button = st.button("Predict", use_container_width=True)
with b2:
    example_button = st.button("Example", use_container_width=True)
with b3:
    clear_button = st.button("Clear", use_container_width=True)

if clear_button:
    for k, _ in FIELDS:
        st.session_state[k] = ""
    st.rerun()

if example_button:
    for k, v in EXAMPLE.items():
        st.session_state[k] = v
    st.rerun()

# ==========================================================
# Prediction
# ==========================================================
if predict_button:
    try:
        row = {k: float(st.session_state[k]) for k, _ in FIELDS}
    except ValueError:
        st.error("Please enter numeric values in all fields.")
        st.stop()
    if row["MW C7+"] <= 0 or row["SG C7+"] <= 0 or row["C7+"] <= 0:
        st.error("C₇₊ mole %, MW and SG must be positive.")
        st.stop()

    with st.spinner("Solving Peng–Robinson and running the networks..."):
        try:
            out = model.predict(row)
        except ValueError as e:
            st.error(str(e))
            st.stop()

    pb = out["Pb"]
    in_data = out["match_row"] > 0
    st.markdown(f"""
    <div class="result-card">
        <div class="lab">Predicted bubble-point pressure</div>
        <div class="val">{pb:,.1f} <span class="unit">psia</span></div>
        <div class="sub">{pb * 0.00689476:,.2f} MPa &nbsp;|&nbsp; {pb * 0.0689476:,.1f} bar</div>
        <div class="sub">95 % prediction interval: {out['lo']:,.0f} – {out['hi']:,.0f} psia</div>
    </div>
    """, unsafe_allow_html=True)

    if in_data:
        st.info(f"This oil is sample **Excel row {int(out['match_row'])}** of the data set: measured Pb = "
                f"{out['measured']:,.0f} psia, error of the prediction = {abs(pb / out['measured'] - 1) * 100:.2f} %.")

    st.markdown('<div class="section" style="margin-top:18px;">Model details</div>', unsafe_allow_html=True)
    st.table({
        "Quantity": ["Peng–Robinson EOS", "PINN (physics-informed)", "ANN",
                     f"Hybrid {model.w:.2f} PINN + {1 - model.w:.2f} ANN"],
        "Pb (psia)": [f"{out['Pb_PR']:,.1f}", f"{out['PINN']:,.1f}", f"{out['ANN']:,.1f}", f"{pb:,.1f}"],
    })
    with st.expander("Predictions of the 5 fold models (each = mean of 5 seeds)"):
        st.table({
            "Fold model": [f"Fold {f + 1}" for f in range(model.folds)] + ["Mean (= result)"],
            "PINN (psia)": [f"{v:,.1f}" for v in out["pinn_folds"]] + [f"{out['PINN']:,.1f}"],
            "ANN (psia)": [f"{v:,.1f}" for v in out["ann_folds"]] + [f"{out['ANN']:,.1f}"],
            "Hybrid (psia)": [f"{v:,.1f}" for v in out["hybrid_folds"]] + [f"{pb:,.1f}"],
        })

    off = model.out_of_range(row)
    if off:
        st.warning(f"Outside the range of the {model.n_samples} training samples (extrapolation, use with care):\n\n" +
                   "\n".join(f"- {dict(FIELDS)[c]} = {v:g} (data range {lo:g} – {hi:g})" for c, v, lo, hi in off))
    if abs(total - 100) > 2:
        st.warning(f"The composition sums to {total:.2f} mol% (expected ≈ 100).")

st.divider()
st.markdown(f"""
<p style="text-align:center; color:#6B7280; font-size:14px;">
Hybrid model: {model.w:.2f} × PINN + {1 - model.w:.2f} × ANN, trained on {model.n_samples} crude-oil samples (5-fold cross-validation, 5 seeds per network;
the prediction is the mean of the 5 fold models). Out-of-fold test AAPRE = {model.aapre_oof:.2f} %.
</p>
""", unsafe_allow_html=True)
