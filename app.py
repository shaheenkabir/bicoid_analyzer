"""
Bicoid Gradient Analysis App
Replaces: MATLAB protocol100_no_rot.mlx + R Bcd_single_fit.R
"""

import streamlit as st
import numpy as np
import pandas as pd
import tifffile
import io
import zipfile
from PIL import Image
from skimage import exposure, morphology, measure, feature, transform, filters
from scipy.ndimage import label as nd_label
from scipy.signal import savgol_filter
from scipy.optimize import curve_fit
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bicoid Gradient Analyzer",
    page_icon="🔬",
    layout="wide",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    .stSlider label { font-weight: 600; }
    .result-box {
        background: #f0f4ff;
        border-left: 4px solid #4f72d9;
        padding: 0.8rem 1rem;
        border-radius: 6px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_tif_channels(uploaded_file):
    """Load a multi-channel TIFF and return (dapi, bcd) as uint8 arrays."""
    data = tifffile.imread(uploaded_file)
    # Handle (C, H, W), (H, W, C), or single 2D
    if data.ndim == 3:
        if data.shape[0] <= 4:          # (C, H, W)
            ch1, ch2 = data[0], data[1]
        else:                            # (H, W, C)
            ch1, ch2 = data[:, :, 0], data[:, :, 1]
    elif data.ndim == 4:                 # (Z, C, H, W) or similar – take first Z
        ch1, ch2 = data[0, 0], data[0, 1]
    else:
        st.error("Unexpected image dimensions. Expected a 2-channel TIFF.")
        return None, None

    def to_uint8(arr):
        arr = arr.astype(np.float32)
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-9)
        return (arr * 255).astype(np.uint8)

    return to_uint8(ch1), to_uint8(ch2)


def auto_threshold(dapi_clahe):
    """Otsu-based auto threshold (mirrors MATLAB graythresh)."""
    return float(filters.threshold_otsu(dapi_clahe) / 255.0)


def process_image(dapi_raw, bcd_raw, threshold, n_bins=50):
    """
    Full MATLAB pipeline reimplemented in Python.
    Returns a dict of intermediate images + the final profile DataFrame.
    """
    results = {}

    # 1. CLAHE (adapthisteq)
    dapi_clahe = exposure.equalize_adapthist(dapi_raw, clip_limit=0.03)  # float [0,1]
    results["dapi_clahe"] = (dapi_clahe * 255).astype(np.uint8)

    # 2. Binarize
    mask = dapi_clahe > threshold
    results["mask"] = mask.astype(np.uint8) * 255

    # 3. Find largest connected region (largest embryo)
    labeled, _ = nd_label(mask)
    props = measure.regionprops(labeled)
    if not props:
        st.error("No regions found. Try lowering the threshold.")
        return None
    largest = max(props, key=lambda p: p.area)

    nmask = np.zeros_like(mask, dtype=bool)
    nmask[labeled == largest.label] = True
    results["nmask"] = nmask.astype(np.uint8) * 255

    # 4. Rotate to align embryo horizontally
    theta = -largest.orientation * 180 / np.pi
    dapi_rot  = transform.rotate(dapi_raw,  theta, preserve_range=True).astype(np.uint8)
    bcd_rot   = transform.rotate(bcd_raw,   theta, preserve_range=True).astype(np.uint8)
    nmask_rot = transform.rotate(nmask.astype(np.float32), theta) > 0.5

    # 5. Crop to embryo bounding box (via edge of rotated mask)
    bw_edge = feature.canny(nmask_rot.astype(np.float32))
    rows_with_edge = np.where(bw_edge.any(axis=1))[0]
    cols_with_edge = np.where(bw_edge.any(axis=0))[0]
    if rows_with_edge.size == 0 or cols_with_edge.size == 0:
        st.error("Could not find embryo edges after rotation. Check threshold.")
        return None
    r0, r1 = rows_with_edge.min(), rows_with_edge.max()
    c0, c1 = cols_with_edge.min(), cols_with_edge.max()
    dapi_crop = dapi_rot[r0:r1, c0:c1]
    bcd_crop  = bcd_rot[r0:r1, c0:c1]
    results["dapi_crop"] = dapi_crop
    results["bcd_crop"]  = bcd_crop

    # 6. Find nuclear (top) edge from cropped DAPI via Canny
    dapi_edge = feature.canny(dapi_crop.astype(np.float64) / 255.0, sigma=2)
    cols_with_edge2 = np.where(dapi_edge.any(axis=0))[0]
    if cols_with_edge2.size == 0:
        st.error("Could not detect nuclear edge in cropped image.")
        return None

    m1 = cols_with_edge2
    n1 = np.array([np.where(dapi_edge[:, c] > 0)[0].min() for c in m1], dtype=float)

    # 7. LOWESS-style smoothing of the edge (mirrors MATLAB smooth(..., 0.07, 'rloess'))
    win = max(5, int(0.07 * len(m1)) | 1)   # odd window
    win = win if win % 2 == 1 else win + 1
    if len(n1) > win:
        n2 = savgol_filter(n1, window_length=win, polyorder=2)
    else:
        n2 = n1.copy()

    # 8. Compute midline normals and sample Bcd intensity (50 relative bins)
    gama    = np.arctan(np.gradient(n2))
    radius  = 10
    cx      = np.round(m1 - np.sin(gama) * radius).astype(int)
    cy      = np.round(n2 + np.cos(gama) * radius).astype(int)

    # Clip to image bounds
    H, W    = bcd_crop.shape
    cx      = np.clip(cx, 4, W - 5)
    cy      = np.clip(cy, 4, H - 5)

    EL      = m1.max() - m1.min() + 1
    L       = max(1, EL // n_bins)

    def sample_bcd(ix, iy):
        patch = bcd_crop[iy-4:iy+5, ix-4:ix+5].astype(float)
        return patch.mean() if patch.size > 0 else 0.0

    centroidx1, centroidy1, z = [], [], []
    for j in range(n_bins):
        idx = min(int(0.5*EL - (n_bins+1)/2*L + j*L), len(cx)-1)
        idx = max(0, idx)
        centroidx1.append(cx[idx])
        centroidy1.append(cy[idx])
        z.append(sample_bcd(cx[idx], cy[idx]))

    centroidx1 = np.array(centroidx1)
    centroidy1 = np.array(centroidy1)
    z          = np.array(z)

    # Overlay figure
    bcd_rgb = np.stack([bcd_crop] * 3, axis=-1)
    results["overlay_m1_n2"]    = (m1, n2)
    results["overlay_cx_cy"]    = (centroidx1, centroidy1)
    results["bcd_crop_rgb"]     = bcd_rgb

    # 9. Build relative profile DataFrame (matches Excel output)
    rel_x = (centroidx1 - m1.min()) / EL    # 0→1
    df = pd.DataFrame({
        "AP_Position": rel_x * 100,           # 0→100 %  (matches R norm_length)
        "Intensity":   z
    })
    results["profile"] = df
    return results


def exponential_model(x, A, lam, B):
    return A * np.exp(-x / lam) + B


def fit_and_plot(df):
    """Fit exponential decay and return a Plotly figure."""
    x = df["AP_Position"].values
    y = df["Intensity"].values

    try:
        p0   = [y.max() - y.min(), 30.0, y.min()]
        popt, _ = curve_fit(exponential_model, x, y, p0=p0,
                            maxfev=10000, method="lm")
        A, lam, B = popt
        y_fit = exponential_model(x, *popt)
        fit_ok = True
    except Exception as e:
        st.warning(f"Exponential fit did not converge: {e}")
        y_fit  = np.zeros_like(y)
        A = lam = B = float("nan")
        fit_ok = False

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Raw gradient (line)",
            "Raw gradient (points)",
            "Gradient + exponential fit (line)",
            "Gradient + exponential fit (points)"
        )
    )

    for col, mode in [(1, "lines"), (2, "markers")]:
        fig.add_trace(go.Scatter(x=x, y=y, mode=mode,
                                 name="Data", line=dict(color="#2563eb"),
                                 marker=dict(color="#2563eb")), row=1, col=col)

    for col, mode in [(1, "lines"), (2, "markers")]:
        fig.add_trace(go.Scatter(x=x, y=y, mode=mode,
                                 name="Data", showlegend=False,
                                 line=dict(color="#2563eb"),
                                 marker=dict(color="#2563eb")), row=2, col=col)
        if fit_ok:
            fig.add_trace(go.Scatter(x=x, y=y_fit, mode="lines",
                                     name="Exp. fit" if col == 1 else None,
                                     showlegend=(col == 1),
                                     line=dict(color="#dc2626", dash="solid")),
                          row=2, col=col)

    fig.update_xaxes(title_text="Position (%)")
    fig.update_yaxes(title_text="Bicoid concentration")
    fig.update_layout(height=620, title_text="Bicoid Gradient Analysis",
                      font=dict(family="sans-serif"),
                      template="plotly_white")

    return fig, dict(A=A, lambda_=lam, B=B, fit_ok=fit_ok)


# ── UI ────────────────────────────────────────────────────────────────────────

st.title("🔬 Bicoid Gradient Analyzer")
st.caption("Confocal image → threshold mask → edge contour → gradient profile → exponential fit")

# ── Sidebar: controls ─────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Parameters")
    uploaded = st.file_uploader("Upload .tif confocal image", type=["tif", "tiff"])

    st.divider()
    auto_thresh = st.checkbox("Auto threshold (Otsu)", value=True)
    manual_thresh = st.slider("Manual threshold", 0.01, 0.99, 0.24, 0.01,
                               disabled=auto_thresh,
                               help="Equivalent to MATLAB imbinarize threshold")
    n_bins = st.slider("Number of sampling bins", 20, 100, 50, 5,
                       help="Bins along AP axis for gradient sampling")

    st.divider()
    run_btn = st.button("▶  Run Analysis", type="primary", use_container_width=True)
    st.caption("Processing runs in your browser session on Streamlit's server.")

# ── Main panel ────────────────────────────────────────────────────────────────
if not uploaded:
    st.info("👈 Upload a 2-channel TIFF (Channel 1 = DAPI, Channel 2 = Bicoid) in the sidebar to get started.")
    st.stop()

# Load image once
@st.cache_data(show_spinner="Loading image…")
def cached_load(file_bytes):
    buf = io.BytesIO(file_bytes)
    return load_tif_channels(buf)

dapi_raw, bcd_raw = cached_load(uploaded.read())
if dapi_raw is None:
    st.stop()

# Show raw channels
col1, col2 = st.columns(2)
with col1:
    st.subheader("Channel 1 — DAPI")
    st.image(dapi_raw, use_column_width=True, clamp=True)
with col2:
    st.subheader("Channel 2 — Bicoid")
    st.image(bcd_raw, use_column_width=True, clamp=True)

# Determine threshold
if auto_thresh:
    clahe_preview = exposure.equalize_adapthist(dapi_raw, clip_limit=0.03)
    threshold = auto_threshold(clahe_preview)
    st.sidebar.info(f"Auto threshold: **{threshold:.3f}**")
else:
    threshold = manual_thresh

if not run_btn:
    st.info(f"Threshold set to **{threshold:.3f}**. Press **▶ Run Analysis** to process.")
    st.stop()

# ── Run pipeline ──────────────────────────────────────────────────────────────
with st.spinner("Processing image…"):
    res = process_image(dapi_raw, bcd_raw, threshold, n_bins=n_bins)

if res is None:
    st.stop()

# ── Intermediate results ──────────────────────────────────────────────────────
st.subheader("Processing Steps")
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.caption("CLAHE enhanced DAPI")
    st.image(res["dapi_clahe"], use_column_width=True, clamp=True)
with c2:
    st.caption(f"Binary mask (thresh={threshold:.3f})")
    st.image(res["mask"], use_column_width=True, clamp=True)
with c3:
    st.caption("Largest embryo mask")
    st.image(res["nmask"], use_column_width=True, clamp=True)
with c4:
    st.caption("Cropped Bicoid channel")
    st.image(res["bcd_crop"], use_column_width=True, clamp=True)

# Overlay: sampling points on BCD image
st.subheader("Sampling Points on Bicoid Image")
bcd_rgb = res["bcd_crop_rgb"].copy()
m1, n2  = res["overlay_m1_n2"]
cx, cy  = res["overlay_cx_cy"]

# Draw edge trace (red dots)
for i in range(0, len(m1), max(1, len(m1) // 500)):
    rr, cc = int(np.clip(n2[i], 0, bcd_rgb.shape[0]-1)), int(np.clip(m1[i], 0, bcd_rgb.shape[1]-1))
    bcd_rgb[max(0,rr-1):rr+2, max(0,cc-1):cc+2] = [220, 50, 50]

# Draw sampling points (blue dots)
for x_s, y_s in zip(cx, cy):
    rr, cc = int(np.clip(y_s, 0, bcd_rgb.shape[0]-1)), int(np.clip(x_s, 0, bcd_rgb.shape[1]-1))
    bcd_rgb[max(0,rr-2):rr+3, max(0,cc-2):cc+3] = [50, 100, 220]

st.image(bcd_rgb, use_column_width=True, caption="Red = nuclear edge contour  |  Blue = Bcd sampling points")

# ── Profile + fit ─────────────────────────────────────────────────────────────
st.subheader("Gradient Profile & Exponential Fit")
df = res["profile"]

fig, fit_params = fit_and_plot(df)
st.plotly_chart(fig, use_container_width=True)

if fit_params["fit_ok"]:
    fa, fb, fc = st.columns(3)
    fa.metric("A (amplitude)", f"{fit_params['A']:.1f}")
    fb.metric("λ (length scale, %)", f"{fit_params['lambda_']:.2f}")
    fc.metric("B (background)", f"{fit_params['B']:.1f}")
    st.caption("Fit model: **Intensity = A · e^(–position / λ) + B**")

# ── Downloads ─────────────────────────────────────────────────────────────────
st.subheader("Download Results")

excel_buf = io.BytesIO()
df.to_excel(excel_buf, index=False)
excel_buf.seek(0)

# Zip: Excel + fit params
zip_buf = io.BytesIO()
with zipfile.ZipFile(zip_buf, "w") as zf:
    zf.writestr("Bcd_profile_rel.xlsx", excel_buf.getvalue())
    if fit_params["fit_ok"]:
        params_txt = (
            f"Exponential fit: A * exp(-x / lambda) + B\n"
            f"A        = {fit_params['A']:.6f}\n"
            f"lambda   = {fit_params['lambda_']:.6f}\n"
            f"B        = {fit_params['B']:.6f}\n"
        )
        zf.writestr("fit_parameters.txt", params_txt)
zip_buf.seek(0)

col_a, col_b = st.columns(2)
col_a.download_button("📥 Download Excel profile", excel_buf.getvalue(),
                      file_name="Bcd_profile_rel.xlsx",
                      mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
col_b.download_button("📦 Download all results (.zip)", zip_buf.getvalue(),
                      file_name="bicoid_results.zip", mime="application/zip")
