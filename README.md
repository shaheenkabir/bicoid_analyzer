# Bicoid Gradient Analyzer

A web app that replaces your MATLAB + R confocal image analysis pipeline with a browser-based GUI. Upload a TIFF, adjust the threshold, and get the Bicoid gradient plot — all from a URL, with no installation needed for your collaborators.

---

## What this replaces

| Original | Replaced by |
|---|---|
| `protocol100_no_rot.mlx` (MATLAB) | Python — scikit-image, scipy, numpy |
| `Bcd_single_fit.R` (R / ggplot2) | Python — scipy curve_fit, plotly |

**Pipeline:** TIFF upload → CLAHE → threshold mask → largest embryo → rotate → crop → Canny edge → midline sampling → exponential fit → interactive plot + Excel download.

---

## Hosting options compared

| Option | Cost | Compute | Best for |
|---|---|---|---|
| **Streamlit Community Cloud** ✅ | Free | Streamlit's servers | Your case — 7-8 users, easy |
| Hugging Face Spaces | Free | HF servers | Also works, slightly more setup |
| Render.com free tier | Free | Render servers | Slower cold starts |
| Cloudflare Pages | Free | **None** — static only | ❌ Can't run Python |
| Local / Electron | Free | User's machine | If no internet access needed |

**Recommendation: Streamlit Community Cloud.** It's purpose-built for this exact use case.

---

## Deploy to Streamlit Community Cloud (free, ~10 minutes)

### Step 1 — Put the code on GitHub

1. Create a free account at [github.com](https://github.com) if you don't have one.
2. Click **New repository**, name it `bicoid-analyzer`, make it **Private** (so only your team can see it).
3. Upload these two files:
   - `app.py`
   - `requirements.txt`

   You can drag-and-drop them on the GitHub website under **Add file → Upload files**.

### Step 2 — Deploy on Streamlit Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with your GitHub account.
2. Click **New app**.
3. Choose your `bicoid-analyzer` repository, branch `main`, and set the main file path to `app.py`.
4. Click **Deploy**.
5. Wait ~2 minutes while it installs dependencies. You'll get a URL like:  
   `https://your-name-bicoid-analyzer.streamlit.app`

### Step 3 — Share with your team

- Send that URL to your 7–8 collaborators.
- They open it in a browser — no installation, no MATLAB, no R needed.
- Each session is independent; files they upload are not visible to others.

### Step 4 (optional) — Password protect it

In Streamlit Cloud, go to **App settings → Sharing** and add a password so only your team can access it. Free tier supports this.

---

## Run locally (for development / testing)

```bash
# 1. Install Python 3.10+ if you don't have it (python.org)

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run
streamlit run app.py
# Opens at http://localhost:8501
```

---

## How to use the app

1. **Upload** a 2-channel TIFF (Channel 1 = DAPI, Channel 2 = Bicoid).
2. **Threshold**: leave "Auto threshold (Otsu)" checked for a first pass. If the mask is wrong, uncheck it and drag the slider (same as changing `treshold = 0.24` in the MATLAB script).
3. **Bins**: default 50 matches the MATLAB code.
4. Click **▶ Run Analysis**.
5. Inspect the intermediate images (mask, edge, sampling points).
6. See the interactive gradient plot with exponential fit.
7. Download the Excel profile or the full results zip.

---

## Troubleshooting

**"No regions found"** → Lower the threshold. The DAPI channel isn't bright enough after CLAHE.

**"Could not detect nuclear edge"** → Try increasing the threshold slightly or check that Channel 1 is actually DAPI.

**"Exponential fit did not converge"** → The gradient profile may be noisy or non-exponential. The raw data plot is still shown and the Excel download still works.

**TIFF loads wrong channels** → Some microscopes save channels in a different order. If Bicoid looks like DAPI, open the TIFF in ImageJ first to confirm channel order.

---

## File structure

```
bicoid-analyzer/
├── app.py            ← Main application (everything is here)
└── requirements.txt  ← Python dependencies
```

---

## Notes on the Python ↔ MATLAB/R equivalences

| MATLAB/R | Python equivalent |
|---|---|
| `adapthisteq(DapiI)` | `skimage.exposure.equalize_adapthist` |
| `imbinarize(img, t)` | `img > t` (after CLAHE, values are 0–1) |
| `regionprops(..., "all")` | `skimage.measure.regionprops` |
| `imrotate(img, theta)` | `skimage.transform.rotate` |
| `edge(img, 'canny')` | `skimage.feature.canny` |
| `smooth(x, y, 0.07, 'rloess')` | `scipy.signal.savgol_filter` |
| `nlsLM(intensity ~ A*exp(-x/λ)+B)` | `scipy.optimize.curve_fit` with LM method |
| `ggplot + geom_line + geom_point` | `plotly` with 4-panel subplot |
