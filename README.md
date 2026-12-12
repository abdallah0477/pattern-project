# HAR activity classifier: Streamlit demo

Deploy branch for Streamlit Community Cloud. It holds only what the app needs; the full project (training,
research, reports, API, Docker) is on `main`.

The app runs the **robust model** (`models/model_robust.pkl`, T4 C_ens): an equal-weight SVM + XGBoost
ensemble trained on devices A + B (7,209 labelled rows plus calibration augmentation). Missing, infinite or
implausible values are flagged and filled in from the 10 most similar training rows before classification.
Each row is predicted on its own, with the same rules as `infer.py`.

Inputs:
- **Sample files**: several `1.csv`, `2.csv`, … files with one 561-feature row each (the `infer.py` format);
  download the predictions as `results.txt`.
- **One table of rows**: one CSV with a row per sample (header `0`…`560`, optional `target`/`label` column
  for accuracy, or no header). A labelled example from device B is built in.
- **Paste a row**: 561 values; shows the class probabilities.

## Deploy on Streamlit Community Cloud
1. share.streamlit.io → **Create app** → *Deploy a public app from GitHub*.
2. Repository: this repo, branch `streamlit-app`, main file `streamlit_app.py`.
3. **Advanced settings** → Python version **3.12** (the model was saved with these exact library versions).
4. Deploy. The first build installs `requirements.txt` (a few minutes).

## Run locally
```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run streamlit_app.py
```

## Files
| Path | Purpose |
|---|---|
| `streamlit_app.py` | the app |
| `infer.py` | shared CSV parsing and value-cleaning rules (same file as on `main`) |
| `src/` | model runtime and preprocessing needed to load the pickle |
| `models/model_robust.pkl` | the fitted model (46 MB) |
| `examples/` | 12 labelled device-B rows and one sample file in the `infer.py` format |
