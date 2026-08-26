# Tourism Analytics ML — Streamlit App

An interactive dashboard for the Bangladesh Tourism Analytics ML project:
EDA charts, model performance, a live "would recommend / rating" predictor,
and business insights — all in one hostable Streamlit app.

## What's included

```
.
├── app.py                     # the whole app (single entrypoint)
├── requirements.txt            # pinned, tested dependency versions
├── .streamlit/config.toml      # theme + server settings
├── src/
│   ├── preprocessing.py        # cleaning, feature engineering, encoding
│   └── modeling.py             # feature/target split helpers used at inference time
├── data/
│   └── tourism_reviews.csv     # source dataset (420 reviews)
└── outputs/
    ├── models/                 # trained .pkl models (classifiers, regressors, label encoder)
    └── figures/                # the 13 pre-generated EDA / model charts
```

The app loads the already-trained models and pre-rendered charts — it does
**not** retrain anything at startup, so it launches in a couple of seconds.
The one exception is the live prediction page: a new record you type in is
run through the *same* preprocessing → feature-engineering → encoding
pipeline used during training, then scored by whichever trained model you pick.

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL Streamlit prints (typically `http://localhost:8501`).

## Deploy it (free, ~2 minutes) — Streamlit Community Cloud

1. Push this folder to a **public GitHub repo** (or a private one on a paid plan).
   Keep the folder structure as-is — `app.py` must stay at the repo root, and
   `data/`, `outputs/`, `src/` must stay alongside it.
2. Go to **[share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.
3. Click **"New app"**, pick the repo/branch, and set the main file path to `app.py`.
4. Click **Deploy**. Streamlit Cloud installs `requirements.txt` automatically
   and gives you a public `https://<your-app>.streamlit.app` URL.

No secrets or API keys are needed — everything the app uses (data + models)
is bundled in the repo.

## Alternative hosts

The app is a standard Streamlit app, so it also runs unmodified on:
- **Hugging Face Spaces** (choose the "Streamlit" SDK, push this folder as the Space repo)
- **Render / Railway / Fly.io** — use a start command of
  `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
- **Docker** — a minimal Dockerfile:
  ```dockerfile
  FROM python:3.12-slim
  WORKDIR /app
  COPY . .
  RUN pip install --no-cache-dir -r requirements.txt
  EXPOSE 8501
  CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
  ```

## Notes on the data/model files

- Model files (`outputs/models/*.pkl`) total a few MB and are fine to commit
  directly to git. If you retrain and the files grow much larger, consider
  [Git LFS](https://git-lfs.com/).
- `requirements.txt` pins the exact scikit-learn/xgboost versions the models
  were pickled with (`scikit-learn==1.8.0`, `xgboost==3.4.1`) — keep these in
  sync if you retrain with different versions, since scikit-learn pickles are
  not always forward/backward compatible across versions.
- To retrain from scratch instead of using the bundled `.pkl` files, the
  original pipeline scripts (`preprocessing.py`, `eda.py`, `modeling.py`,
  `inference.py`, `main_pipeline.py`) from the source project can be dropped
  into `src/` and run with `python3 main_pipeline.py` from inside `src/`.
