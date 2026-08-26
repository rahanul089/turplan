"""
Tourism Analytics ML — Streamlit App
=====================================
Interactive dashboard for the Bangladesh Tourism Analytics ML project:
EDA, model performance, live "would recommend / rating" prediction, and
business insights — all served from one Streamlit app.

Run locally:   streamlit run app.py
Deploy:        see README.md
"""

import os
import sys
import pickle
import datetime

import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------
# Paths (resolved relative to this file so the app works regardless of
# the working directory it's launched from — required for hosting)
# --------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
DATA_PATH = os.path.join(BASE_DIR, "data", "tourism_reviews.csv")
MODEL_DIR = os.path.join(BASE_DIR, "outputs", "models")
FIG_DIR = os.path.join(BASE_DIR, "outputs", "figures")

sys.path.insert(0, SRC_DIR)
from preprocessing import preprocess_pipeline, handle_missing_values, engineer_features, encode_categoricals
from modeling import build_model_matrix, get_feature_target_splits, DROP_COLS, CATEGORICAL_COLS

st.set_page_config(
    page_title="Tourism Analytics ML — Bangladesh",
    page_icon="🏞️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRIMARY = "#1B4332"
ACCENT = "#40916C"


# ======================================================================
# Cached loaders — data, trained artifacts, and derived reference columns
# ======================================================================
@st.cache_data(show_spinner=False)
def load_clean_data():
    raw_df, clean_df = preprocess_pipeline(DATA_PATH)
    return raw_df, clean_df


@st.cache_resource(show_spinner=False)
def load_reference_columns(_clean_df):
    """Rebuilds the exact feature-column layout the models were trained on,
    so a single new record can be one-hot-encoded and aligned consistently."""
    model_df, encoding_report = build_model_matrix(_clean_df)
    X, y_class, y_reg, le_ref = get_feature_target_splits(model_df)
    reference_columns_clf = list(X.columns)
    reference_columns_reg = [c for c in X.columns if c != "rating_vs_destination_avg"]
    return reference_columns_clf, reference_columns_reg, encoding_report


@st.cache_resource(show_spinner=False)
def load_models():
    def _load(name):
        with open(os.path.join(MODEL_DIR, name), "rb") as f:
            return pickle.load(f)

    models = {
        "clf_logreg": _load("classifier_logistic_regression.pkl"),
        "clf_rf": _load("classifier_random_forest.pkl"),
        "clf_gb": _load("classifier_gradient_boosting.pkl"),
        "clf_xgb": _load("classifier_xgboost.pkl"),
        "reg_rf": _load("regressor_random_forest_regressor.pkl"),
        "reg_gb": _load("regressor_gradient_boosting_regressor.pkl"),
        "label_encoder": _load("would_recommend_label_encoder.pkl"),
    }
    return models


def prepare_single_record(record: dict, reference_columns: list) -> pd.DataFrame:
    df = pd.DataFrame([record])
    df = handle_missing_values(df)
    df = engineer_features(df)
    model_df, _ = encode_categoricals(
        df.drop(columns=[c for c in DROP_COLS if c in df.columns]),
        CATEGORICAL_COLS,
    )
    model_df = model_df.select_dtypes(include=[np.number, "bool"]).astype(float)
    aligned = pd.DataFrame(columns=reference_columns)
    aligned = pd.concat([aligned, model_df], axis=0, ignore_index=True).fillna(0)
    aligned = aligned[reference_columns]
    return aligned


def run_prediction(record: dict, models: dict, ref_clf: list, ref_reg: list, clf_choice: str, reg_choice: str):
    X_clf = prepare_single_record(record, ref_clf)
    X_reg = prepare_single_record(record, ref_reg)

    clf = models[clf_choice]
    reg = models[reg_choice]
    le = models["label_encoder"]

    class_pred = clf.predict(X_clf)[0]
    class_proba = clf.predict_proba(X_clf)[0]
    class_label = le.inverse_transform([int(class_pred)])[0]
    rating_pred = float(np.clip(reg.predict(X_reg)[0], 1, 5))

    return {
        "predicted_would_recommend": class_label,
        "class_probabilities": dict(zip(le.classes_, np.round(class_proba, 3).tolist())),
        "predicted_rating": round(rating_pred, 2),
    }


# ======================================================================
# Sidebar navigation
# ======================================================================
st.sidebar.title("🏞️ Tourism Analytics ML")
st.sidebar.caption("Bangladesh Destinations · 420 tourist reviews")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Explore the Data", "Model Performance", "Predict a Review",
     "Submit & Analyze Review", "Insights & Recommendations"],
    label_visibility="collapsed",
)
st.sidebar.divider()
st.sidebar.markdown(
    "Built from an end-to-end ML pipeline: preprocessing → feature "
    "engineering → classification & regression → deployment."
)

raw_df, clean_df = load_clean_data()
ref_clf, ref_reg, encoding_report = load_reference_columns(clean_df)
models = load_models()


def fig(name, caption=None, **kwargs):
    path = os.path.join(FIG_DIR, f"{name}.png")
    if os.path.exists(path):
        st.image(path, caption=caption, **kwargs)
    else:
        st.warning(f"Missing figure: {name}.png")


# ======================================================================
# PAGE: Overview
# ======================================================================
if page == "Overview":
    st.title("Tourism Analytics ML — Bangladesh Destinations")
    st.markdown(
        "Turning 420 raw tourist reviews into decisions: will a visitor "
        "recommend a destination, what rating will they give, and what "
        "actually drives satisfaction."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reviews analyzed", f"{len(clean_df)}")
    c2.metric("Avg. rating", f"{clean_df['rating'].mean():.2f} / 5")
    c3.metric("Would recommend", f"{(clean_df['would_recommend'] == 'Yes').mean()*100:.1f}%")
    c4.metric("Engineered features", f"{len(ref_clf)}")

    st.divider()
    colA, colB = st.columns(2)
    with colA:
        st.subheader("What this app does")
        st.markdown(
            "- **Explore the Data** — the 8 EDA charts behind the project, "
            "with headline findings.\n"
            "- **Model Performance** — classification & regression results, "
            "confusion matrices, and feature importance.\n"
            "- **Predict a Review** — fill in a new review's details and get "
            "a live *would-recommend* prediction and *rating* estimate.\n"
            "- **Insights & Recommendations** — the business takeaways, "
            "traced back to the data."
        )
    with colB:
        st.subheader("Modeling snapshot")
        st.markdown(
            "| Task | Best model | Headline metric |\n"
            "|---|---|---|\n"
            "| Would recommend (3-class) | Random Forest | ~70–73% test accuracy vs. 33% random baseline |\n"
            "| Rating (1–5) | Gradient Boosting Regressor | R² ≈ 0.79, RMSE ≈ 0.47 |\n"
        )
        st.caption("Full metrics on the **Model Performance** page.")

    st.divider()
    st.subheader("Sample of the underlying data")
    st.dataframe(raw_df.head(10), use_container_width=True)

# ======================================================================
# PAGE: Explore the Data (EDA)
# ======================================================================
elif page == "Explore the Data":
    st.title("Exploratory Data Analysis")
    st.caption("All charts generated directly from the cleaned dataset (418 rows after removing 2 with a missing target).")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Ratings & Recommendations", "Personas & Seasonality", "Accommodation & Correlations", "Text Insights"]
    )

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            fig("01_rating_distribution", use_container_width=True)
            st.info("Ratings cluster at 3–4; mean **3.23 / 5**.")
        with c2:
            fig("02_would_recommend_distribution", use_container_width=True)
            st.info("**56.5% Yes**, with the remainder split across Maybe / No.")

    with tab2:
        fig("03_persona_distribution", use_container_width=True)
        st.info("*Chai & Chill* is the largest persona (71 reviews) — but see the Insights page for why that's a warning sign, not a win.")
        fig("04_seasonal_patterns", use_container_width=True)
        st.info("*Monsoon* is the most-visited season; *winter* rates highest at 3.33 average.")
        fig("08_persona_budget_heatmap", use_container_width=True)
        st.info("Satisfaction varies more by **persona** than by **budget tier**.")

    with tab3:
        fig("05_accommodation_preferences", use_container_width=True)
        st.info("*Mid-range Hotel* is most common; *Cottage* rates highest (3.49 avg); *Hostel* rates lowest (2.71 avg).")
        fig("06_correlation_heatmap", use_container_width=True)
        st.info("`rating_vs_destination_avg` and the engineered sentiment scores correlate most strongly with rating.")

    with tab4:
        fig("07_key_insights_wordfreq", use_container_width=True)
        st.markdown(
            "- **Liked most:** fresh tea/food, quiet atmosphere, architecture, water features.\n"
            "- **Complaints:** mostly minor (\"nothing major\"), then crowding and noise.\n"
            "- **Suggestions:** more benches, more trash bins, clearer entry info, better parking."
        )

# ======================================================================
# PAGE: Model Performance
# ======================================================================
elif page == "Model Performance":
    st.title("Model Performance")

    st.subheader("Classification — Would Recommend (Yes / Maybe / No)")
    st.caption("Baselines: random guess (3 classes) = 33% · majority-class (\"Yes\") = 56.5%")
    class_metrics = pd.DataFrame(
        {
            "Model": ["Logistic Regression", "Random Forest", "Gradient Boosting", "XGBoost"],
            "Test Accuracy": [0.726, 0.726, 0.726, 0.702],
            "Test F1 (weighted)": [0.724, 0.700, 0.724, 0.699],
            "Precision": [0.724, 0.700, 0.740, 0.710],
            "Recall": [0.726, 0.726, 0.726, 0.702],
            "5-Fold CV Accuracy": [0.687, 0.703, 0.699, 0.682],
        }
    )
    st.dataframe(class_metrics, use_container_width=True, hide_index=True)
    c1, c2 = st.columns(2)
    with c1:
        fig("10_classification_model_comparison", use_container_width=True)
    with c2:
        fig("09_confusion_matrices", use_container_width=True)
    st.info(
        "All four models clear both baselines comfortably. **Random Forest** has the most stable "
        "cross-validated accuracy; **Gradient Boosting** edges it out slightly on held-out F1/precision. "
        "All models most often confuse *Maybe* with *No* — the two closest sentiment bands."
    )

    st.divider()
    st.subheader("Regression — Rating Prediction (1–5)")
    reg_metrics = pd.DataFrame(
        {
            "Model": ["Random Forest Regressor", "Gradient Boosting Regressor"],
            "Test RMSE": [0.519, 0.467],
            "Test MAE": [0.341, 0.347],
            "Test R²": [0.744, 0.793],
            "5-Fold CV RMSE": [0.464, 0.446],
            "5-Fold CV R²": [0.747, 0.765],
        }
    )
    st.dataframe(reg_metrics, use_container_width=True, hide_index=True)
    fig("11_regression_model_comparison", use_container_width=True)
    st.info(
        "**Gradient Boosting Regressor** is the best rating predictor — it explains ~79% of rating "
        "variance on held-out data and predicts ratings within ~0.47 stars on average (RMSE)."
    )

    st.divider()
    st.subheader("Feature Importance")
    c1, c2 = st.columns(2)
    with c1:
        fig("12_feature_importance_classification", caption="Top drivers of Would-Recommend (Random Forest)", use_container_width=True)
    with c2:
        fig("13_feature_importance_regression", caption="Top drivers of predicted Rating (Random Forest)", use_container_width=True)
    st.info(
        "The single strongest signal isn't a structured field (season, budget, persona) — it's "
        "**how much a tourist had to say about what went wrong**. Long, detailed complaints predict "
        "both lower ratings and lower recommend-likelihood."
    )

# ======================================================================
# PAGE: Predict a Review (live inference)
# ======================================================================
elif page == "Predict a Review":
    st.title("Predict a Review")
    st.caption(
        "Fill in the details of a (real or hypothetical) tourist review. The same "
        "preprocessing → feature-engineering → encoding pipeline used in training runs "
        "on your input, then a chosen model predicts *would recommend* and *rating*."
    )

    def opts(col, fallback):
        vals = sorted([v for v in clean_df[col].dropna().unique().tolist() if v != "Unknown"])
        return vals if vals else fallback

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            destination_id = st.number_input(
                "Destination ID", min_value=1,
                max_value=int(clean_df["destination_id"].max()),
                value=int(clean_df["destination_id"].median()),
            )
            visited_season = st.selectbox("Visited season", opts("visited_season", ["winter", "summer", "monsoon"]))
            age = st.number_input("Age", min_value=10, max_value=90, value=29)
            home_city = st.selectbox("Home city", opts("home_city", ["Dhaka"]))
        with c2:
            persona = st.selectbox("Persona", opts("persona", ["Cloud Chaser"]))
            preferred_categories = st.text_input("Preferred categories (comma-separated)", value="hill")
            preferred_budget = st.selectbox("Preferred budget", opts("preferred_budget", ["low", "medium", "high"]))
            travel_companion = st.selectbox("Travel companion", opts("travel_companion", ["Family", "Friends", "Solo", "Partner"]))
        with c3:
            trip_duration_days = st.number_input("Trip duration (days)", min_value=1, max_value=30, value=3)
            stayed_in_hotel = st.selectbox("Stayed in hotel?", ["Yes", "No"])
            accommodation_type = st.selectbox("Accommodation type", opts("accommodation_type", ["Resort", "Mid-range Hotel", "Cottage", "Hostel", "Guest House", "Luxury Hotel"]))
            review_date = st.date_input("Review date", value=datetime.date.today())

        liked_most = st.text_area("What did they like most?", value="the cool weather and amazing views, very peaceful")
        bad_thing = st.text_area("What was the bad thing?", value="a bit crowded on weekends")
        suggestion = st.text_area("Suggestion for improvement", value="add more resting benches along the trail")
        hotel_review = st.text_area("Hotel review (optional)", value="Comfortable room, friendly staff, great view.")

        st.divider()
        cc1, cc2 = st.columns(2)
        with cc1:
            clf_choice = st.selectbox(
                "Classifier",
                ["clf_rf", "clf_gb", "clf_logreg", "clf_xgb"],
                format_func=lambda k: {
                    "clf_rf": "Random Forest",
                    "clf_gb": "Gradient Boosting",
                    "clf_logreg": "Logistic Regression",
                    "clf_xgb": "XGBoost",
                }[k],
                index=0,
            )
        with cc2:
            reg_choice = st.selectbox(
                "Regressor",
                ["reg_gb", "reg_rf"],
                format_func=lambda k: {"reg_gb": "Gradient Boosting Regressor", "reg_rf": "Random Forest Regressor"}[k],
                index=0,
            )

        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

    if submitted:
        record = {
            "user_id": 999999,
            "destination_id": int(destination_id),
            "visited_season": visited_season,
            "name_user": "Streamlit User",
            "age": age,
            "home_city": home_city,
            "persona": persona,
            "preferred_categories": preferred_categories,
            "preferred_budget": preferred_budget,
            "liked_most": liked_most,
            "bad_thing": bad_thing,
            "suggestion": suggestion,
            "travel_companion": travel_companion,
            "trip_duration_days": trip_duration_days,
            "review_date": review_date.strftime("%-m/%-d/%Y") if hasattr(review_date, "strftime") else str(review_date),
            "stayed_in_hotel": stayed_in_hotel,
            "accommodation_type": accommodation_type,
            "hotel_name": "Sample Hotel" if stayed_in_hotel == "Yes" else "No Hotel",
            "hotel_review": hotel_review,
            "rating": np.nan,
            "would_recommend": "Yes",  # placeholder only, so preprocessing doesn't drop the row
        }

        with st.spinner("Running the trained pipeline..."):
            result = run_prediction(record, models, ref_clf, ref_reg, clf_choice, reg_choice)

        st.divider()
        r1, r2 = st.columns(2)
        with r1:
            st.metric("Predicted: Would Recommend", result["predicted_would_recommend"])
            proba_df = pd.DataFrame(
                {"Class": list(result["class_probabilities"].keys()), "Probability": list(result["class_probabilities"].values())}
            ).sort_values("Probability", ascending=False)
            st.bar_chart(proba_df.set_index("Class"))
        with r2:
            st.metric("Predicted Rating", f"{result['predicted_rating']} / 5")
            st.progress(min(max(result["predicted_rating"] / 5, 0), 1))

# ======================================================================
# PAGE: Submit & Analyze Review (manual input -> live pipeline -> output)
# ======================================================================
elif page == "Submit & Analyze Review":
    st.title("Submit & Analyze a New Review")
    st.caption(
        "Manually enter a brand-new tourist review. It's pushed through the *exact* "
        "same three-stage pipeline used to train the models — missing-value handling → "
        "feature engineering → encoding — and every intermediate stage is shown below, "
        "followed by a live model prediction. Confirmed reviews are kept in a running "
        "session log with live aggregate stats and a CSV export."
    )

    if "submitted_reviews" not in st.session_state:
        st.session_state.submitted_reviews = []       # raw input dicts
        st.session_state.submitted_results = []        # prediction outputs

    def opts2(col, fallback):
        vals = sorted([v for v in clean_df[col].dropna().unique().tolist() if v != "Unknown"])
        return vals if vals else fallback

    with st.form("manual_review_form", clear_on_submit=False):
        st.subheader("1. Trip details")
        c1, c2, c3 = st.columns(3)
        with c1:
            m_destination_id = st.number_input(
                "Destination ID", min_value=1,
                max_value=int(clean_df["destination_id"].max()),
                value=int(clean_df["destination_id"].median()), key="m_dest",
            )
            m_visited_season = st.selectbox("Visited season", opts2("visited_season", ["winter", "summer", "monsoon"]), key="m_season")
            m_age = st.number_input("Age", min_value=10, max_value=90, value=27, key="m_age")
            m_home_city = st.selectbox("Home city", opts2("home_city", ["Dhaka"]), key="m_city")
        with c2:
            m_persona = st.selectbox("Persona", opts2("persona", ["Cloud Chaser"]), key="m_persona")
            m_preferred_categories = st.text_input("Preferred categories (comma-separated)", value="waterfall, hill", key="m_cats")
            m_preferred_budget = st.selectbox("Preferred budget", opts2("preferred_budget", ["low", "medium", "high"]), key="m_budget")
            m_travel_companion = st.selectbox("Travel companion", opts2("travel_companion", ["Family", "Friends", "Solo", "Partner"]), key="m_comp")
        with c3:
            m_trip_duration_days = st.number_input("Trip duration (days)", min_value=1, max_value=30, value=4, key="m_dur")
            m_stayed_in_hotel = st.selectbox("Stayed in hotel?", ["Yes", "No"], key="m_stay")
            m_accommodation_type = st.selectbox("Accommodation type", opts2("accommodation_type", ["Resort", "Mid-range Hotel", "Cottage", "Hostel", "Guest House", "Luxury Hotel"]), key="m_accom")
            m_review_date = st.date_input("Review date", value=datetime.date.today(), key="m_date")

        st.subheader("2. Free-text review")
        m_liked_most = st.text_area("What did they like most?", value="the waterfall trail was beautiful and peaceful", key="m_liked")
        m_bad_thing = st.text_area("What was the bad thing?", value="parking was limited and it got crowded by noon", key="m_bad")
        m_suggestion = st.text_area("Suggestion for improvement", value="add more signage and a proper parking area", key="m_sugg")
        m_hotel_review = st.text_area("Hotel review (optional)", value="Clean room, friendly staff, good breakfast.", key="m_hotel")

        st.subheader("3. Actual star rating given (optional, 1-5)")
        m_actual_rating = st.slider("Leave at 0 if unknown / not yet rated", min_value=0, max_value=5, value=0, key="m_rating")

        run_analysis = st.form_submit_button("▶ Run pipeline & analyze", type="primary", use_container_width=True)

    if run_analysis:
        manual_record = {
            "user_id": 900000 + len(st.session_state.submitted_reviews),
            "destination_id": int(m_destination_id),
            "visited_season": m_visited_season,
            "name_user": "Manual Entry",
            "age": m_age,
            "home_city": m_home_city,
            "persona": m_persona,
            "preferred_categories": m_preferred_categories,
            "preferred_budget": m_preferred_budget,
            "liked_most": m_liked_most,
            "bad_thing": m_bad_thing,
            "suggestion": m_suggestion,
            "travel_companion": m_travel_companion,
            "trip_duration_days": m_trip_duration_days,
            "review_date": m_review_date.strftime("%-m/%-d/%Y") if hasattr(m_review_date, "strftime") else str(m_review_date),
            "stayed_in_hotel": m_stayed_in_hotel,
            "accommodation_type": m_accommodation_type,
            "hotel_name": "Sample Hotel" if m_stayed_in_hotel == "Yes" else "No Hotel",
            "hotel_review": m_hotel_review,
            "rating": float(m_actual_rating) if m_actual_rating > 0 else np.nan,
            "would_recommend": "Yes",  # placeholder so the row survives preprocessing
        }

        with st.spinner("Running preprocessing → feature engineering → encoding → prediction..."):
            df_raw_row = pd.DataFrame([manual_record])
            df_clean_row = handle_missing_values(df_raw_row)
            df_eng_row = engineer_features(df_clean_row)
            result = run_prediction(manual_record, models, ref_clf, ref_reg, "clf_rf", "reg_gb")

        st.session_state.last_manual_record = manual_record
        st.session_state.last_manual_result = result
        st.session_state.last_manual_eng = df_eng_row

        st.divider()
        st.subheader("Pipeline output")

        t1, t2, t3 = st.tabs(["Step 1-2 · Cleaned & engineered features", "Step 3 · Prediction", "Raw input record"])

        with t1:
            st.caption("Missing-value handling ran first (nothing was missing here since every field was supplied), then feature engineering derived new columns from your text and trip details.")
            eng_cols = [
                "liked_most_sentiment", "bad_thing_sentiment", "hotel_review_sentiment", "net_sentiment_score",
                "liked_most_word_count", "bad_thing_word_count", "suggestion_word_count", "hotel_review_word_count",
                "preferred_categories_count", "age_group", "trip_duration_bucket",
                "review_month", "review_is_weekend", "stayed_in_hotel_flag",
            ]
            eng_view = df_eng_row[eng_cols].T.rename(columns={0: "value"})
            st.dataframe(eng_view, use_container_width=True)

            sc1, sc2 = st.columns(2)
            with sc1:
                sentiment_df = pd.DataFrame({
                    "component": ["Liked most", "Bad thing", "Hotel review", "Net"],
                    "score": [
                        df_eng_row["liked_most_sentiment"].iloc[0],
                        df_eng_row["bad_thing_sentiment"].iloc[0],
                        df_eng_row["hotel_review_sentiment"].iloc[0],
                        df_eng_row["net_sentiment_score"].iloc[0],
                    ],
                })
                st.markdown("**Rule-based sentiment scores** (lexicon overlap, range roughly -1 to 2)")
                st.bar_chart(sentiment_df.set_index("component"))
            with sc2:
                wc_df = pd.DataFrame({
                    "field": ["Liked most", "Bad thing", "Suggestion", "Hotel review"],
                    "words": [
                        df_eng_row["liked_most_word_count"].iloc[0],
                        df_eng_row["bad_thing_word_count"].iloc[0],
                        df_eng_row["suggestion_word_count"].iloc[0],
                        df_eng_row["hotel_review_word_count"].iloc[0],
                    ],
                })
                st.markdown("**Word counts per free-text field**")
                st.bar_chart(wc_df.set_index("field"))

        with t2:
            r1, r2 = st.columns(2)
            with r1:
                st.metric("Predicted: Would Recommend", result["predicted_would_recommend"])
                proba_df = pd.DataFrame(
                    {"Class": list(result["class_probabilities"].keys()), "Probability": list(result["class_probabilities"].values())}
                ).sort_values("Probability", ascending=False)
                st.bar_chart(proba_df.set_index("Class"))
                st.caption("Model: Random Forest classifier")
            with r2:
                st.metric("Predicted Rating", f"{result['predicted_rating']} / 5")
                st.progress(min(max(result["predicted_rating"] / 5, 0), 1))
                st.caption("Model: Gradient Boosting regressor")
                if m_actual_rating > 0:
                    diff = round(m_actual_rating - result["predicted_rating"], 2)
                    st.metric("Actual rating you entered", f"{m_actual_rating} / 5", delta=f"{diff:+.2f} vs. predicted")

        with t3:
            st.dataframe(df_raw_row.T.rename(columns={0: "value"}), use_container_width=True)

        st.divider()
        if st.button("💾 Add this review to the session log", use_container_width=True):
            log_record = dict(manual_record)
            log_record["predicted_would_recommend"] = result["predicted_would_recommend"]
            log_record["predicted_rating"] = result["predicted_rating"]
            st.session_state.submitted_reviews.append(log_record)
            st.success(f"Added. Session log now has {len(st.session_state.submitted_reviews)} review(s) — see below.")

    # ------------------------------------------------------------------
    # Running session log
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("Session log — reviews submitted this session")

    if not st.session_state.submitted_reviews:
        st.info("No reviews added yet. Run the pipeline above, then click **Add this review to the session log**.")
    else:
        log_df = pd.DataFrame(st.session_state.submitted_reviews)

        lc1, lc2, lc3, lc4 = st.columns(4)
        lc1.metric("Reviews logged", f"{len(log_df)}")
        lc2.metric("Avg. predicted rating", f"{log_df['predicted_rating'].mean():.2f} / 5")
        lc3.metric("Predicted 'Yes' rate", f"{(log_df['predicted_would_recommend'] == 'Yes').mean()*100:.1f}%")
        rated = log_df["rating"].dropna()
        lc4.metric("Avg. actual rating entered", f"{rated.mean():.2f} / 5" if len(rated) else "—")

        st.dataframe(
            log_df[[
                "destination_id", "visited_season", "persona", "accommodation_type",
                "trip_duration_days", "predicted_would_recommend", "predicted_rating", "rating",
            ]].rename(columns={"rating": "actual_rating_entered"}),
            use_container_width=True,
        )

        dl1, dl2 = st.columns([1, 1])
        with dl1:
            st.download_button(
                "⬇ Download session log as CSV",
                data=log_df.to_csv(index=False).encode("utf-8"),
                file_name="submitted_reviews_session.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with dl2:
            if st.button("🗑 Clear session log", use_container_width=True):
                st.session_state.submitted_reviews = []
                st.session_state.submitted_results = []
                st.rerun()

# ======================================================================
# PAGE: Insights & Recommendations
# ======================================================================
elif page == "Insights & Recommendations":
    st.title("Insights & Recommendations")

    st.subheader("Satisfaction breakdown")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**By persona (recommend rate):**")
        st.markdown(
            "Jungle Junkie 66.7% > Waterfall Hunter 65.5% > Off-Grid Wanderer 59.6% > "
            "Cloud Chaser 58.7% > Beach Baddie 53.8% > Street Food Explorer 53.3% > "
            "Heritage Nerd 47.6% > **Chai & Chill 46.5%**"
        )
        st.markdown("**By season (avg. rating):** winter 3.33 > monsoon 3.22 > summer 3.18")
    with c2:
        st.markdown(
            "**By accommodation (avg. rating):** Cottage 3.49 > Mid-range Hotel 3.36 > "
            "Luxury Hotel 3.25 > Resort 3.22 > Day trip 3.18 > Guest House 3.14 > **Hostel 2.71**"
        )
        st.markdown("**By budget tier (avg. rating):** low 3.26 ≈ medium 3.31 > **high 3.03**")

    st.divider()
    st.subheader("Actionable recommendations")
    st.markdown(
        "1. **Fix the Hostel segment first.** Hostels rate lowest by a full 0.4–0.7 points vs. every "
        "other accommodation type — the largest, cheapest-to-address satisfaction gap in the data.\n"
        "2. **Don't assume high-budget tourists are happiest.** High-budget travelers rate lowest of the "
        "three budget tiers (3.03 vs. 3.26–3.31) — likely an expectation/price mismatch worth auditing.\n"
        "3. **Invest in low-cost infrastructure, not big builds.** Benches, trash bins, signage, and "
        "parking are the top tourist-requested fixes and directly address the top complaint theme.\n"
        "4. **Re-engage the \"Chai & Chill\" persona.** It's the largest single persona group (~17% of "
        "reviews) but has the lowest satisfaction and recommend rate.\n"
        "5. **Use free-text length as an early-warning signal.** Complaint length is the top predictor of "
        "both low ratings and non-recommendation — flag unusually long complaints for manual follow-up.\n"
        "6. **Promote winter travel where possible.** Winter has strong visitation *and* the highest "
        "average rating — a natural marketing angle for shoulder-season demand smoothing."
    )
