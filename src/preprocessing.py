"""
PHASE 2: DATA PREPROCESSING
=============================
Loads the raw tourism reviews dataset, handles missing values with
column-appropriate strategies, engineers new features, and encodes
categorical variables for modeling.
"""

import pandas as pd
import numpy as np
import re

# Small, dependency-free positive/negative lexicon used for a rule-based
# sentiment score. This avoids requiring heavyweight NLP libraries (nltk /
# textblob) that may not be pre-installed, while still giving a genuine
# text-derived signal for modeling.
POSITIVE_WORDS = {
    "love", "loved", "great", "amazing", "beautiful", "comfortable", "clean",
    "friendly", "helpful", "good", "best", "excellent", "peaceful", "calm",
    "stunning", "relaxing", "cool", "nice", "wonderful", "perfect", "enjoy",
    "enjoyed", "worth", "recommend", "fresh", "quiet", "affordable", "spacious"
}
NEGATIVE_WORDS = {
    "bad", "poor", "dirty", "rude", "overpriced", "overcharging", "noisy",
    "crowded", "crowd", "worst", "terrible", "broken", "unclean", "smell",
    "smelly", "slow", "expensive", "rough", "maintained", "delay", "delayed",
    "trash", "litter", "littering", "unsafe", "waste", "problem", "issue",
    "complain", "complaint", "disappoint", "disappointed", "annoying"
}


def simple_sentiment_score(text: str) -> float:
    """Rule-based polarity score in [-1, 1] based on lexicon word overlap."""
    if not isinstance(text, str) or text.strip() == "":
        return 0.0
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if not words:
        return 0.0
    pos = sum(1 for w in words if w in POSITIVE_WORDS)
    neg = sum(1 for w in words if w in NEGATIVE_WORDS)
    if pos + neg == 0:
        return 0.0
    return (pos - neg) / (pos + neg)


def load_data(path: str) -> pd.DataFrame:
    """PHASE 2.1 — Load the raw dataset."""
    df = pd.read_csv(path)
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    PHASE 2.2 — Impute missing values with strategies appropriate to
    each column's type and role:

    - Numeric (age, trip_duration_days): median imputation (robust to outliers)
    - Nominal categorical with real "unknown" meaning (season, home_city,
      persona, preferred_categories, preferred_budget, travel_companion,
      accommodation_type, stayed_in_hotel): filled with an explicit
      'Unknown' / 'Not specified' category rather than dropped, since
      missingness itself can be informative (e.g. day-trippers naturally
      have no hotel_name).
    - Free-text fields (bad_thing, suggestion, hotel_review): filled with
      empty string so downstream text/sentiment features degrade gracefully
      to neutral (0) instead of crashing.
    - would_recommend (target for classification): rows with a missing
      target are dropped, since we cannot train/evaluate on them.
    """
    df = df.copy()

    # Target column: drop rows with missing label — cannot be imputed safely
    df = df.dropna(subset=["would_recommend"]).reset_index(drop=True)

    # Numeric columns -> median imputation
    for col in ["age", "trip_duration_days"]:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)

    # Categorical columns -> explicit 'Unknown' bucket
    categorical_unknown_cols = [
        "visited_season", "home_city", "persona", "preferred_categories",
        "preferred_budget", "travel_companion", "accommodation_type",
        "stayed_in_hotel",
    ]
    for col in categorical_unknown_cols:
        df[col] = df[col].fillna("Unknown")

    # hotel_name: many are missing because the traveler did a day trip
    # (no accommodation) -> fill with 'No Hotel'
    df["hotel_name"] = df["hotel_name"].fillna("No Hotel")

    # Free-text fields -> empty string (neutral sentiment, zero length)
    for col in ["bad_thing", "suggestion", "hotel_review", "liked_most"]:
        df[col] = df[col].fillna("")

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    PHASE 2.3 — Feature engineering:
    - Extract date components from review_date
    - Derive text-based features: sentiment scores, text length, word counts
    - Category counts (preferred_categories can contain multiple tags)
    - Binary flags and simple interaction features
    """
    df = df.copy()

    # --- Date features -----------------------------------------------
    df["review_date_parsed"] = pd.to_datetime(
        df["review_date"], format="mixed", errors="coerce"
    )
    df["review_month"] = df["review_date_parsed"].dt.month
    df["review_year"] = df["review_date_parsed"].dt.year
    df["review_dayofweek"] = df["review_date_parsed"].dt.dayofweek
    df["review_is_weekend"] = df["review_dayofweek"].isin([5, 6]).astype(int)
    # Fill any dates that failed to parse with the mode month/year
    df["review_month"] = df["review_month"].fillna(df["review_month"].mode()[0]).astype(int)
    df["review_year"] = df["review_year"].fillna(df["review_year"].mode()[0]).astype(int)

    # --- Sentiment / text features ------------------------------------
    df["liked_most_sentiment"] = df["liked_most"].apply(simple_sentiment_score)
    df["bad_thing_sentiment"] = df["bad_thing"].apply(simple_sentiment_score)
    df["hotel_review_sentiment"] = df["hotel_review"].apply(simple_sentiment_score)
    # Overall sentiment: liked_most is positive framing, bad_thing negative framing
    df["net_sentiment_score"] = (
        df["liked_most_sentiment"] - df["bad_thing_sentiment"] + df["hotel_review_sentiment"]
    )

    for col in ["liked_most", "bad_thing", "suggestion", "hotel_review"]:
        df[f"{col}_word_count"] = df[col].apply(lambda x: len(str(x).split()))
        df[f"{col}_char_count"] = df[col].apply(lambda x: len(str(x)))

    df["has_hotel_review"] = (df["hotel_review_char_count"] > 0).astype(int)
    df["has_suggestion"] = (df["suggestion_char_count"] > 0).astype(int)

    # --- Category counts ------------------------------------------------
    # preferred_categories may hold a single tag or comma/slash separated tags
    def count_categories(val):
        if not isinstance(val, str) or val == "Unknown" or val.strip() == "":
            return 0
        parts = re.split(r"[,/;]", val)
        return len([p for p in parts if p.strip() != ""])

    df["preferred_categories_count"] = df["preferred_categories"].apply(count_categories)

    # --- Simple derived / interaction features --------------------------
    df["age_group"] = pd.cut(
        df["age"], bins=[0, 18, 25, 35, 50, 100],
        labels=["Under 18", "18-25", "26-35", "36-50", "50+"]
    ).astype(str)

    df["trip_duration_bucket"] = pd.cut(
        df["trip_duration_days"], bins=[0, 1, 3, 7, 30],
        labels=["Day trip", "Short (2-3d)", "Medium (4-7d)", "Long (8d+)"]
    ).astype(str)

    df["stayed_in_hotel_flag"] = (df["stayed_in_hotel"] == "Yes").astype(int)

    df["reviews_per_destination"] = df.groupby("destination_id")["destination_id"].transform("count")
    df["reviews_per_persona"] = df.groupby("persona")["persona"].transform("count")

    # Rating deviation from that destination's average (signals over/under performance)
    dest_avg_rating = df.groupby("destination_id")["rating"].transform("mean")
    df["rating_vs_destination_avg"] = df["rating"] - dest_avg_rating

    return df


def encode_categoricals(df: pd.DataFrame, categorical_cols, ohe_max_unique=15):
    """
    PHASE 2.4 — Encode categorical variables.
    - Low-cardinality columns (<= ohe_max_unique unique values): one-hot encode
    - High-cardinality columns (e.g. home_city, hotel_name): frequency/target-free
      label encode via category codes to avoid dimensionality blow-up
    Returns the encoded dataframe and a dict describing how each column was encoded.
    """
    df = df.copy()
    encoding_report = {}

    for col in categorical_cols:
        n_unique = df[col].nunique()
        if n_unique <= ohe_max_unique:
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=False)
            df = pd.concat([df, dummies], axis=1)
            df.drop(columns=[col], inplace=True)
            encoding_report[col] = f"One-Hot Encoded ({n_unique} categories)"
        else:
            df[col] = df[col].astype("category").cat.codes
            encoding_report[col] = f"Label/Frequency Encoded ({n_unique} categories, high-cardinality)"

    return df, encoding_report


def preprocess_pipeline(raw_csv_path: str):
    """Runs the full Phase 2 pipeline and returns (raw_df, clean_df)."""
    raw_df = load_data(raw_csv_path)
    df = handle_missing_values(raw_df)
    df = engineer_features(df)
    return raw_df, df


if __name__ == "__main__":
    raw, clean = preprocess_pipeline("../data/tourism_reviews.csv")
    print("Raw shape:", raw.shape)
    print("Clean shape (post feature engineering):", clean.shape)
    print("\nMissing values remaining:\n", clean.isnull().sum().sum())
