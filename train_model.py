"""
STEP 3 - Train the machine learning model that guesses a merchant's category.

The idea in one line:
    "ZOMATO" -> Food & Dining,   "BANSAL MEDICAL STORE" -> Health & Fitness

How it works (2 parts, joined in a Pipeline):

  1. TF-IDF on character n-grams  (turns text into numbers)
     A computer can't read words, so we break each name into small pieces.
     "SWEETS" -> "sw", "we", "ee", "swe", "wee", "eet", ...
     Using pieces instead of whole words means "BANSALSWEETS" (no space, from a
     UPI ID) still contains "sweet" and gets recognised.
     TF-IDF gives each piece a score: high if it is common in this name but
     rare across all names (so useful pieces like "pharm" matter more than "a").

  2. Logistic Regression  (the classifier)
     Learns a weight for every piece for every category, e.g. "pharm" pushes
     strongly towards Health. For a new name it adds up the weights and gives a
     probability for each category. We pick the highest one.

Run:  python train_model.py
"""

import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

MODEL_PATH = "model/category_model.joblib"
TRAIN_PATH = "data/training_data.csv"
CORRECTIONS_PATH = "data/user_corrections.csv"   # filled by the app when you fix a category


def make_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True)),
        ("clf", LogisticRegression(max_iter=2000, C=5)),
    ])


def load_data():
    data = pd.read_csv(TRAIN_PATH)
    if os.path.exists(CORRECTIONS_PATH):
        fixes = pd.read_csv(CORRECTIONS_PATH)
        fixes["group"] = "USER:" + fixes["merchant"]
        # repeat each correction a few times so one fix is strong enough to matter
        data = pd.concat([data] + [fixes] * 5, ignore_index=True)
    return data


def fair_test(data, label):
    """
    Each merchant appears in several spellings (ZOMATO, zomato@ybl ...).
    If ZOMATO is in training and zomato@ybl in testing, the test is too easy.
    GroupShuffleSplit keeps all rows of a group on the same side, so the test
    only has shops/brands the model has NEVER seen.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=7)
    tr, te = next(splitter.split(data, data["category"], data["group"]))
    model = make_pipeline().fit(data["merchant"].iloc[tr], data["category"].iloc[tr])
    pred = model.predict(data["merchant"].iloc[te])
    acc = accuracy_score(data["category"].iloc[te], pred)
    print(f"{label}: {acc:.1%}")
    return data["category"].iloc[te], pred


def train_and_save(verbose=True):
    data = load_data()
    final = make_pipeline().fit(data["merchant"], data["category"])
    os.makedirs("model", exist_ok=True)
    joblib.dump(final, MODEL_PATH)
    if verbose:
        print(f"Saved trained model to {MODEL_PATH} ({len(data)} rows)")
    return final


def main():
    data = load_data()
    print(f"Training rows: {len(data)}\n{data['category'].value_counts().to_string()}\n")

    # Test 1: local shops whose owner name was never seen (e.g. "BANSAL SWEETS")
    local = data[data["group"].str.startswith("LOCAL:")]
    y_true, y_pred = fair_test(local, "Accuracy on NEW local shops (unseen owner names)")
    print(classification_report(y_true, y_pred, zero_division=0))

    # Test 2: brand names never seen (e.g. a new app called "XYZPAY")
    brands = data[data["group"].str.startswith("BRAND:")]
    fair_test(brands, "Accuracy on NEW brand names (no category word in the name)")
    print("  -> Low is expected: nothing in 'NETFLIX' says Entertainment.")
    print("     That's why the app lets you correct a category and re-train.\n")

    final = train_and_save()

    demo = ["BANSAL SWEETS", "mittalchemist", "KHURANA GARMENTS", "GROVER PETROL PUMP",
            "DHILLON COACHING CENTRE", "BAJWA CINEMAS", "SWIGGY", "XYZPAY"]
    for name, cat, p in zip(demo, final.predict(demo), final.predict_proba(demo).max(axis=1)):
        print(f"  {name:26s} -> {cat:20s} ({p:.0%} sure)")


if __name__ == "__main__":
    main()
