"""
STEP 4 - Turn the list of transactions into insights.

Four jobs:
  1. categorize()        -> run the ML model on every merchant
  2. find_anomalies()    -> flag unusually large spends (IQR / box-plot rule)
  3. forecast_next_month -> predict next month's spending (Linear Regression)
  4. make_insights()     -> plain-English summary sentences
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

MODEL_PATH = "model/category_model.joblib"
CONFIDENCE_THRESHOLD = 0.50   # below this, we say "Others" instead of guessing


def load_model():
    """Load the saved model. If it's missing or was saved with a different
    scikit-learn version, simply train it again (takes a couple of seconds)."""
    from train_model import train_and_save
    if os.path.exists(MODEL_PATH):
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("error")      # treat version warnings as failure
                return joblib.load(MODEL_PATH)
        except Exception:
            pass
    return train_and_save(verbose=False)


# ---------------------------------------------------------------------------
# 1. Categorize
# ---------------------------------------------------------------------------
def categorize(df, model):
    df = df.copy()
    df["category"] = "Income"
    df["confidence"] = 1.0
    debits = df["type"] == "Debit"
    if debits.any():
        names = df.loc[debits, "merchant"]
        probs = model.predict_proba(names)              # one probability per category
        best = probs.argmax(axis=1)
        conf = probs.max(axis=1)
        cats = np.where(conf >= CONFIDENCE_THRESHOLD, model.classes_[best], "Others")
        df.loc[debits, "category"] = cats
        df.loc[debits, "confidence"] = conf.round(2)
    df["month"] = df["date"].dt.to_period("M").astype(str)
    return df


# ---------------------------------------------------------------------------
# 2. Anomalies (unusual spends)
# ---------------------------------------------------------------------------
def find_anomalies(df):
    """
    IQR rule (the same rule a box plot uses), applied inside each category:
        Q1 = 25th percentile, Q3 = 75th percentile, IQR = Q3 - Q1
        unusual if amount > Q3 + 1.5 * IQR
    Why per category? Rs 3,000 is normal for Shopping but very odd for Food.
    Why IQR and not average? One huge value pulls the average up and can hide
    itself; percentiles are not affected much by one extreme value.
    """
    spends = df[df["type"] == "Debit"]
    flagged = []
    for cat, group in spends.groupby("category"):
        if len(group) < 5:          # too few transactions to judge what "normal" is
            continue
        q1, q3 = group["amount"].quantile([0.25, 0.75])
        limit = q3 + 1.5 * (q3 - q1)
        odd = group[group["amount"] > limit].copy()
        odd["normal_upto"] = round(limit)
        odd["times_median"] = (odd["amount"] / group["amount"].median()).round(1)
        flagged.append(odd)
    if not flagged:
        return pd.DataFrame()
    cols = ["date", "merchant", "category", "amount", "normal_upto", "times_median"]
    return pd.concat(flagged)[cols].sort_values("amount", ascending=False)


# ---------------------------------------------------------------------------
# 3. Forecast
# ---------------------------------------------------------------------------
def forecast_next_month(df):
    """
    Fit a straight line through monthly totals: spend = a * month_number + b.
    Linear Regression finds the a and b that fit best. Then we put in the next
    month number to get a prediction.

    Big one-off spends (anomalies) are removed first so a single laptop
    purchase doesn't make the model think every month will be expensive.
    """
    spends = df[df["type"] == "Debit"]
    anomalies = find_anomalies(df)
    if not anomalies.empty:
        spends = spends.drop(index=anomalies.index, errors="ignore")

    monthly = spends.groupby("month")["amount"].sum()
    if len(monthly) < 3:
        return None   # need at least 3 months to see a trend

    X = np.arange(len(monthly)).reshape(-1, 1)       # 0, 1, 2, ...
    y = monthly.values
    model = LinearRegression().fit(X, y)
    prediction = max(0.0, float(model.predict([[len(monthly)]])[0]))

    next_month = (pd.Period(monthly.index[-1]) + 1).strftime("%Y-%m")
    trend = pd.Series(model.predict(X), index=monthly.index)

    # Per-category forecast: same idea, one small line per category
    by_cat = {}
    table = spends.pivot_table(index="month", columns="category", values="amount",
                               aggfunc="sum", fill_value=0)
    for cat in table.columns:
        m = LinearRegression().fit(X[: len(table)], table[cat].values)
        by_cat[cat] = max(0.0, float(m.predict([[len(table)]])[0]))

    return {
        "history": monthly,
        "trend": trend,
        "next_month": next_month,
        "prediction": prediction,
        "monthly_change": float(model.coef_[0]),   # the slope "a": change per month
        "by_category": pd.Series(by_cat).sort_values(ascending=False),
    }


# ---------------------------------------------------------------------------
# 4. Plain-English insights
# ---------------------------------------------------------------------------
def make_insights(df, forecast, anomalies):
    tips = []
    spends = df[df["type"] == "Debit"]
    income = df.loc[df["type"] == "Credit", "amount"].sum()
    total = spends["amount"].sum()
    if spends.empty:
        return ["No spending transactions found."]

    by_cat = spends.groupby("category")["amount"].sum().sort_values(ascending=False)
    top, top_amt = by_cat.index[0], by_cat.iloc[0]
    tips.append(f"Your biggest spending category is **{top}** at Rs {top_amt:,.0f} "
                f"({top_amt / total:.0%} of all spending).")

    monthly = spends.groupby("month")["amount"].sum()
    if len(monthly) >= 2:
        last, prev = monthly.iloc[-1], monthly.iloc[-2]
        change = (last - prev) / prev if prev else 0
        word = "more" if change > 0 else "less"
        tips.append(f"In {monthly.index[-1]} you spent Rs {last:,.0f}, "
                    f"{abs(change):.0%} {word} than the month before.")

    if income > 0:
        rate = (income - total) / income
        if rate >= 0:
            tips.append(f"You saved about **{rate:.0%}** of your income over this period "
                        f"(income Rs {income:,.0f}, spending Rs {total:,.0f}).")
        else:
            tips.append(f"You spent **Rs {total - income:,.0f} more than you earned** "
                        f"over this period (income Rs {income:,.0f}, spending Rs {total:,.0f}).")

    if forecast:
        direction = "rising" if forecast["monthly_change"] > 0 else "falling"
        tips.append(f"Spending is {direction} by about Rs {abs(forecast['monthly_change']):,.0f} "
                    f"per month. Expected spend for {forecast['next_month']}: "
                    f"**Rs {forecast['prediction']:,.0f}**.")

    if not anomalies.empty:
        a = anomalies.iloc[0]
        tips.append(f"{len(anomalies)} unusual transaction(s) found. The largest was "
                    f"Rs {a['amount']:,.0f} at {a['merchant']} ({a['category']}), "
                    f"about {a['times_median']}x a normal {a['category']} spend.")

    food = by_cat.get("Food & Dining", 0)
    if food / total > 0.25:
        tips.append("Food & Dining is over a quarter of your spending. "
                    "Cutting two delivery orders a week could make a real difference.")
    return tips


# ---------------------------------------------------------------------------
# 5. Budgets
# ---------------------------------------------------------------------------
def budget_status(df, budgets, month):
    """
    Compare one month's spending with the user's budget for each category.
    Status: Over budget (>100%), Close to limit (>=80%), On track.
    """
    spent = (df[(df["type"] == "Debit") & (df["month"] == month)]
             .groupby("category")["amount"].sum())
    rows = []
    for cat, limit in budgets.items():
        s = float(spent.get(cat, 0))
        pct = s / limit if limit else 0
        status = "Over budget" if pct > 1 else "Close to limit" if pct >= 0.8 else "On track"
        rows.append({"category": cat, "budget": limit, "spent": s,
                     "remaining": limit - s, "used": pct, "status": status})
    return pd.DataFrame(rows).sort_values("used", ascending=False) if rows else pd.DataFrame()


# ---------------------------------------------------------------------------
# 6. Recurring payments (subscriptions)
# ---------------------------------------------------------------------------
def find_recurring(df, min_months=3, max_variation=0.10):
    """
    A payment is treated as a subscription when the same merchant:
      - is paid in at least 3 different months, and
      - about once per month: average gap between payments is 25-35 days, and
      - for almost the same amount every time.

    "Almost the same amount" is measured with the COEFFICIENT OF VARIATION:
        CV = standard deviation / mean
    Netflix 649, 649, 649  -> CV = 0      -> subscription
    Zomato 230, 610, 145   -> CV ~ 0.6    -> not a subscription
    We allow up to 10% (0.10) so small price changes still count.
    """
    spends = df[df["type"] == "Debit"].copy()
    if spends.empty:
        return pd.DataFrame()
    # "CAFE COFFEE DAY" and "CAFECOFFEEDAY" should count as the same merchant
    spends["key"] = spends["merchant"].str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
    rows = []
    for _, g in spends.groupby("key"):
        months = g["month"].nunique()
        if months < min_months:
            continue
        avg_gap = g["date"].sort_values().diff().dt.days.mean()
        if not 25 <= avg_gap <= 35:
            continue
        cv = g["amount"].std(ddof=0) / g["amount"].mean()
        if cv > max_variation:
            continue
        last = g["date"].max()
        rows.append({
            "merchant": g["merchant"].mode()[0],
            "category": g["category"].mode()[0],
            "monthly_amount": round(g["amount"].mean()),
            "months_paid": months,
            "last_paid": last.date(),
            "next_expected": (last + pd.Timedelta(days=round(avg_gap))).date(),
            "yearly_cost": round(g["amount"].mean() * 12),
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("monthly_amount", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    from sms_parser import parse_many
    with open("data/sample_sms.txt", encoding="utf-8") as f:
        df, _ = parse_many(f.read())
    df = categorize(df, load_model())
    print(df["category"].value_counts().to_string(), "\n")
    anomalies = find_anomalies(df)
    print("Anomalies:\n", anomalies.to_string(), "\n")
    fc = forecast_next_month(df)
    print("Forecast:", fc["next_month"], round(fc["prediction"]))
    print(fc["by_category"].round().to_string(), "\n")
    for t in make_insights(df, fc, anomalies):
        print("-", t)
