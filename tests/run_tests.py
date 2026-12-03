"""
Functional tests for Smart Expense Analyzer (27 checks).

Run from the project folder:   python tests/run_tests.py

It uses a throwaway database, so your real accounts and data are not touched.
Groups: SMS parsing, ML categorisation, accounts/security, storage, analysis.
"""
import json, os, sys, tempfile
from datetime import date
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import pandas as pd
import database as db, sms_parser as sp
from analyzer import (categorize, load_model, find_anomalies, find_recurring,
                      forecast_next_month, budget_status)

db.DB_PATH = os.path.join(tempfile.mkdtemp(), "test.db")
results = []
def check(group, case, expected, actual):
    ok = expected == actual
    results.append({"group": group, "case": case, "expected": str(expected), "actual": str(actual), "pass": ok})

# 1. SMS parsing: one message per bank format + noise
P = [
 ("HDFC UPI", "Sent Rs.527.00 From HDFC Bank A/C *7788 To cafecoffeeday@upi On 03/08/26 Ref 595587826397 Not You? Call 18002586161",
  (527.0, "Debit", "CAFECOFFEEDAY", date(2026, 8, 3))),
 ("SBI UPI", "Dear UPI user A/C X4521 debited by 250.0 on date 17Aug26 trf to SWIGGY Refno 123456789012. If not u? call 1800111109. -SBI",
  (250.0, "Debit", "SWIGGY", date(2026, 8, 17))),
 ("ICICI card", "INR 1,299.00 spent using ICICI Bank Card XX4521 on 02-May-26 at REDBUS. Avl Limit: INR 22,559.00.",
  (1299.0, "Debit", "REDBUS", date(2026, 5, 2))),
 ("Axis account", "Rs 365.00 debited from A/c no. XX1290 on 11-07-2026 at CAFE COFFEE DAY. Avl Bal Rs 10619.50",
  (365.0, "Debit", "CAFE COFFEE DAY", date(2026, 7, 11))),
 ("Kotak UPI", "Rs.649.00 paid from Kotak Bank a/c XX7788 to netflix@ybl on 05-09-26. UPI Ref:123412341234.",
  (649.0, "Debit", "NETFLIX", date(2026, 9, 5))),
 ("Salary credit", "Your A/c XX4521 is credited with Rs.45000.00 on 01-09-26 by NEFT from ACME SOLUTIONS. Avl Bal Rs.52000.00 -PNB",
  (45000.0, "Credit", "ACME SOLUTIONS", date(2026, 9, 1))),
]
for name, sms, exp in P:
    r = sp.parse_sms(sms)
    check("SMS parsing", name, exp, (r["amount"], r["type"], r["merchant"], r["date"]) if r else None)
for name, sms in [("OTP message", "482913 is your OTP for txn of Rs.2,499.00 at AMAZON. Do not share."),
                  ("Loan offer", "Pre-approved personal loan of Rs.5,00,000 credited instantly! Apply now"),
                  ("KYC reminder", "Your KYC is pending. Complete it to avoid your account being debited.")]:
    check("SMS parsing", name + " ignored", None, sp.parse_sms(sms))

sample = open("data/sample_sms.txt", encoding="utf-8").read()
parsed, skipped = sp.parse_many(sample)
summary = {"sample_lines": len([l for l in sample.splitlines() if l.strip()]),
           "sample_parsed": len(parsed), "sample_skipped": skipped}

# 2. Categorisation
model = load_model()
names = ["BANSAL SWEETS", "MITTALCHEMIST", "GROVER PETROL PUMP", "DHILLON COACHING CENTRE", "XYZPAY"]
dfc = pd.DataFrame({"date": pd.to_datetime(["2026-09-01"] * 5), "amount": [100.0] * 5,
                    "type": ["Debit"] * 5, "merchant": names, "sms": [""] * 5})
out = categorize(dfc, model)
exp_c = ["Food & Dining", "Health & Fitness", "Travel & Transport", "Education", "Others"]
for n, e, (_, row) in zip(names, exp_c, out.iterrows()):
    check("Categorisation", n, e, row["category"])
    results[-1]["note"] = f"{row['confidence']:.0%} sure"

# 3. Accounts and security
db.init_db()
check("Accounts", "Weak password rejected", True, db.validate_signup("Test", "t@x.com", "abcdef", "abcdef") is not None)
check("Accounts", "Mismatched passwords rejected", True, db.validate_signup("Test", "t@x.com", "abc123", "abc124") is not None)
check("Accounts", "Invalid email rejected", True, db.validate_signup("Test", "not-an-email", "abc123", "abc123") is not None)
uid, err = db.create_user("Test User", "t@x.com", "abc123")
check("Accounts", "New account created", True, uid is not None)
check("Accounts", "Duplicate email blocked", True, db.create_user("Other", "T@X.com", "xyz789")[0] is None)
check("Accounts", "Correct password logs in", True, db.check_login("t@x.com", "abc123") is not None)
check("Accounts", "Wrong password refused", True, db.check_login("t@x.com", "abc124") is None)
import sqlite3
row = sqlite3.connect(db.DB_PATH).execute("SELECT password_hash FROM users WHERE id=?", (uid,)).fetchone()
check("Accounts", "Password not stored as plain text", True, "abc123" not in row[0])

# 4. Storage
cat = categorize(parsed, model)
added, dup = db.save_transactions(uid, cat, "test")
added2, dup2 = db.save_transactions(uid, cat, "test")
check("Storage", "All parsed sample SMS saved", len(parsed), added)
check("Storage", "Same SMS saved twice is skipped", (0, len(parsed)), (added2, dup2))
uid2, _ = db.create_user("Second", "s@x.com", "abc123")
check("Storage", "Second user sees none of first user's data", 0, len(db.load_transactions(uid2)))

# 4b. Bank statement CSV (50 payments + 2 salary credits)
st = sp.parse_statement_csv("data/sample_statement.csv")
check("Storage", "Bank statement: 50 payments read", 50, int((st["type"] == "Debit").sum()))

# 5. Analysis on the sample data
df = db.load_transactions(uid)
rec = find_recurring(df)
check("Analysis", "Subscriptions found", sorted(["CULT FIT", "JIO", "NETFLIX", "SPOTIFY"]), sorted(rec["merchant"].tolist()))
an = find_anomalies(df)
summary["anomalies"] = len(an)
summary["anomaly_examples"] = an.head(3)[["merchant", "category", "amount"]].to_dict("records") if len(an) else []
fc = forecast_next_month(df)
summary["forecast"] = {k: (round(v) if isinstance(v, (int, float)) else str(v)) for k, v in fc.items() if not hasattr(v, "shape")} if isinstance(fc, dict) else str(fc)[:200]
month = df["month"].max()
bs = budget_status(df, {"Food & Dining": 5000, "Shopping": 8000}, month)
summary["budget_month"] = month
summary["budget"] = bs.to_dict("records") if hasattr(bs, "to_dict") else str(bs)

passed = sum(r["pass"] for r in results)
print(f"{passed}/{len(results)} passed")
for r in results:
    print(("PASS" if r["pass"] else "FAIL"), "|", r["group"], "|", r["case"], "| exp", r["expected"], "| got", r["actual"], r.get("note", ""))
print("\nSample data summary:")
print(json.dumps(summary, indent=1, default=str))
