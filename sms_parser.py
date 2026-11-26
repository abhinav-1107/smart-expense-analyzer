r"""
STEP 2 - Read bank SMS and pull out the useful parts.

Input : one SMS, e.g.
        "Rs 365.00 debited from A/c no. XX1290 on 11-07-2026 at CAFE COFFEE DAY. Avl Bal ..."
Output: {"date": 2026-07-11, "amount": 365.0, "type": "Debit", "merchant": "CAFE COFFEE DAY"}

How? With REGULAR EXPRESSIONS (regex). A regex is a search pattern for text.
Example: r"rs\.?\s*([\d,]+\.?\d*)" means
         "the letters rs, maybe a dot, maybe spaces, then capture a number".
"""

import re
from datetime import datetime

import pandas as pd

# Messages containing these words are not transactions (OTPs, ads, reminders)
SKIP_WORDS = ["otp", "apply now", "pre-approved", "offer", "click", "kyc", "due on", "won "]

DEBIT_WORDS = ["debited", "spent", "paid", "sent", "withdrawn", "purchase"]
CREDIT_WORDS = ["credited", "received", "deposited"]

# --- Amount patterns, tried in order ---------------------------------------
AMOUNT_PATTERNS = [
    r"(?:rs\.?|inr|₹)\s*([\d,]+(?:\.\d{1,2})?)",                  # Rs.450.00 / INR 1,299.00
    r"(?:debited|credited)\s+(?:by|with|for)\s+([\d,]+(?:\.\d+)?)",  # SBI: debited by 250.0
]

# --- Date patterns + matching formats ---------------------------------------
DATE_PATTERNS = [
    r"\b(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b",       # 05-09-26, 05/09/2026
    r"\b(\d{1,2}-?[A-Za-z]{3}-?\d{2,4})\b",       # 07-Sep-26, 17Aug26
]
DATE_FORMATS = ["%d-%m-%y", "%d-%m-%Y", "%d/%m/%y", "%d/%m/%Y",
                "%d-%b-%y", "%d-%b-%Y", "%d%b%y", "%d%b%Y"]

# --- Merchant patterns, most specific first ----------------------------------
MERCHANT_PATTERNS = [
    r"\b(?:to|from)\s+(?:vpa\s+)?([\w.\-]+@[a-z]+)",                        # UPI ID: to zomato@ybl
    r"\btrf to\s+(.+?)\s+ref",                                              # SBI: trf to SWIGGY Refno
    r"\bat\s+(.+?)(?:\.\s|\s+on\s|\s+avl|$)",                               # card: at AMAZON.
    r"\bfrom\s+([a-z][a-z0-9 &.\-]+?)(?:\.\s|\s+avl|\s+on\s|\s*\(|$)",     # credit: from ACME LTD
]


def is_transaction(sms):
    text = sms.lower()
    if any(w in text for w in SKIP_WORDS):
        return False
    return any(w in text for w in DEBIT_WORDS + CREDIT_WORDS)


def find_type(sms):
    """Whichever keyword appears FIRST decides debit or credit."""
    text = sms.lower()
    positions = {}
    for w in DEBIT_WORDS:
        if w in text:
            positions[text.index(w)] = "Debit"
    for w in CREDIT_WORDS:
        if w in text:
            positions[text.index(w)] = "Credit"
    return positions[min(positions)] if positions else None


def find_amount(sms):
    for pattern in AMOUNT_PATTERNS:
        m = re.search(pattern, sms, re.IGNORECASE)
        if m:
            return float(m.group(1).replace(",", ""))
    return None


def find_date(sms):
    for pattern in DATE_PATTERNS:
        for found in re.findall(pattern, sms):
            for fmt in DATE_FORMATS:
                try:
                    return datetime.strptime(found, fmt).date()
                except ValueError:
                    continue
    return None


def clean_merchant(name):
    name = name.strip(" .-")
    if "@" in name:                     # UPI ID -> keep the part before @
        name = name.split("@")[0]
    name = re.sub(r"\d{4,}", "", name)  # remove long numbers
    return re.sub(r"\s+", " ", name).strip().upper() or "UNKNOWN"


def find_merchant(sms):
    for pattern in MERCHANT_PATTERNS:
        m = re.search(pattern, sms, re.IGNORECASE)
        if m:
            return clean_merchant(m.group(1))
    return "UNKNOWN"


def parse_sms(sms):
    """Return a dict for a transaction SMS, or None if it isn't one."""
    sms = sms.strip()
    if not sms or not is_transaction(sms):
        return None
    amount = find_amount(sms)
    if amount is None:
        return None
    return {
        "date": find_date(sms),
        "amount": amount,
        "type": find_type(sms),
        "merchant": find_merchant(sms),
        "sms": sms,
    }


def parse_many(text):
    """Parse a block of text with one SMS per line -> (DataFrame, skipped count)."""
    lines = [l for l in text.splitlines() if l.strip()]
    rows = [r for r in (parse_sms(l) for l in lines) if r]
    df = pd.DataFrame(rows, columns=["date", "amount", "type", "merchant", "sms"])
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df, len(lines) - len(rows)


def parse_statement_csv(file):
    """
    Optional second input: a bank statement CSV with columns
    Date, Description, Amount, Type (Debit/Credit).
    """
    raw = pd.read_csv(file)
    raw.columns = [c.strip().lower() for c in raw.columns]
    df = pd.DataFrame({
        "date": pd.to_datetime(raw["date"], dayfirst=True, errors="coerce"),
        "amount": pd.to_numeric(raw["amount"], errors="coerce").abs(),
        "type": raw["type"].str.strip().str.title() if "type" in raw else "Debit",
        "merchant": raw["description"].astype(str).map(clean_merchant),
        "sms": raw["description"].astype(str),
    })
    return df.dropna(subset=["date", "amount"]).sort_values("date").reset_index(drop=True)


if __name__ == "__main__":
    with open("data/sample_sms.txt", encoding="utf-8") as f:
        df, skipped = parse_many(f.read())
    print(df[["date", "amount", "type", "merchant"]].head(15).to_string())
    print(f"\nParsed {len(df)} transactions, skipped {skipped} non-transaction messages")
