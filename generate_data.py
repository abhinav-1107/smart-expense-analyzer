"""
STEP 1 - Create the data this project needs.

We create two things:
  1. data/training_data.csv  -> merchant names with the correct category.
                                The ML model learns from this file.
  2. data/sample_sms.txt     -> 6 months of realistic bank / UPI SMS messages.
                                This is the "user's input" we analyse in the demo.

Why make our own data? Real bank SMS are private, so no public dataset exists
for Indian bank SMS. We generate realistic ones using the actual formats
that banks like HDFC, SBI, ICICI, Axis and Kotak use.

Run:  python generate_data.py
"""

import csv
import os
import random
from datetime import date, timedelta

random.seed(42)  # same "random" data every time -> results are repeatable

# ---------------------------------------------------------------------------
# 1. Known brands for each category
# ---------------------------------------------------------------------------
BRANDS = {
    "Food & Dining": ["ZOMATO", "SWIGGY", "DOMINOS PIZZA", "MCDONALDS", "KFC", "STARBUCKS",
                      "HALDIRAMS", "BIKANERVALA", "CAFE COFFEE DAY", "SUBWAY", "BURGER KING",
                      "PIZZA HUT", "CHAAYOS", "SAGAR RATNA", "WOW MOMO", "BEHROUZ BIRYANI"],
    "Groceries": ["BIGBASKET", "BLINKIT", "ZEPTO", "DMART", "RELIANCE FRESH", "JIOMART",
                  "SPENCERS", "MORE SUPERMARKET", "EASYDAY", "NATURES BASKET", "SWIGGY INSTAMART",
                  "AMAZON FRESH", "STAR BAZAAR", "VISHAL MEGA MART"],
    "Travel & Transport": ["UBER", "OLA", "RAPIDO", "IRCTC", "INDIGO", "MAKEMYTRIP", "REDBUS",
                           "INDIAN OIL", "HP PETROL", "BHARAT PETROLEUM", "FASTAG", "GOIBIBO",
                           "AIR INDIA", "CLEARTRIP", "IXIGO"],
    "Shopping": ["AMAZON", "FLIPKART", "MYNTRA", "AJIO", "MEESHO", "NYKAA", "DECATHLON",
                 "LIFESTYLE", "WESTSIDE", "CROMA", "RELIANCE DIGITAL", "PANTALOONS", "ZARA",
                 "H AND M", "TATA CLIQ", "BEWAKOOF"],
    "Bills & Recharge": ["AIRTEL", "JIO", "VI RECHARGE", "PSPCL", "BSNL", "TATA PLAY",
                         "ACT FIBERNET", "INDANE GAS", "LIC PREMIUM", "HDFC ERGO", "DISH TV",
                         "BHARAT GAS"],
    "Entertainment": ["NETFLIX", "SPOTIFY", "BOOKMYSHOW", "PVR CINEMAS", "INOX", "HOTSTAR",
                      "PRIME VIDEO", "YOUTUBE PREMIUM", "STEAM", "SONYLIV", "TIMEZONE",
                      "DISTRICT", "ZEE5", "PLAYSTATION STORE"],
    "Health & Fitness": ["APOLLO PHARMACY", "PHARMEASY", "TATA 1MG", "NETMEDS", "MEDPLUS",
                         "FORTIS HOSPITAL", "MAX HEALTHCARE", "DR LAL PATHLABS", "CULT FIT",
                         "GOLDS GYM", "SRL DIAGNOSTICS", "PRACTO"],
    "Education": ["UDEMY", "COURSERA", "UNACADEMY", "BYJUS", "PHYSICSWALLAH", "UPGRAD",
                  "LINKEDIN LEARNING", "SIMPLILEARN", "GREAT LEARNING", "DATACAMP",
                  "UNIVERSITY FEES", "SCHOOL FEES"],
}

# ---------------------------------------------------------------------------
# 2. Generic shop words. These teach the model to handle LOCAL shops it has
#    never seen, e.g. "BANSAL SWEETS" -> Food because of the word "SWEETS".
# ---------------------------------------------------------------------------
GENERIC = {
    "Food & Dining": ["RESTAURANT", "CAFE", "DHABA", "SWEETS", "BAKERY", "FOOD CORNER",
                      "BIRYANI HOUSE", "PIZZERIA", "KITCHEN", "TEA STALL", "JUICE BAR"],
    "Groceries": ["KIRANA STORE", "GENERAL STORE", "SUPERMARKET", "PROVISION STORE",
                  "DAIRY", "FRUITS AND VEGETABLES", "GROCERY", "MART"],
    "Travel & Transport": ["PETROL PUMP", "FUELS", "FILLING STATION", "TRAVELS", "TAXI SERVICE",
                           "TOURS", "AUTO SERVICE", "PARKING"],
    "Shopping": ["GARMENTS", "FASHION", "ELECTRONICS", "FOOTWEAR", "MOBILE STORE",
                 "CLOTH HOUSE", "BOUTIQUE", "GIFT SHOP", "WATCH CO"],
    "Bills & Recharge": ["BROADBAND", "ELECTRICITY BILL", "TELECOM", "MOBILE RECHARGE",
                         "WATER BILL", "GAS AGENCY", "INSURANCE", "DTH RECHARGE"],
    "Entertainment": ["CINEMAS", "GAMING ZONE", "MULTIPLEX", "AMUSEMENT PARK", "BOWLING",
                      "EVENTS", "CLUB"],
    "Health & Fitness": ["MEDICAL STORE", "PHARMACY", "HOSPITAL", "CLINIC", "DIAGNOSTICS",
                         "GYM", "CHEMIST", "DENTAL CARE", "PATH LAB", "FITNESS"],
    "Education": ["ACADEMY", "COACHING CENTRE", "BOOK DEPOT", "SCHOOL", "INSTITUTE",
                  "STATIONERY", "TUITION", "COLLEGE", "CLASSES"],
}

# Shop-owner style names used to build local shop names for TRAINING
TRAIN_NAMES = ["SHARMA", "GUPTA", "SINGH", "VERMA", "AGGARWAL", "KUMAR", "JAIN", "MALHOTRA",
               "KAPOOR", "CHAWLA", "SETHI", "ARORA", "GILL", "SHREE", "NEW", "ROYAL", "OM",
               "SAI", "KRISHNA", "GANESH", "LAXMI", "CITY", "MODERN", "STAR"]

# Different names ONLY used in the sample SMS, so the demo shows the model
# handling shop names it truly never saw during training.
DEMO_NAMES = ["BANSAL", "MITTAL", "KHURANA", "DHILLON", "BAJWA", "GROVER"]

UPI_HANDLES = ["paytm", "ybl", "okaxis", "oksbi", "icici", "upi", "okhdfcbank"]


def to_vpa(name):
    """'BANSAL SWEETS' -> 'bansalsweets@okaxis' (a UPI ID)."""
    return name.lower().replace(" ", "") + "@" + random.choice(UPI_HANDLES)


def variants(name):
    """The same merchant appears in SMS in many shapes. Create a few of them."""
    return [
        name,
        name.replace(" ", ""),                    # SBI style: no spaces
        to_vpa(name).split("@")[0].upper(),       # from a UPI ID
        name + " PVT LTD",
        "PAY*" + name.replace(" ", ""),          # card payment gateway style
        name + " " + random.choice(["CHANDIGARH", "MOHALI", "ZIRAKPUR", "DELHI", "ONLINE"]),
    ]


def build_training_data(path):
    rows = []
    for category, brands in BRANDS.items():
        for brand in brands:
            for v in variants(brand):
                rows.append((v, category, "BRAND:" + brand))   # 3rd column = group (for fair testing)
    for category, words in GENERIC.items():
        for word in words:
            for owner in random.sample(TRAIN_NAMES, 6):
                shop = f"{owner} {word}"
                for v in variants(shop)[:3]:
                    rows.append((v, category, "LOCAL:" + owner))
    random.shuffle(rows)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["merchant", "category", "group"])
        w.writerows(rows)
    return len(rows)


# ---------------------------------------------------------------------------
# 3. Realistic bank SMS templates (debits)
# ---------------------------------------------------------------------------
def sms_debit(amount, d, merchant):
    acc = random.choice(["4521", "7788", "1290"])
    ref = random.randint(10**11, 10**12 - 1)
    amt = f"{amount:.2f}"
    templates = [
        f"Sent Rs.{amt} From HDFC Bank A/C *{acc} To {to_vpa(merchant)} On {d:%d/%m/%y} "
        f"Ref {ref} Not You? Call 18002586161/SMS BLOCK UPI to 7308080808",
        f"Dear UPI user A/C X{acc} debited by {amount:.1f} on date {d:%d%b%y} trf to "
        f"{merchant} Refno {ref}. If not u? call 1800111109. -SBI",
        f"INR {amount:,.2f} spent using ICICI Bank Card XX{acc} on {d:%d-%b-%y} at {merchant}. "
        f"Avl Limit: INR {random.randint(20000, 90000):,}.00. If not you, call 1800 2662.",
        f"Rs {amt} debited from A/c no. XX{acc} on {d:%d-%m-%Y} at {merchant}. "
        f"Avl Bal Rs {random.randint(5000, 60000)}.50. Not you? SMS BLOCKALL to 919951860002 - Axis Bank",
        f"Rs.{amt} paid from Kotak Bank a/c XX{acc} to {to_vpa(merchant)} on {d:%d-%m-%y}. "
        f"UPI Ref:{ref}. Not you, https://kotak.com/fraud",
    ]
    return random.choice(templates)


def sms_credit(amount, d, payer):
    acc = random.choice(["4521", "7788"])
    return random.choice([
        f"Your A/c XX{acc} is credited with Rs.{amount:.2f} on {d:%d-%m-%y} by NEFT from {payer}. "
        f"Avl Bal Rs.{random.randint(20000, 90000)}.00 -PNB",
        f"Rs.{amount:.2f} credited to HDFC Bank A/c XX{acc} on {d:%d-%m-%y} from VPA "
        f"{to_vpa(payer)} (UPI {random.randint(10**11, 10**12 - 1)})",
    ])


NOISE = [
    "482913 is your OTP for txn of Rs.2,499.00 at AMAZON on ICICI Bank Card XX7788. Valid for 10 mins. Do not share.",
    "Pre-approved personal loan of Rs.5,00,000 credited instantly! Apply now: bit.ly/xyzloan T&C",
    "Your Airtel bill of Rs.499 is due on 15-08-26. Pay now to avoid late fee.",
    "Congratulations! You have won cashback offer upto Rs.100 on your next recharge. Click here.",
    "Dear Customer, your KYC is pending. Update today to continue banking services. -HDFC Bank",
]

# How often each category appears per month and its typical amount range (Rs)
SPEND_PATTERN = {
    "Food & Dining":      (9, 120, 650),
    "Groceries":          (5, 250, 1800),
    "Travel & Transport": (6, 80, 900),
    "Shopping":           (3, 400, 3500),
    "Bills & Recharge":   (3, 199, 1600),
    "Entertainment":      (3, 149, 800),
    "Health & Fitness":   (2, 150, 1200),
    "Education":          (1, 449, 3500),
}


SUBSCRIPTIONS = [            # (merchant, monthly amount, day of month)
    ("NETFLIX", 649, 5),
    ("SPOTIFY", 119, 12),
    ("JIO", 349, 20),
    ("CULT FIT", 1499, 2),
]


def demo_merchant(category):
    """70% a known brand, 30% a local shop with a name the model never saw."""
    if random.random() < 0.7:
        subs = {s[0] for s in SUBSCRIPTIONS}
        return random.choice([b for b in BRANDS[category] if b not in subs])
    return f"{random.choice(DEMO_NAMES)} {random.choice(GENERIC[category])}"


def build_sample_sms(path):
    lines = []
    for month in range(4, 10):  # April to September 2026
        # salary / stipend on the 1st
        lines.append(sms_credit(45000, date(2026, month, 1), "ACME SOLUTIONS"))
        if random.random() < 0.5:
            lines.append(sms_credit(random.choice([500, 1000, 1500]),
                                    date(2026, month, random.randint(5, 25)), "RAHUL KUMAR"))
        growth = 1 + (month - 4) * 0.06  # spending slowly rises -> forecast has a trend
        for category, (count, lo, hi) in SPEND_PATTERN.items():
            for _ in range(random.randint(count - 1, count + 1)):
                d = date(2026, month, random.randint(1, 28))
                amount = round(random.uniform(lo, hi) * growth)
                lines.append(sms_debit(amount, d, demo_merchant(category)))
        # Fixed monthly subscriptions (same amount, about the same day every month).
        # The "Subscriptions" page should detect these automatically.
        for merchant, amount, day in SUBSCRIPTIONS:
            lines.append(sms_debit(amount, date(2026, month, day + random.randint(0, 1)), merchant))
    # A few unusually large purchases - the anomaly detector should catch these
    lines.append(sms_debit(18999, date(2026, 7, 14), "CROMA"))
    lines.append(sms_debit(4850, date(2026, 8, 22), "ZOMATO"))
    lines.append(sms_debit(9200, date(2026, 9, 3), "INDIGO"))
    lines.extend(NOISE)  # junk messages the parser must ignore
    random.shuffle(lines)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return len(lines)


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    n1 = build_training_data("data/training_data.csv")
    n2 = build_sample_sms("data/sample_sms.txt")
    print(f"Created data/training_data.csv with {n1} labeled rows")
    print(f"Created data/sample_sms.txt with {n2} SMS messages")
