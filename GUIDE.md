# Smart Expense Analyzer — Complete Guide

This guide explains the whole project in simple language: what it does, how to run it, how every file works, and what to say in your viva.

---

## 1. What the project does (say this first in the viva)

Most people in India get an SMS for every UPI payment, card swipe and bank transfer, but nobody reads them. This project is a **website** that turns those SMS into a personal finance dashboard.

A user **creates an account and logs in**, then adds their bank SMS (or a bank statement CSV, or types an expense by hand). The website:

1. **Reads** each SMS and pulls out the date, amount, debit/credit and merchant name (using regex).
2. **Categorizes** each spend (Food, Shopping, Travel...) using a **machine learning model**.
3. **Saves** everything to that user's account in a **database**.
4. **Tracks budgets**: you set a monthly limit per category and get alerts when you're close or over.
5. **Finds subscriptions** (Netflix, gym, recharges) automatically and shows their yearly cost.
6. **Finds unusual spends** that are much bigger than normal for that category (statistics: IQR rule).
7. **Forecasts** next month's spending (Linear Regression) and warns which budgets you're likely to cross.
8. **Learns from you**: if a category is wrong, you fix it and the model re-trains.

**Problem statement (one line):** Expense tracking apps need manual entry, so people give up. Bank SMS already contain every transaction, so spending can be tracked automatically.

---

## 2. How to run it (Windows)

1. Install **Python 3.10 or newer** from python.org (tick "Add Python to PATH" during install).
2. Unzip the project folder. Open the folder, click the address bar, type `cmd`, press Enter.
3. Install the libraries (one time only):
   ```
   pip install -r requirements.txt
   ```
4. Start the website:
   ```
   streamlit run app.py
   ```
   Your browser opens at `http://localhost:8501`.
5. Click **"Try the demo account"**, or create your own account.

**Demo account:** `demo@expense.com` / `demo1234`. It already has 6 months of sample data and some budgets set.

To stop the website, press `Ctrl + C` in the command window.

To start completely fresh (delete all accounts), delete the file `data/app.db`. It's created again on the next start, along with the demo account.

---

## 3. The website: all pages

```
Login / Sign-up page
        │  (after login)
        ▼
Sidebar menu ─┬─ 🏠 Dashboard
              ├─ ➕ Add transactions
              ├─ 🧾 Transactions
              ├─ 🎯 Budgets
              ├─ 🔁 Subscriptions
              ├─ ⚠️ Unusual spends
              ├─ 📈 Forecast
              ├─ 👤 Profile
              └─ 🚪 Log out
```

| Page | What's on it |
|---|---|
| **Login / Sign up** | Left: app name and 4 feature highlights. Right: a card with two tabs, **Log in** (email + password) and **Create account** (name, email, password, confirm password, checkbox). Plus a **"Try the demo account"** button. |
| **🏠 Dashboard** | Greeting, a **period selector** (all months or one month), 4 cards (spent, income, saved, transactions), **budget alerts** (red = over, yellow = close), 5 plain-English **insights**, a donut chart of categories, a monthly chart (or a daily chart when one month is chosen), **top merchants** and **recent transactions**. |
| **➕ Add transactions** | 5 tabs: **Paste SMS**, **Upload SMS file** (.txt), **Bank statement** (.csv), **Add manually** (a form for cash spends; category can be auto-detected) and **Sample data**. After adding, it shows what was added and how the model categorized each one. Duplicates are skipped. |
| **🧾 Transactions** | Every transaction with **filters** (search merchant, category, type, month). The category column is a dropdown: change it and click **"Save changes & teach the model"**. Tick rows and click **Delete**. **Download CSV** button. |
| **🎯 Budgets** | Pick a month. 4 cards (total budget, spent, how many over, how many close). Left: a table to **set monthly limits**, plus a **"Suggest budgets from my average spending"** button. Right: a **coloured progress bar** per category (red / orange / green). |
| **🔁 Subscriptions** | Recurring payments found automatically: cost per month and per year, last paid date, **next expected payment**, a chart of yearly cost, and a money-saving tip. |
| **⚠️ Unusual spends** | Table of unusually large spends and a **box plot** per category. |
| **📈 Forecast** | Predicted spending for next month, a chart with the trend line, expected spend per category, and a **warning for budgets you'll probably cross** next month. |
| **👤 Profile** | Name, member since, transactions saved. **Change password** form. **Danger zone**: delete all transactions, or delete the account (needs a confirmation tick). |

---

## 4. The big picture

```
 Bank SMS / Statement CSV / Manual entry
          │
          ▼
 ┌──────────────────┐   regex
 │  sms_parser.py   │ ─────────►  date, amount, type, merchant
 └──────────────────┘
          │
          ▼
 ┌──────────────────┐   ML model (TF-IDF + Logistic Regression)
 │   analyzer.py    │ ─────────►  category for every spend
 └──────────────────┘
          │
          ▼
 ┌──────────────────┐   SQLite: users, transactions, budgets
 │   database.py    │   (each user only sees their own data)
 └──────────────────┘
          │
          ▼
 ┌──────────────────┐   budgets, subscriptions (CV rule),
 │   analyzer.py    │   unusual spends (IQR rule), forecast (Linear Regression)
 └──────────────────┘
          │
          ▼
 ┌──────────────────┐
 │     app.py       │  the website: login + 8 pages
 └──────────────────┘
          ▲
          │ corrections ("this is Shopping, not Food")
          └──────── train_model.py re-trains the model
```

### Folder structure

```
expense-analyzer/
├── app.py                 ← the website (run this)
├── database.py            ← accounts, passwords, saving data (SQLite)
├── sms_parser.py          ← reads SMS with regex
├── analyzer.py            ← categories, budgets, subscriptions, unusual spends, forecast, insights
├── train_model.py         ← trains and tests the ML model
├── generate_data.py       ← creates the training data and sample SMS
├── requirements.txt       ← list of libraries
├── .streamlit/config.toml ← website colours and font
├── data/
│   ├── training_data.csv  ← 1,926 merchant names with correct categories
│   ├── sample_sms.txt     ← 237 realistic SMS (6 months, Apr–Sep 2026)
│   ├── sample_statement.csv ← small bank statement example
│   └── app.db             ← the database (created automatically on first run)
└── model/
    └── category_model.joblib ← the trained model saved to disk
```

**Technologies:** Python, Streamlit (website), SQLite (database), pandas (tables), scikit-learn (machine learning), Plotly (charts), regex (text extraction), hashlib (password security).

---

## 5. File by file

### 5.1 `generate_data.py` — making the data

**Why we generate data:** Real bank SMS are private, so there's no public dataset of Indian bank SMS. So we generate realistic ones, copying the real formats used by HDFC, SBI, ICICI, Axis and Kotak.

It creates:

- **`training_data.csv`**: merchant names with their correct category. Two kinds:
  - **Known brands** like ZOMATO, NETFLIX, IRCTC, each written in several ways: `ZOMATO`, `zomato` from a UPI ID, `ZOMATO PVT LTD`, `PAY*ZOMATO`, `ZOMATO MOHALI`. The same merchant really does appear differently in different bank SMS.
  - **Local shops** like `SHARMA MEDICAL STORE`, `GUPTA KIRANA STORE`. These teach the model that words like "MEDICAL", "KIRANA", "SWEETS" and "PETROL" point to a category, so it can handle any local shop, not just big brands.
- **`sample_sms.txt`**: 6 months of SMS. It includes:
  - salary credits and money received from a friend,
  - normal spends that slowly increase each month (so the forecast has a trend to find),
  - **4 fixed monthly subscriptions**: Cult Fit Rs 1,499, Netflix Rs 649, Jio Rs 349 and Spotify Rs 119 (to test subscription detection),
  - **3 planted unusual spends** (Rs 18,999 at Croma, Rs 9,200 at IndiGo, Rs 4,850 at Zomato) to test the anomaly detector,
  - **5 junk messages** (OTP, loan offer, bill reminder, cashback ad, KYC message) to test that the parser ignores them,
  - local shops with owner names like BANSAL, MITTAL and KHURANA that **never appear in training**, to prove the model really generalizes.

`random.seed(42)` makes the "random" data the same every time, so results are repeatable.

### 5.2 `sms_parser.py` — reading SMS with regex

A **regular expression (regex)** is a pattern for finding text. Example SMS:

```
Rs 365.00 debited from A/c no. XX1290 on 11-07-2026 at CAFE COFFEE DAY. Avl Bal Rs 10619.50
```

| What we want | Regex used | What it means | Result |
|---|---|---|---|
| Amount | `(?:rs\.?\|inr\|₹)\s*([\d,]+(?:\.\d{1,2})?)` | "Rs" or "INR" or "₹", optional dot, spaces, then capture digits/commas with optional decimals | `365.00` |
| Date | `\b(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b` | 1–2 digits, dash or slash, 1–2 digits, dash or slash, 2–4 digits | `11-07-2026` |
| Merchant | `\bat\s+(.+?)(?:\.\s\|\s+on\s\|\s+avl\|$)` | the word "at", then capture everything until ". " or " on " or " Avl" | `CAFE COFFEE DAY` |
| Debit/Credit | keyword search | which comes first: "debited/spent/paid/sent" or "credited/received" | `Debit` |

Key points:

- **Multiple patterns, tried in order.** Banks write differently: SBI says "debited by 250.0" (no Rs), HDFC says "To zomato@ybl", ICICI says "at AMAZON". We keep a list of patterns and use the first one that matches.
- **Many date formats.** `05-09-26`, `05/09/2026`, `07-Sep-26`, `17Aug26`. We try each format with `datetime.strptime` until one works.
- **UPI IDs.** For `bansalsweets@okaxis` we keep the part before `@` → `BANSALSWEETS`.
- **Filtering junk.** Messages with words like "OTP", "apply now", "pre-approved" or "offer" are skipped. Without this, an OTP message mentioning "Rs 2,499 at AMAZON" would be counted as a spend.
- `parse_statement_csv()` reads a bank statement in CSV format instead.

**Result:** 232 out of 232 transactions read with no missing fields; all 5 junk messages ignored.

### 5.3 `train_model.py` — the machine learning model

**Task:** given a merchant name, predict its category. This is **text classification** (supervised learning: we train with examples whose answers we already know).

The model is a **Pipeline** of two steps.

**Step 1 — TF-IDF on character n-grams (text → numbers)**

A model only understands numbers. We split each name into small overlapping pieces of 2 to 5 letters, called character n-grams:

```
"SWEETS" → "sw", "we", "ee", "et", "ts", "swe", "wee", "eet", "ets", "swee", ...
```

Why pieces and not whole words? UPI IDs have no spaces. `BANSALSWEETS` is one "word", but it still contains the pieces "swee" and "weet", so the model still recognises it. **This is the most important design choice to explain in the viva.**

**TF-IDF** (Term Frequency – Inverse Document Frequency) gives each piece a score:
- **TF**: how often the piece appears in this name.
- **IDF**: a lower score if the piece appears in almost every name (like "an"), a higher one if it's rare and meaningful (like "pharm").

**Step 2 — Logistic Regression (the classifier)**

It learns a **weight** for each piece for each category. For example, "pharm" gets a big positive weight for Health and "petro" for Travel. For a new name it adds up the weights of its pieces for every category and turns the totals into **probabilities** (softmax). The highest probability wins, and that probability is the **confidence**.

Why Logistic Regression? It's fast, works very well on text with TF-IDF, needs little data and is easy to explain. A deep learning model would be overkill for short merchant names.

**Testing fairly (important viva point)**

Each merchant appears in several spellings. If `ZOMATO` is in training and `zomato@ybl` is in testing, the test is too easy, like seeing the exam answers beforehand. So we use **GroupShuffleSplit**: all spellings of one shop or brand stay together on one side. The test only contains merchants the model has never seen.

| Test | Accuracy | Meaning |
|---|---|---|
| New local shops (e.g. BANSAL SWEETS) | **100%** | The model learned that words like SWEETS, CHEMIST and PETROL PUMP decide the category |
| New brand names (e.g. a new app "XYZPAY") | **28%** | Expected: nothing in the word "NETFLIX" says Entertainment. No model can guess this from the name alone |

Be honest about the 100%: generated data is cleaner than real life, so real-world accuracy would be lower. The 28% result is why there are two safety features:

1. **Confidence threshold:** if the model is less than 50% sure, it says **"Others"** instead of guessing wrong.
2. **Learning from corrections:** you fix a category on the Transactions page, and the model re-trains with your correction (saved in `data/user_corrections.csv`).

The final model is trained on all data and saved with `joblib` to `model/category_model.joblib`, so the website loads it instantly. If the saved file can't be loaded (for example, a different scikit-learn version), the app simply re-trains it in a couple of seconds.

### 5.4 `database.py` — accounts and saved data

**SQLite** is a database stored in a single file (`data/app.db`). It's built into Python, so there's no database server to install.

**Three tables:**

```
users         id | name | email (UNIQUE) | password_hash | salt | created_at
transactions  id | user_id | date | amount | type | merchant | category | confidence | source | sms
budgets       user_id | category | monthly_limit
```

- `user_id` is a **foreign key**: it links each transaction and budget to its owner. Every query includes `WHERE user_id = ?`, so **a user can only ever see their own data**.
- `email` is **UNIQUE**, so the database itself refuses a second account with the same email.
- `ON DELETE CASCADE`: when an account is deleted, its transactions and budgets are deleted automatically.
- We always use `?` placeholders in SQL instead of putting text directly into the query. This prevents **SQL injection** (a classic attack where someone types SQL code into a form).

**How passwords are stored (very likely viva question)**

Passwords are **never stored**. We store a **hash**:

1. When you sign up, the app creates a random **salt** (32 random characters).
2. **PBKDF2-SHA256** mixes your password with the salt **100,000 times** to produce a long fingerprint (the hash).
3. Only the salt and hash are saved.
4. At login, the app repeats the same steps on the password you typed and checks whether the result matches.

A hash can't be turned back into the password. The **salt** means two people with the same password still get different hashes. Repeating 100,000 times makes guessing millions of passwords very slow for an attacker. In the database a stored password looks like `acdeca5755eef8159faad9f1...`, not the real password.

**Signup checks:** name not empty, valid email format (regex), password at least 6 characters with a letter and a number, and both password fields match.

**Duplicates:** when you add transactions, each one is compared with what's already saved (date + amount + merchant + type + SMS text). Pasting the same SMS twice won't count it twice.

### 5.5 `analyzer.py` — turning transactions into insights

**a) `categorize()`** runs the model on every debit. Credits are labelled "Income" directly.

**b) `budget_status()` — budgets**

For the chosen month: spent ÷ budget for each category.
- **Over budget**: more than 100% used (red)
- **Close to limit**: 80% or more used (orange)
- **On track**: below 80% (green)

The **"Suggest budgets"** button takes your average monthly spend per category and rounds it **up** to the nearest Rs 500. For example, an average of Rs 4,230 becomes a budget of Rs 4,500.

**c) `find_recurring()` — subscriptions**

A merchant counts as a subscription when **all three** are true:
1. Paid in **at least 3 different months**.
2. Paid **about once a month**: the average gap between payments is 25–35 days.
3. **Almost the same amount** each time, measured with the **coefficient of variation (CV)**:
   ```
   CV = standard deviation ÷ mean
   Netflix 649, 649, 649   → CV = 0     → subscription ✅
   Zomato 230, 610, 145    → CV ≈ 0.6   → not a subscription ❌
   ```
   We allow up to 10% (CV ≤ 0.10) so small price changes still count.

Why rule 2? Without it, a restaurant you visited 3 times at a similar bill showed up as a "subscription" during testing (this happened with Burger King). The 25–35 day rule fixed that.

The **next expected payment** = last payment date + the average gap.

**Result:** exactly the 4 real subscriptions found (Cult Fit, Netflix, Jio, Spotify), with nothing wrongly flagged. Total Rs 2,616 a month, or Rs 31,392 a year.

**d) `find_anomalies()` — unusual spends with the IQR rule**

For each category separately:
- **Q1** = 25th percentile, **Q3** = 75th percentile
- **IQR** = Q3 − Q1 (the spread of the "middle half")
- A spend is **unusual if amount > Q3 + 1.5 × IQR**

This is exactly the rule a **box plot** uses to draw outlier dots.

Example: for Shopping, Q3 + 1.5 × IQR comes to about Rs 6,306. The Croma spend of Rs 18,999 is far above that, so it's flagged (8.2× a typical Shopping spend).

Why **per category**? Rs 3,000 is normal for Shopping but very strange for Food. Why **IQR instead of mean + standard deviation**? One huge value pulls the mean and standard deviation up and can hide itself; percentiles barely move. Categories with fewer than 5 transactions are skipped.

**Result:** all 3 planted unusual spends caught, with no false alarms.

**e) `forecast_next_month()` — Linear Regression**

We number the months 0, 1, 2, 3, 4, 5 and fit a straight line:

```
spending = a × month_number + b
```

Linear Regression finds the `a` (slope: change per month) and `b` (starting level) that fit best, by minimising the squared errors. Then we put in month number 6 to predict October. Unusual one-time spends are **removed first** so a single big purchase doesn't distort the trend. The same method also predicts each category, and the Forecast page compares those with your budgets.

**Result:** spending is rising about Rs 1,735 per month; predicted October spend is about Rs 37,087.

**f) `make_insights()`** writes plain-English sentences: biggest category, change from last month, savings rate, trend, and the largest unusual spend.

### 5.6 `app.py` — the website

**Streamlit** turns a Python script into a website. Each click re-runs the script from top to bottom.

- **`st.session_state`** is a small dictionary that survives those re-runs. After a successful login we put the user in `st.session_state.user`. At the top of the script: if there's no user, show the login page and **stop**, so none of the other pages can be reached without logging in. **Log out** clears `session_state`.
- **`@st.cache_resource`** loads the ML model and sets up the database **only once**, not on every click.
- **Forms (`st.form`)** group inputs so the page only reacts when you press the button (login, signup, manual entry, budgets, change password).
- The sidebar menu is a radio button; each option calls one function (`dashboard_page()`, `budgets_page()` and so on).
- On first start, the app creates the **demo account** with the sample data and some budgets, so there's always something to show.

---

## 6. Results summary (for your report)

| What was tested | Result |
|---|---|
| SMS parsing (5 bank formats, 232 transactions) | 232/232 read with no missing fields, 5/5 junk messages ignored |
| Category accuracy on unseen local shops | 100% (60/60 in the sample data) |
| Category accuracy on unseen brand names | 28% → handled with "Others" + user corrections |
| Bank statement CSV (10 messy descriptions) | 10/10 categorized correctly |
| Subscription detection (4 planted) | 4/4 found, 0 false positives |
| Anomaly detection (3 planted) | 3/3 found, 0 false alarms |
| Forecast | Upward trend of ~Rs 1,735/month detected |
| Login / signup | Wrong password rejected, weak password rejected, duplicate email rejected |
| Data privacy | Each user sees only their own transactions; passwords stored only as salted hashes |
| Correcting a category | Updated in the database and the model re-trained |

---

## 7. Limitations and future scope

Mention these yourself; examiners like students who know the limits of their work.

**Limitations**
- Trained on generated data; real SMS from more banks would make it stronger.
- Regex needs updating if a bank changes its SMS format.
- Linear Regression assumes a straight-line trend; it can't see festival seasons (e.g. Diwali).
- Person-to-person UPI transfers (to a friend's name) can't be categorized by name.
- Refreshing the browser logs you out (the login lives in session memory, not a cookie).
- It runs on one computer; for many users online it would need hosting and a bigger database like PostgreSQL.

**Future scope**
- An Android app that reads SMS automatically (with permission).
- "Remember me" login with secure cookies, and password reset by email (OTP).
- Email or phone alerts when a budget is crossed.
- Seasonal forecasting (ARIMA or Prophet) once there's a year or more of data.
- A small transformer model (e.g. DistilBERT) with more real data.
- Shared family accounts and splitting expenses with friends.

---

## 8. Viva questions and answers

**About the project**

**Q1. Why did you choose this project?**
Everyone gets bank SMS but doesn't track spending. Expense apps need manual entry, so people quit. This automates tracking from data people already have.

**Q2. Where did you get the data?**
Real bank SMS are private, so I generated realistic data that copies the real SMS formats of HDFC, SBI, ICICI, Axis and Kotak. I deliberately included junk messages, subscriptions and unusual spends to test each feature.

**Q3. What is regex and why use it here?**
A regular expression is a text pattern. Bank SMS follow fixed formats, so regex is the most accurate and fastest way to pull out the amount, date and merchant. ML would be unnecessary for that part.

**Machine learning**

**Q4. What is TF-IDF?**
A way to turn text into numbers. TF is how often a term appears in a document; IDF lowers the weight of terms that appear in almost every document. So meaningful terms get higher scores.

**Q5. Why character n-grams instead of words?**
UPI IDs have no spaces, like `bansalsweets@okaxis`. Word-based methods see one unknown word; character pieces still find "sweet" inside it. It also handles spelling variations.

**Q6. Why Logistic Regression and not a neural network?**
Merchant names are short and the data is small. Logistic Regression with TF-IDF is fast, accurate here and explainable. A neural network would need far more data.

**Q7. Is Logistic Regression for classification or regression?**
Classification, despite the name. It outputs a probability for each class. Here it's multi-class (8 categories).

**Q8. Your accuracy is 100%. Isn't that suspicious?**
It's on generated data, which is cleaner than real life, so real accuracy would be lower. I tested fairly by keeping all spellings of a shop on the same side of the split (GroupShuffleSplit), so there's no leakage. I also tested unseen brand names separately: only 28%, which is why I added the confidence threshold and user corrections.

**Q9. What is data leakage?**
When information from the test set sneaks into training and makes results look better than they are. `ZOMATO` in training and `zomato@ybl` in testing would be leakage; GroupShuffleSplit prevents it.

**Q10. What happens with a merchant the model doesn't know?**
If it's less than 50% confident it labels it "Others". The user can correct it, and the model re-trains with that correction.

**Statistics features**

**Q11. How do you detect unusual spends?**
The IQR rule per category: anything above Q3 + 1.5 × IQR is flagged, the same rule a box plot uses for outliers.

**Q12. Why not use mean and standard deviation?**
One huge value increases both the mean and the standard deviation, so it can hide itself. Percentiles are robust to extreme values.

**Q13. How do you detect subscriptions?**
Same merchant, at least 3 months, an average gap of 25–35 days, and a coefficient of variation of 10% or less, meaning almost the same amount each time.

**Q14. What is the coefficient of variation?**
Standard deviation divided by the mean. It measures spread relative to the average, so it works for both Rs 119 and Rs 1,499 payments. A fixed Rs 649 Netflix payment has CV = 0.

**Q15. How does the forecast work, and what are its limits?**
Linear Regression fits a straight line through monthly totals and extends it one month. Unusual spends are removed first. It assumes a straight-line trend, needs at least 3 months, and can't capture seasons.

**Q16. How are budgets suggested?**
Average monthly spend per category, rounded up to the nearest Rs 500.

**Website, database and security**

**Q17. Why SQLite?**
It's a full SQL database stored in one file, built into Python, with nothing to install. Perfect for a single-computer app. For a hosted app with many users, I'd move to PostgreSQL; the SQL stays almost the same.

**Q18. How do you store passwords?**
Never in plain text. I store a salted PBKDF2-SHA256 hash with 100,000 iterations. At login I hash the typed password with the same salt and compare the results.

**Q19. What is a salt, and why use one?**
A random value stored with each user. Two users with the same password get different hashes, and attackers can't use pre-computed tables of common password hashes ("rainbow tables").

**Q20. Why not just use SHA-256 once?**
A single SHA-256 is very fast, so an attacker could test billions of guesses. PBKDF2 repeats it 100,000 times, making each guess much slower.

**Q21. What is hashing vs encryption?**
Encryption can be reversed with a key; hashing is one-way. For passwords we never need the original back, only to check that the typed one matches, so hashing is the right choice.

**Q22. How does one user not see another user's data?**
Every transaction and budget row has a `user_id`, and every query filters with `WHERE user_id = ?` using the logged-in user's id from the session.

**Q23. What is SQL injection, and how did you prevent it?**
An attack where someone types SQL code into a form field so it runs as part of a query. I always pass values with `?` placeholders, so input is treated as data, never as SQL code.

**Q24. How does login work in Streamlit?**
After a correct email and password, the user is stored in `st.session_state`. At the top of the app, if there's no user in the session, only the login page is shown and the script stops. Log out clears the session.

**Q25. What is a foreign key / ON DELETE CASCADE?**
A foreign key links a row to a row in another table (a transaction to its user). CASCADE means deleting the user automatically deletes their transactions and budgets, so no orphan data is left behind.

**Q26. What happens if I upload the same SMS twice?**
Before saving, each transaction is compared with the ones already saved (date, amount, merchant, type and SMS text). Duplicates are skipped, and the app tells you how many.

**Q27. What would you improve with more time?**
An Android app that reads SMS automatically, "remember me" login and password reset by email, budget alerts by email, seasonal forecasting, and training on real anonymised SMS.

---

## 9. Three-minute demo script

1. **Login page:** "This is a full website with accounts." Show the **Create account** tab and try a weak password like `abc` to show the error. Then click **Try the demo account**.
2. **Dashboard:** "232 transactions read from SMS, OTPs and ads ignored. It saved 20% of income. The red bar is a budget alert: Travel is at 253% of budget this month." Switch the period to **2026-09** to show the daily chart.
3. **Add transactions → Paste SMS:** paste
   `Rs 120.00 debited from A/c no. XX1290 on 10-10-2026 at GROVER CHEMIST. Avl Bal Rs 5000`
   It's saved as **Health & Fitness**. "GROVER CHEMIST was never in my training data; the model recognised 'chemist'." Paste it again to show the duplicate is skipped.
4. **Transactions:** search "zomato", change a category, and click **Save & teach the model**.
5. **Budgets:** point at the red, orange and green bars. Click **Suggest budgets**.
6. **Subscriptions:** "It found Netflix, Spotify, Jio and Cult Fit by itself, Rs 31,392 a year."
7. **Unusual spends:** "It caught the Rs 18,999 Croma purchase, 8× a normal shopping spend."
8. **Forecast:** "Spending is rising about Rs 1,735 a month, and it warns which budgets I'll cross."
9. **Profile:** show change password, then **Log out**.
10. Finish with one limitation and one future idea.
