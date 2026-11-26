"""
STEP 7 - The website.

Flow:
    Login / Sign up page  ->  (after login)  ->  sidebar menu with 8 pages

Streamlit re-runs this whole file on every click. st.session_state is a small
dictionary that SURVIVES those re-runs; we keep the logged-in user in it.

Run:  streamlit run app.py
"""

import math
import os
from datetime import date, datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import database as db
from analyzer import (budget_status, categorize, find_anomalies, find_recurring,
                      forecast_next_month, load_model, make_insights)
from sms_parser import parse_many, parse_statement_csv
from train_model import CORRECTIONS_PATH, train_and_save

st.set_page_config(page_title="Smart Expense Analyzer", page_icon="💸", layout="wide")

SPEND_CATEGORIES = ["Food & Dining", "Groceries", "Travel & Transport", "Shopping",
                    "Bills & Recharge", "Entertainment", "Health & Fitness", "Education"]
ALL_CATEGORIES = SPEND_CATEGORIES + ["Others", "Income"]

# Same colour for a category on every chart
COLORS = {"Food & Dining": "#E07A5F", "Groceries": "#81B29A", "Travel & Transport": "#3D7EA6",
          "Shopping": "#E9B44C", "Bills & Recharge": "#6D597A", "Entertainment": "#D96C9A",
          "Health & Fitness": "#2A9D8F", "Education": "#8D6E63", "Others": "#9CA3AF"}

DEMO_EMAIL, DEMO_PASSWORD = "demo@expense.com", "demo1234"
DEMO_BUDGETS = {"Food & Dining": 5000, "Groceries": 6000, "Travel & Transport": 5000,
                "Shopping": 8000, "Entertainment": 2500, "Bills & Recharge": 2500}

PAGES = ["🏠 Dashboard", "➕ Add transactions", "🧾 Transactions", "🎯 Budgets",
         "🔁 Subscriptions", "⚠️ Unusual spends", "📈 Forecast", "👤 Profile"]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp, button, input, textarea, select {font-family:'Plus Jakarta Sans', sans-serif !important;}
.stApp {background: radial-gradient(1200px 600px at 100% -10%, #E6F4F1 0%, rgba(230,244,241,0) 60%), #F7FAF9;}
.block-container {padding-top: 2rem; max-width: 1280px;}
h1 {font-weight:800 !important; letter-spacing:-.02em; color:#0B2E2B;}
h2, h3 {font-weight:700 !important; letter-spacing:-.01em; color:#0B2E2B;}

/* Sidebar */
[data-testid="stSidebar"] {background: linear-gradient(180deg,#0B3B37 0%,#0F766E 100%);}
[data-testid="stSidebar"] * {color:#E8F5F3 !important;}
[data-testid="stSidebar"] a {color:#A7F3D0 !important;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:.55rem .8rem; border-radius:10px;
    margin:2px 0; transition:background .15s; width:100%;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:rgba(255,255,255,.10);}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:rgba(255,255,255,.18);
    font-weight:700; box-shadow: inset 3px 0 0 #5EEAD4;}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {display:none;}
[data-testid="stSidebar"] hr {border-color:rgba(255,255,255,.2);}
[data-testid="stSidebar"] .stButton button {background:rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.25);}
[data-testid="stSidebar"] .stButton button:hover {background:rgba(255,255,255,.2);}

/* Metric cards */
div[data-testid="stMetric"] {background:#FFFFFF; border:1px solid #E3ECEA; border-radius:16px;
    padding:18px 20px; box-shadow:0 1px 2px rgba(16,24,40,.04), 0 6px 18px rgba(15,118,110,.06);
    border-top:4px solid #0F766E; transition: transform .15s, box-shadow .15s;}
div[data-testid="stMetric"]:hover {transform: translateY(-2px); box-shadow:0 10px 26px rgba(15,118,110,.12);}
div[data-testid="stMetricLabel"] p {font-weight:600; color:#6B7280; text-transform:uppercase;
    font-size:.78rem !important; letter-spacing:.06em;}
div[data-testid="stMetricValue"] {font-weight:800; color:#0B2E2B;}

/* Containers, charts, tables */
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius:16px !important; background:#FFFFFF;
    box-shadow:0 1px 2px rgba(16,24,40,.04), 0 8px 24px rgba(16,24,40,.05);}
div[data-testid="stPlotlyChart"] {background:#FFFFFF; border:1px solid #E8EEED; border-radius:16px; padding:8px;
    box-shadow:0 6px 18px rgba(16,24,40,.04);}
div[data-testid="stDataFrame"], div[data-testid="stDataEditor"] {border-radius:12px; overflow:hidden;}

/* Buttons & inputs */
.stButton button, .stFormSubmitButton button, .stDownloadButton button {border-radius:10px; font-weight:600;
    padding:.5rem 1.1rem; transition: all .15s;}
.stButton button[kind="primary"], .stFormSubmitButton button[kind="primary"] {
    background: linear-gradient(135deg,#0F766E,#14B8A6); border:none; box-shadow:0 4px 14px rgba(20,184,166,.35);}
.stButton button:hover, .stFormSubmitButton button:hover {transform: translateY(-1px);}
input, textarea, div[data-baseweb="select"] > div {border-radius:10px !important;}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {gap:6px; background:#EEF4F3; padding:5px; border-radius:12px;}
.stTabs [data-baseweb="tab"] {border-radius:9px; padding:6px 14px; font-weight:600;}
.stTabs [aria-selected="true"] {background:#FFFFFF; box-shadow:0 2px 8px rgba(16,24,40,.08);}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display:none;}

/* Alerts */
div[data-testid="stAlert"] {border-radius:12px;}

/* Login hero */
.hero h1 {font-size:3rem; line-height:1.08; margin:0 0 .8rem 0;
    background: linear-gradient(135deg,#0B3B37,#14B8A6); -webkit-background-clip:text; -webkit-text-fill-color:transparent;}
.hero .tag {font-size:1.1rem; color:#4B5563; margin-bottom:1.6rem;}
.feature {display:flex; gap:.9rem; align-items:flex-start; margin:.8rem 0; background:#FFFFFF;
    border:1px solid #E3ECEA; border-radius:14px; padding:.8rem 1rem; box-shadow:0 4px 14px rgba(16,24,40,.04);}
.feature .icon {font-size:1.3rem; background:linear-gradient(135deg,#CCFBF1,#E0F2FE); border-radius:10px;
    padding:.3rem .55rem; line-height:1.6;}
.feature b {display:block; color:#1F2937;}
.feature span {color:#6B7280; font-size:.92rem;}
.brand {display:inline-block; font-weight:800; color:#0F766E; letter-spacing:.08em; margin-bottom:1.2rem;
    background:#CCFBF1; padding:.35rem .8rem; border-radius:999px; font-size:.8rem;}
</style>
""", unsafe_allow_html=True)

# Clean chart style on every chart
import plotly.io as pio
pio.templates["sea"] = go.layout.Template(layout=dict(
    font=dict(family="Plus Jakarta Sans, sans-serif", color="#1F2937"),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor="#EEF2F1", zeroline=False), yaxis=dict(gridcolor="#EEF2F1", zeroline=False),
    margin=dict(t=50, l=10, r=10, b=10)))
pio.templates.default = "plotly_white+sea"


# ===========================================================================
# One-time setup
# ===========================================================================
@st.cache_resource          # load the ML model once, not on every click
def get_model():
    return load_model()


@st.cache_resource          # runs once when the server starts
def setup():
    os.makedirs("data", exist_ok=True)
    db.init_db()
    if not db.user_exists(DEMO_EMAIL):               # ready-made account for the demo
        uid, _ = db.create_user("Demo User", DEMO_EMAIL, DEMO_PASSWORD)
        with open("data/sample_sms.txt", encoding="utf-8") as f:
            df, _ = parse_many(f.read())
        db.save_transactions(uid, categorize(df, get_model()), "Sample SMS")
        db.save_budgets(uid, DEMO_BUDGETS)
    return True


setup()


def go_to(page):
    """Used by buttons that jump to another page."""
    st.session_state.page = page


def rs(x):
    return f"Rs {x:,.0f}"


# ===========================================================================
# Login / Sign up page
# ===========================================================================
def log_in(user):
    st.session_state.user = user
    st.session_state.page = PAGES[0]
    st.rerun()


def auth_page():
    # no sidebar before login
    st.markdown("<style>[data-testid='stSidebar'],[data-testid='stSidebarCollapsedControl']"
                "{display:none;}</style>", unsafe_allow_html=True)
    st.write("")
    left, _, right = st.columns([1.15, 0.12, 1])
    with left:
        st.markdown("""
        <div class="hero">
          <div class="brand">💸 SMART EXPENSE ANALYZER</div>
          <h1>Know exactly where<br>your money goes.</h1>
          <div class="tag">Paste your bank and UPI SMS. Get categories, budgets, alerts and a
          spending forecast, all automatically.</div>
          <div class="feature"><div class="icon">🤖</div><div><b>Auto-categorised by ML</b>
            <span>Zomato, a local kirana store or a UPI ID, each spend gets a category.</span></div></div>
          <div class="feature"><div class="icon">🎯</div><div><b>Budgets with alerts</b>
            <span>Set a monthly limit per category and see when you cross it.</span></div></div>
          <div class="feature"><div class="icon">🔁</div><div><b>Finds your subscriptions</b>
            <span>Netflix, gym, recharges: see what they cost you in a year.</span></div></div>
          <div class="feature"><div class="icon">📈</div><div><b>Predicts next month</b>
            <span>Spots unusual spends and forecasts where spending is heading.</span></div></div>
        </div>""", unsafe_allow_html=True)

    with right:
        with st.container(border=True):
            login_tab, signup_tab = st.tabs(["Log in", "Create account"])

            with login_tab:
                with st.form("login_form"):
                    email = st.text_input("Email", placeholder="you@example.com")
                    password = st.text_input("Password", type="password")
                    submitted = st.form_submit_button("Log in", type="primary", width="stretch")
                if submitted:
                    user = db.check_login(email, password)
                    if user:
                        log_in(user)
                    st.error("Wrong email or password.")
                st.caption("Just looking around?")
                if st.button("👀 Try the demo account", width="stretch"):
                    log_in(db.check_login(DEMO_EMAIL, DEMO_PASSWORD))

            with signup_tab:
                with st.form("signup_form"):
                    name = st.text_input("Full name")
                    email = st.text_input("Email ", placeholder="you@example.com")
                    password = st.text_input("Password ", type="password",
                                             help="At least 6 characters, with a letter and a number")
                    confirm = st.text_input("Confirm password", type="password")
                    agree = st.checkbox("My data stays on this computer. I understand.")
                    submitted = st.form_submit_button("Create account", type="primary", width="stretch")
                if submitted:
                    error = db.validate_signup(name, email, password, confirm)
                    if not error and not agree:
                        error = "Please tick the checkbox to continue."
                    if error:
                        st.error(error)
                    else:
                        uid, error = db.create_user(name, email, password)
                        if error:
                            st.error(error)
                        else:
                            st.session_state.new_user = True
                            log_in(db.check_login(email, password))


if "user" not in st.session_state:
    auth_page()
    st.stop()          # nothing below runs until someone logs in


# ===========================================================================
# Logged in: sidebar menu
# ===========================================================================
user = st.session_state.user
if "page" not in st.session_state:
    st.session_state.page = PAGES[0]

with st.sidebar:
    st.markdown("### 💸 Smart Expense Analyzer")
    st.caption(f"Signed in as **{user['name']}**  \n{user['email']}")
    page = st.radio("Menu", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    if st.button("🚪 Log out", width="stretch"):
        st.session_state.clear()
        st.rerun()

df = db.load_transactions(user["id"])
budgets = db.get_budgets(user["id"])


def no_data():
    """Show a friendly message on pages that need data. Returns True if empty."""
    if df.empty:
        st.info("You don't have any transactions yet. Add your bank SMS or a statement to begin.")
        st.button("➕ Add transactions", type="primary", on_click=go_to, args=(PAGES[1],))
        return True
    return False


# ===========================================================================
# 🏠 Dashboard
# ===========================================================================
def dashboard_page():
    title_col, period_col = st.columns([3, 1])
    title_col.title(f"Hi {user['name'].split()[0]} 👋")
    if st.session_state.pop("new_user", False):
        st.success("Your account is ready! Start by adding your transactions.")
    if no_data():
        return

    months = sorted(df["month"].unique())
    period = period_col.selectbox("Period", ["All months"] + months[::-1])
    view = df if period == "All months" else df[df["month"] == period]
    spends = view[view["type"] == "Debit"]
    income = view.loc[view["type"] == "Credit", "amount"].sum()
    total = spends["amount"].sum()
    anomalies = find_anomalies(view)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total spent", rs(total))
    c2.metric("Income", rs(income))
    if income:
        c3.metric("Saved", rs(income - total), f"{(income - total) / income:.0%} of income")
    else:
        c3.metric("Saved", "—")
    c4.metric("Transactions", len(view))

    # Budget alerts for the chosen month (or the latest month)
    month = period if period != "All months" else months[-1]
    status = budget_status(df, budgets, month)
    if not status.empty:
        over = status[status["status"] == "Over budget"]
        close = status[status["status"] == "Close to limit"]
        if not over.empty:
            st.error("🚨 **Over budget in " + month + ":** " + ", ".join(
                f"{r.category} ({r.used:.0%})" for r in over.itertuples()))
        if not close.empty:
            st.warning("⚠️ **Close to the limit:** " + ", ".join(
                f"{r.category} ({r.used:.0%})" for r in close.itertuples()))
    else:
        st.caption("Tip: set monthly budgets on the 🎯 Budgets page to get alerts here.")

    st.subheader("Key insights")
    forecast = forecast_next_month(df) if period == "All months" else None
    for tip in make_insights(view, forecast, anomalies):
        st.markdown(f"- {tip}")

    left, right = st.columns(2)
    with left:
        by_cat = spends.groupby("category")["amount"].sum().reset_index()
        fig = px.pie(by_cat, names="category", values="amount", hole=0.5, color="category",
                     color_discrete_map=COLORS, title="Where the money went")
        st.plotly_chart(fig, width="stretch")
    with right:
        if period == "All months":
            monthly = spends.groupby(["month", "category"])["amount"].sum().reset_index()
            fig = px.bar(monthly, x="month", y="amount", color="category", color_discrete_map=COLORS,
                         title="Monthly spending by category", labels={"amount": "Rs", "month": ""})
        else:
            daily = spends.groupby(spends["date"].dt.day)["amount"].sum().reset_index()
            fig = px.bar(daily, x="date", y="amount", title=f"Daily spending in {period}",
                         labels={"amount": "Rs", "date": "Day of month"},
                         color_discrete_sequence=["#0F766E"])
        st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Top merchants")
        top = (spends.groupby("merchant")["amount"].agg(["sum", "count"])
               .sort_values("sum", ascending=False).head(8).reset_index())
        top.columns = ["Merchant", "Total (Rs)", "Times"]
        st.dataframe(top, hide_index=True, width="stretch")
    with right:
        st.subheader("Recent transactions")
        recent = view.sort_values("date", ascending=False).head(8).copy()
        recent["date"] = recent["date"].dt.strftime("%d %b")
        st.dataframe(recent[["date", "merchant", "amount", "category"]], hide_index=True,
                     width="stretch", column_config={"amount": st.column_config.NumberColumn("Rs", format="%.0f")})


# ===========================================================================
# ➕ Add transactions
# ===========================================================================
def save_and_report(parsed, skipped, source):
    if parsed.empty:
        st.warning("No transactions found. Check that each SMS is on its own line.")
        return
    categorized = categorize(parsed, get_model())
    added, dupes = db.save_transactions(user["id"], categorized, source)
    msg = f"✅ Added **{added}** new transaction(s)."
    if dupes:
        msg += f" Skipped {dupes} already saved."
    if skipped:
        msg += f" Ignored {skipped} message(s) that weren't transactions (OTP, offers...)."
    st.success(msg)
    preview = categorized[["date", "merchant", "amount", "type", "category", "confidence"]].copy()
    preview["date"] = preview["date"].dt.strftime("%d %b %Y")
    st.dataframe(preview.head(20), hide_index=True, width="stretch",
                 column_config={"confidence": st.column_config.ProgressColumn(
                     "model confidence", min_value=0, max_value=1)})
    st.button("Go to dashboard →", on_click=go_to, args=(PAGES[0],))


def add_page():
    st.title("Add transactions")
    st.caption("Everything you add is categorised by the ML model and saved to your account. "
               "Adding the same SMS twice won't count it twice.")
    t1, t2, t3, t4, t5 = st.tabs(["📩 Paste SMS", "📄 Upload SMS file", "🏦 Bank statement (CSV)",
                                  "✍️ Add manually", "🧪 Sample data"])
    with t1:
        text = st.text_area("Paste your bank SMS, one per line", height=220,
                            placeholder="Rs 365.00 debited from A/c no. XX1290 on 11-07-2026 at "
                                        "CAFE COFFEE DAY. Avl Bal Rs 10619.50")
        if st.button("Analyse & save", type="primary", key="paste_btn"):
            if text.strip():
                save_and_report(*parse_many(text), "Pasted SMS")
            else:
                st.warning("Paste at least one SMS first.")
    with t2:
        up = st.file_uploader("A .txt file with one SMS per line", type=["txt"])
        if up and st.button("Analyse & save", type="primary", key="txt_btn"):
            save_and_report(*parse_many(up.read().decode("utf-8", errors="ignore")), "SMS file")
    with t3:
        st.caption("CSV columns needed: **Date, Description, Amount, Type** (Debit/Credit). "
                   "An example is in `data/sample_statement.csv`.")
        up = st.file_uploader("Bank statement", type=["csv"])
        if up and st.button("Analyse & save", type="primary", key="csv_btn"):
            try:
                save_and_report(parse_statement_csv(up), 0, "Bank statement")
            except Exception as e:
                st.error(f"Couldn't read this CSV: {e}")
    with t4:
        st.caption("For cash spends or anything without an SMS.")
        with st.form("manual_form", clear_on_submit=True):
            a, b = st.columns(2)
            when = a.date_input("Date", value=date.today(), max_value=date.today())
            amount = b.number_input("Amount (Rs)", min_value=1.0, step=10.0)
            merchant = a.text_input("Paid to / received from", placeholder="e.g. Sharma Sweets")
            kind = b.radio("Type", ["Debit", "Credit"], horizontal=True,
                           captions=["money spent", "money received"])
            category = st.selectbox("Category", ["🤖 Detect automatically"] + SPEND_CATEGORIES)
            submitted = st.form_submit_button("Add transaction", type="primary")
        if submitted:
            if not merchant.strip():
                st.error("Please enter who you paid.")
            else:
                row = pd.DataFrame([{"date": pd.Timestamp(when), "amount": amount, "type": kind,
                                     "merchant": merchant.strip().upper(),
                                     "sms": f"Manual entry {datetime.now().isoformat()}"}])
                row = categorize(row, get_model())
                if kind == "Debit" and not category.startswith("🤖"):
                    row["category"], row["confidence"] = category, 1.0
                db.save_transactions(user["id"], row, "Manual")
                st.success(f"Added {rs(amount)} at {row.merchant[0]} as **{row.category[0]}**.")
    with t5:
        st.write("Load 6 months of realistic sample bank SMS into your account "
                 "(useful for trying out the app).")
        if st.button("Load sample data", type="primary"):
            with open("data/sample_sms.txt", encoding="utf-8") as f:
                save_and_report(*parse_many(f.read()), "Sample SMS")


# ===========================================================================
# 🧾 Transactions
# ===========================================================================
def transactions_page():
    st.title("Transactions")
    if no_data():
        return
    f1, f2, f3, f4 = st.columns([2, 2, 1, 1])
    search = f1.text_input("Search merchant", placeholder="e.g. zomato")
    cats = f2.multiselect("Category", ALL_CATEGORIES)
    kind = f3.selectbox("Type", ["All", "Debit", "Credit"])
    month = f4.selectbox("Month", ["All"] + sorted(df["month"].unique())[::-1])

    view = df.copy()
    if search:
        view = view[view["merchant"].str.contains(search, case=False, regex=False)]
    if cats:
        view = view[view["category"].isin(cats)]
    if kind != "All":
        view = view[view["type"] == kind]
    if month != "All":
        view = view[view["month"] == month]

    st.caption(f"Showing {len(view)} of {len(df)} transactions · total spent "
               f"{rs(view.loc[view['type'] == 'Debit', 'amount'].sum())}. "
               "Wrong category? Change it in the table. Tick rows to delete them.")
    table = view.set_index("id")[["date", "merchant", "amount", "type", "category",
                                  "confidence", "source"]]
    table.insert(0, "delete", False)
    edited = st.data_editor(
        table, hide_index=True, width="stretch", height=430, key=f"editor_{len(df)}_{search}_{cats}_{kind}_{month}",
        column_config={
            "delete": st.column_config.CheckboxColumn("🗑", width="small"),
            "category": st.column_config.SelectboxColumn("category", options=ALL_CATEGORIES),
            "date": st.column_config.DateColumn("date", format="DD MMM YYYY"),
            "amount": st.column_config.NumberColumn("amount (Rs)", format="%.0f"),
            "confidence": st.column_config.ProgressColumn("model confidence", min_value=0, max_value=1),
        },
        disabled=["date", "merchant", "amount", "type", "confidence", "source"],
    )

    changed = edited[edited["category"] != table["category"]]
    to_delete = edited[edited["delete"]].index.tolist()
    b1, b2, b3 = st.columns([2, 1.3, 1])
    if not changed.empty:
        if b1.button(f"🧠 Save {len(changed)} change(s) & teach the model", type="primary"):
            for merchant, category in changed[["merchant", "category"]].drop_duplicates().values:
                db.update_category(user["id"], merchant, category)
            fixes = changed[changed["category"].isin(SPEND_CATEGORIES)][["merchant", "category"]]
            if not fixes.empty:
                fixes.to_csv(CORRECTIONS_PATH, mode="a", index=False,
                             header=not os.path.exists(CORRECTIONS_PATH))
                train_and_save(verbose=False)
                get_model.clear()
            st.toast("Saved. The model has learned your corrections.", icon="🧠")
            st.rerun()
    if to_delete and b2.button(f"🗑 Delete {len(to_delete)} selected"):
        db.delete_transactions(user["id"], to_delete)
        st.toast(f"Deleted {len(to_delete)} transaction(s).")
        st.rerun()
    b3.download_button("⬇️ Download CSV", view.drop(columns=["sms", "id"]).to_csv(index=False),
                       "transactions.csv", "text/csv")


# ===========================================================================
# 🎯 Budgets
# ===========================================================================
def budget_bar(r):
    """A progress bar whose colour shows the status (plain HTML + CSS)."""
    color = {"Over budget": "#DC2626", "Close to limit": "#F59E0B", "On track": "#16A34A"}[r.status]
    note = f"over by {rs(-r.remaining)}" if r.remaining < 0 else f"{rs(r.remaining)} left"
    return f"""
    <div style="margin:0 0 1.1rem 0">
      <div style="display:flex;justify-content:space-between;font-size:.95rem;margin-bottom:.3rem">
        <span><b>{r.category}</b> · {rs(r.spent)} of {rs(r.budget)}</span>
        <span style="color:{color};font-weight:600">{r.used:.0%} · {note}</span>
      </div>
      <div style="background:#E5ECEB;border-radius:6px;height:10px">
        <div style="width:{min(r.used, 1) * 100:.0f}%;background:{color};height:10px;border-radius:6px"></div>
      </div>
    </div>"""


def budgets_page():
    title, pick = st.columns([3, 1])
    title.title("Monthly budgets")
    if no_data():
        return
    month = pick.selectbox("Month", sorted(df["month"].unique())[::-1])
    status = budget_status(df, budgets, month)

    if not status.empty:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total budget", rs(status["budget"].sum()))
        m2.metric("Spent (budgeted categories)", rs(status["spent"].sum()))
        m3.metric("Over budget", f"{(status['status'] == 'Over budget').sum()} of {len(status)}")
        m4.metric("Close to limit", int((status["status"] == "Close to limit").sum()))

    left, right = st.columns([1, 1.5], gap="large")
    with left:
        st.subheader("Set your limits")
        st.caption("Leave 0 for no budget.")
        current = pd.DataFrame({"category": SPEND_CATEGORIES,
                                "monthly_limit": [budgets.get(c, 0) for c in SPEND_CATEGORIES]})
        with st.form("budget_form"):
            edited = st.data_editor(current, hide_index=True, width="stretch", disabled=["category"],
                                    column_config={"monthly_limit": st.column_config.NumberColumn(
                                        "monthly limit (Rs)", min_value=0, step=500, format="%d")})
            if st.form_submit_button("Save budgets", type="primary"):
                db.save_budgets(user["id"], dict(edited.values))
                st.toast("Budgets saved.", icon="🎯")
                st.rerun()
        if st.button("✨ Suggest budgets from my average spending"):
            spends = df[df["type"] == "Debit"]
            avg = spends.groupby("category")["amount"].sum() / spends["month"].nunique()
            # round UP to the nearest Rs 500 so the limit is realistic but not loose
            db.save_budgets(user["id"], {c: math.ceil(v / 500) * 500
                                         for c, v in avg.items() if c in SPEND_CATEGORIES})
            st.toast("Budgets set from your average monthly spend. Adjust them as you like.")
            st.rerun()

    with right:
        st.subheader(f"How you did in {pd.Period(month).strftime('%B %Y')}")
        if status.empty:
            st.info("No budgets yet. Set them on the left, or let the app suggest them.")
            return
        st.caption("🔴 over budget · 🟠 80% or more used · 🟢 on track")
        st.markdown("".join(budget_bar(r) for r in status.itertuples()), unsafe_allow_html=True)


# ===========================================================================
# 🔁 Subscriptions
# ===========================================================================
def subscriptions_page():
    st.title("Subscriptions & recurring payments")
    if no_data():
        return
    rec = find_recurring(df)
    st.caption("Detected automatically: same merchant, paid about every 30 days, for almost the "
               "same amount (within 10%), in at least 3 different months.")
    if rec.empty:
        st.info("No recurring payments found yet. This needs at least 3 months of data.")
        return
    m1, m2, m3 = st.columns(3)
    m1.metric("Subscriptions found", len(rec))
    m2.metric("Cost per month", rs(rec["monthly_amount"].sum()))
    m3.metric("Cost per year", rs(rec["yearly_cost"].sum()))

    show = rec.copy()
    show["last_paid"] = pd.to_datetime(show["last_paid"]).dt.strftime("%d %b %Y")
    show["next_expected"] = pd.to_datetime(show["next_expected"]).dt.strftime("%d %b %Y")
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        "monthly_amount": st.column_config.NumberColumn("per month (Rs)", format="%d"),
        "yearly_cost": st.column_config.NumberColumn("per year (Rs)", format="%d"),
        "months_paid": "months paid", "last_paid": "last paid", "next_expected": "next payment (expected)"})

    fig = px.bar(rec, x="yearly_cost", y="merchant", orientation="h", color="category",
                 color_discrete_map=COLORS, title="What each subscription costs you in a year",
                 labels={"yearly_cost": "Rs per year", "merchant": ""})
    fig.update_yaxes(categoryorder="total ascending")
    st.plotly_chart(fig, width="stretch")
    st.info(f"💡 Cancelling one subscription you don't use, like {rec.iloc[-1]['merchant']}, "
            f"saves {rs(rec.iloc[-1]['yearly_cost'])} a year.")


# ===========================================================================
# ⚠️ Unusual spends
# ===========================================================================
def unusual_page():
    st.title("Unusual spends")
    if no_data():
        return
    st.caption("A spend is flagged if it is above Q3 + 1.5 × IQR for its own category "
               "(the same rule a box plot uses to mark outliers).")
    anomalies = find_anomalies(df)
    spends = df[df["type"] == "Debit"]
    if anomalies.empty:
        st.success("Nothing unusual found.")
    else:
        show = anomalies.copy()
        show["date"] = show["date"].dt.strftime("%d %b %Y")
        st.dataframe(show.rename(columns={"normal_upto": "normal up to (Rs)",
                                          "times_median": "× a typical spend"}),
                     hide_index=True, width="stretch")
    fig = px.box(spends, x="category", y="amount", points="all", color="category",
                 color_discrete_map=COLORS,
                 title="Spend distribution per category (dots far above a box = unusual)")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width="stretch")


# ===========================================================================
# 📈 Forecast
# ===========================================================================
def forecast_page():
    st.title("Forecast")
    if no_data():
        return
    forecast = forecast_next_month(df)
    if not forecast:
        st.info("Need at least 3 months of data to forecast.")
        return
    st.metric(f"Predicted spending for {forecast['next_month']}", rs(forecast["prediction"]),
              f"{forecast['monthly_change']:+,.0f} Rs per month trend", delta_color="inverse")
    hist = forecast["history"]
    fig = go.Figure()
    fig.add_bar(x=hist.index, y=hist.values, name="Actual (unusual spends removed)",
                marker_color="#9FCFC9")
    fig.add_scatter(x=list(hist.index) + [forecast["next_month"]],
                    y=list(forecast["trend"].values) + [forecast["prediction"]],
                    mode="lines+markers", name="Trend line + forecast",
                    line=dict(dash="dash", color="#0F766E"))
    fig.update_layout(title="Monthly spending and next-month forecast", yaxis_title="Rs")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Expected spend by category next month")
    cat_fc = forecast["by_category"].reset_index()
    cat_fc.columns = ["category", "amount"]
    if budgets:
        cat_fc["budget"] = cat_fc["category"].map(budgets)
        over = cat_fc[cat_fc["amount"] > cat_fc["budget"]]
        if not over.empty:
            st.warning("At this rate you'll go over budget next month in: "
                       + ", ".join(over["category"]))
    fig = px.bar(cat_fc, x="amount", y="category", orientation="h", color="category",
                 color_discrete_map=COLORS, labels={"amount": "Rs", "category": ""})
    fig.update_yaxes(categoryorder="total ascending")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.caption("Method: Linear Regression fits a straight line through past monthly totals "
               "and extends it one month ahead.")


# ===========================================================================
# 👤 Profile
# ===========================================================================
def profile_page():
    st.title("Profile")
    m1, m2, m3 = st.columns(3)
    m1.metric("Name", user["name"])
    m2.metric("Member since", datetime.fromisoformat(user["created_at"]).strftime("%d %b %Y"))
    m3.metric("Transactions saved", len(df))
    st.caption(f"Email: {user['email']}")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Change password")
        with st.form("pw_form", clear_on_submit=True):
            old = st.text_input("Current password", type="password")
            new = st.text_input("New password", type="password")
            new2 = st.text_input("Confirm new password", type="password")
            if st.form_submit_button("Update password", type="primary"):
                if new != new2:
                    st.error("New passwords do not match.")
                else:
                    error = db.change_password(user["id"], old, new)
                    if error:
                        st.error(error)
                    else:
                        st.success("Password updated.")
    with right:
        st.subheader("Danger zone")
        with st.container(border=True):
            sure = st.checkbox("I understand this cannot be undone")
            if st.button("Delete all my transactions", disabled=not sure):
                db.delete_transactions(user["id"])
                st.toast("All transactions deleted.")
                st.rerun()
            if user["email"] == DEMO_EMAIL:
                st.caption("The demo account itself can't be deleted.")
            elif st.button("Delete my account", type="primary", disabled=not sure):
                db.delete_user(user["id"])
                st.session_state.clear()
                st.rerun()


# ===========================================================================
# Show the chosen page
# ===========================================================================
PAGE_FUNCTIONS = {
    PAGES[0]: dashboard_page, PAGES[1]: add_page, PAGES[2]: transactions_page,
    PAGES[3]: budgets_page, PAGES[4]: subscriptions_page, PAGES[5]: unusual_page,
    PAGES[6]: forecast_page, PAGES[7]: profile_page,
}
PAGE_FUNCTIONS[page]()
