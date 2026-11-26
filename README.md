# Smart Expense Analyzer

A website that turns Indian bank / UPI SMS into a personal finance dashboard: login and signup, automatic categories (machine learning), budgets with alerts, subscription detection, unusual spend alerts and a next-month forecast.

## Run

```
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501 and click **Try the demo account**
(or log in with `demo@expense.com` / `demo1234`).

To rebuild the data and model from scratch:

```
python generate_data.py
python train_model.py
```

Delete `data/app.db` to remove all accounts and start fresh.

See **GUIDE.md** for a full explanation of every page and file, the results, and viva questions.

## Screenshots

Taken from the running app with the demo account.

| Login | Dashboard |
|---|---|
| ![Login](screenshots/00_login.png) | ![Dashboard](screenshots/01_dashboard.png) |

| Budgets | Forecast |
|---|---|
| ![Budgets](screenshots/04_budgets.png) | ![Forecast](screenshots/07_forecast.png) |

| Subscriptions | Unusual spends |
|---|---|
| ![Subscriptions](screenshots/05_subscriptions.png) | ![Unusual spends](screenshots/06_unusual_spends.png) |

| Add transactions | Transactions |
|---|---|
| ![Add transactions](screenshots/02_add_transactions.png) | ![Transactions](screenshots/03_transactions.png) |
