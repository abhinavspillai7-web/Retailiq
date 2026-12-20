# 📦 RetailIQ – ML-Powered Inventory Priority Management

RetailIQ is an end-to-end machine learning and analytics application that helps retailers find out which products need restocking first. Upload an inventory and sales file, and RetailIQ validates it, predicts a **High / Medium / Low** priority for every record with a Random Forest model, stores the results in PostgreSQL, and presents them in an interactive Streamlit dashboard.

> *RetailIQ turns raw retail inventory and sales data into actionable inventory priority predictions through an integrated machine learning and database system.*

![Upload and preview](screenshots/01-upload-and-preview.png)

---

## ✨ Features

- **ML priority classification** – Random Forest predicts High, Medium or Low priority per record
- **CSV and Excel upload** (`.csv`, `.xlsx`) with thorough validation
- **PostgreSQL storage** of products, stores, inventory and sales with upsert (`ON CONFLICT`) logic
- **Interactive dashboard** – KPIs, priority distribution, inventory by category and by store
- **Historical trend analysis** – monthly demand vs. inventory, top-3 inventory and demand months
- **Restocking alerts** for the latest High-priority product–store combinations
- **Downloadable reports** in CSV and Excel formats

## 🖼️ Screenshots

| Predictions & KPIs | Priority & category charts |
|---|---|
| ![Predictions](screenshots/02-predictions-and-kpis.png) | ![Charts](screenshots/03-priority-and-category-charts.png) |

| Store chart & demand/inventory trends | Monthly data, alerts & report download |
|---|---|
| ![Trends](screenshots/04-store-chart-and-trends.png) | ![Alerts](screenshots/05-monthly-data-alerts-report.png) |

---

## 🧰 Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core language |
| Pandas | Data processing, cleaning, feature engineering |
| Scikit-learn | Random Forest model development |
| Joblib | Saving/loading the trained model |
| PostgreSQL + Psycopg2 | Relational storage and historical queries |
| Streamlit | Web interface |
| Plotly | Interactive charts |
| OpenPyXL | Excel reading and report generation |

---

## 🔄 How It Works

```
Upload → Validate → Feature Engineering → Align Features → Random Forest Prediction
      → Save to PostgreSQL → Dashboard → Analytics → Restocking Alerts → Reports
```

1. **Upload** a CSV or Excel file in the Streamlit app.
2. **Validate** required columns, missing values, dates, numeric ranges, IDs and categories.
3. **Engineer features** – compute `Inventory Coverage = Inventory Level / Demand` and one-hot encode categorical columns with `pd.get_dummies()`.
4. **Align** the encoded data to the columns saved in `feature_columns.pkl` (missing columns filled with 0).
5. **Predict** priority with `random_forest_model.pkl`.
6. **Store** products, stores, inventory and sales in PostgreSQL. Existing `(Product ID, Store ID, Date)` rows are updated, and older history is kept.
7. **Visualise** the latest snapshot (via `DISTINCT ON`) and historical trends.

### Inventory coverage guide

The model does the classification; these thresholds give a rule-based interpretation of the result.

| Inventory Coverage | Priority | Suggested action |
|---|---|---|
| Below 1 | High | Restock immediately |
| 1 to below 2 | Medium | Monitor inventory |
| 2 or above | Low | No immediate restocking required |

---

## 📁 Project Structure

```
RetailIQ/
├── app.py                    # Streamlit application and UI
├── db_connection.py          # PostgreSQL connection
├── train.py                  # Trains the Random Forest model
├── import_data.py            # Database data import
├── random_forest_model.pkl   # Trained model
├── feature_columns.pkl       # Feature columns expected by the model
├── sales_data.csv            # Training / evaluation dataset
├── requirements.txt
├── README.md
└── screenshots/
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- PostgreSQL installed and running

### 1. Clone and install

```bash
git clone <your-repo-url>
cd RetailIQ

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Set up the database

Create a PostgreSQL database and configure the connection details in `db_connection.py` (host, port, database name, user, password).

```sql
CREATE DATABASE retailiq;
```

The application uses these tables:

| Table | Key fields |
|---|---|
| `products` | Product ID, Product Name, Category |
| `stores` | Store ID, Region |
| `inventory` | Inventory ID, Product ID, Store ID, Date, Inventory Level, Units Ordered, Price, Discount, Promotion, Competitor Pricing, Weather Condition, Seasonality, Epidemic, Category, **Priority** |
| `sales` | Sales ID, Product ID, Store ID, Date, Units Sold, Demand |
| `suppliers`, `purchase_orders` | Reserved for future expansion (not used in the main workflow) |

`inventory` and `sales` use `(Product ID, Store ID, Date)` as a unique combination to prevent duplicate daily entries.

### 3. (Optional) Retrain the model

The repository includes a trained model. To retrain it from `sales_data.csv`:

```bash
python train.py
```

This regenerates `random_forest_model.pkl` and `feature_columns.pkl`.

### 4. Run the app

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 📄 Input Data Format

Uploaded files must contain these columns:

`Date, Store ID, Product ID, Category, Region, Inventory Level, Units Sold, Units Ordered, Price, Discount, Weather Condition, Promotion, Competitor Pricing, Seasonality, Epidemic, Demand`

| Column | Rule |
|---|---|
| Inventory Level, Units Sold, Units Ordered | Non-negative |
| Price, Competitor Pricing, Demand | Greater than 0 |
| Discount | 0 – 100 |
| Promotion, Epidemic | 0 or 1 |
| Product ID | Non-empty, max 10 characters |
| Store ID | Non-empty, max 4 characters |
| Category | Electronics, Clothing, Groceries, Toys, Furniture |
| Region | North, South, East, West |
| Weather Condition | Snowy, Cloudy, Sunny, Rainy |
| Seasonality | Winter, Spring, Summer, Autumn |

Files with missing columns, missing values, invalid dates or out-of-range values are rejected with an error message.

---

## 🤖 Model Details

- **Algorithm:** Random Forest Classifier
- **Dataset:** ~76,000 records, 16 columns (Jan 2022 – Jan 2024)
- **Split:** chronological, with a split date of 31 Aug 2023 (60,700 train / 15,200 test)

| Metric | Result |
|---|---:|
| Training accuracy | 99.20% |
| Testing accuracy | 72.72% |

| Class | Recall |
|---|---:|
| High | 43% |
| Medium | 57% |
| Low | 86% |

The gap between training and testing accuracy points to some overfitting, and recall for High priority is relatively low, so some critical records may be missed. Use the predictions together with the coverage thresholds above.

---

## ⚠️ Limitations

- Model generalisation and High-priority recall can be improved
- Does not predict an exact reorder quantity
- Depends on the quality of uploaded data (no live inventory sync)
- No automatic purchase-order generation yet

## 🔮 Future Scope

- Demand forecasting with time-series models
- Restocking quantity prediction
- Supplier integration and automatic purchase orders
- Real-time sync with billing / warehouse systems
- Hyperparameter tuning, feature selection and class balancing
- User authentication and role-based access
- Email / notification alerts
- Profitability and stock-turnover analytics

---

## 📝 License

This project is licensed under the [MIT License](LICENSE).

Copyright (c) 2026 Abhinav
