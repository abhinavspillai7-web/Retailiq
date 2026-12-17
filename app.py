import pandas as pd
import joblib
import streamlit as st
import db_connection as db
import plotly.express as px
from io import BytesIO
import plotly.io as pio
import plotly.graph_objects as go

pio.templates["retailiq"] = go.layout.Template(
    layout=dict(
        colorway=["#4b3280", "#e9b92f"],
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="DM Sans, sans-serif", color="#241b35"),
        title=dict(font=dict(size=20, color="#34205f"), x=0.02),
        xaxis=dict(showgrid=False, linecolor="#e5def0", automargin=True),
        yaxis=dict(gridcolor="#eee9f7", zeroline=False, automargin=True),
        margin=dict(l=60, r=30, t=70, b=50),
        hoverlabel=dict(bgcolor="#34205f", font=dict(color="#ffffff")),
    )
)
pio.templates.default = "retailiq"
model = joblib.load("random_forest_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")
st.set_page_config(page_title="RetailIQ", page_icon="📦", layout="wide")
st.markdown("""
<style>
@import url("https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap");
:root { --purple:#34205f; --yellow:#f5d34f; --lavender:#f4f1fb; --ink:#241b35; }
html, body, [class*="css"] { font-family:"DM Sans",sans-serif; }
.stApp { background:var(--lavender); color:var(--ink); }
[data-testid="stHeader"] { background:var(--lavender); }
[data-testid="stMainBlockContainer"] { max-width:1440px; padding-top:4rem; padding-bottom:3rem; }
h1,h2,h3 { color:var(--purple); font-weight:800; letter-spacing:-.03em; }

.retailiq-topbar { display:flex; justify-content:space-between; align-items:center; padding:12px 22px; margin-bottom:22px; background:#fff; border:1px solid #e8e1f4; border-radius:16px; box-shadow:0 4px 18px rgba(52,32,95,.05); }
.retailiq-brand { color:var(--purple); font-size:22px; font-weight:800; }
.retailiq-nav { color:#65577f; font-size:14px; font-weight:700; }
.retailiq-hero { background:linear-gradient(115deg,#34205f 0%,#50348a 100%); color:#fff; border-radius:22px; padding:30px 34px; margin-bottom:24px; box-shadow:0 12px 28px rgba(52,32,95,.15); }
.retailiq-hero h1 { color:#fff !important; font-size:clamp(30px,4vw,46px); margin:0 0 8px 0; }
.retailiq-hero p { color:#eee8fb; font-size:15px; margin:0; }
.retailiq-pill { display:inline-block; background:var(--yellow); color:var(--purple); font-size:12px; font-weight:800; padding:6px 11px; border-radius:30px; margin-bottom:12px; }

[data-testid="stMetric"] { background:#fff; border:1px solid #e9e2f4; border-radius:16px; padding:18px 20px; min-height:112px; box-shadow:0 5px 18px rgba(52,32,95,.06); }
[data-testid="stMetricLabel"] { color:#74678b; font-weight:700; }
[data-testid="stMetricValue"] { color:var(--purple); font-weight:800; }
[data-testid="stFileUploader"] { background:#fffdf4; border:1.5px dashed #d9bd43; border-radius:16px; padding:12px; }
[data-testid="stDataFrame"], [data-testid="stTable"] { background:#fff; border:1px solid #ebe5f4; border-radius:14px; padding:8px; }
[data-testid="stAlert"] { border-radius:13px; }

.stButton > button, .stDownloadButton > button { background:var(--yellow); color:var(--purple); border:0; border-radius:10px; font-weight:800; padding:.55rem 1.1rem; }
.stButton > button:hover, .stDownloadButton > button:hover { background:#e9c63d; color:var(--purple); border:0; }
hr { border-color:#e5def0; }
.restock-alert { display:flex; align-items:center; gap:16px; background:#c62828; border-left:8px solid #f5d34f; border-radius:14px; padding:18px 22px; margin:12px 0 16px 0; animation:pulse 1.6s infinite; }
.restock-icon { font-size:30px; }
.restock-title { color:#fff; font-size:20px; font-weight:800; }
.restock-text { color:#ffe5e5; font-size:14px; }
@keyframes pulse {
  0% { box-shadow:0 0 0 0 rgba(198,40,40,.55); }
  70% { box-shadow:0 0 0 12px rgba(198,40,40,0); }
  100% { box-shadow:0 0 0 0 rgba(198,40,40,0); }
}
@media (prefers-reduced-motion: reduce) { .restock-alert { animation:none; } }
</style>
""", unsafe_allow_html=True)
model = joblib.load("random_forest_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")
st.markdown("""
<div class="retailiq-topbar"><div class="retailiq-brand">RetailIQ</div><div class="retailiq-nav">Inventory intelligence&nbsp;&nbsp; • &nbsp;&nbsp;Dashboard&nbsp;&nbsp; • &nbsp;&nbsp;Upload and reports</div></div>
<div class="retailiq-hero"><span class="retailiq-pill">ML-POWERED INVENTORY MANAGEMENT</span><h1>Your shelves are talking.</h1><p>Turn inventory and demand data into clear priorities, timely alerts, and smarter restocking decisions.</p></div>
""", unsafe_allow_html=True)
st.subheader("Upload your inventory data")
st.caption("Add a CSV or Excel file to validate the data, predict inventory priority, and update your PostgreSQL records.")
upload_file=st.file_uploader("Drop your CSV or Excel file here",type=["csv","xlsx"])

required_columns = [
    "Product ID",
    "Store ID",
    "Date",
    "Inventory Level",
    "Units Sold",
    "Units Ordered",
    "Price",
    "Discount",
    "Promotion",
    "Competitor Pricing",
    "Epidemic",
    "Demand",
    "Category",
    "Region",
    "Weather Condition",
    "Seasonality"
]
numeric_columns = [
    "Inventory Level",
    "Units Sold",
    "Units Ordered",
    "Price",
    "Discount",
    "Promotion",
    "Competitor Pricing",
    "Epidemic",
    "Demand"
]
validation_rules = {
    "Inventory Level": (0, None),
    "Units Sold": (0, None),
    "Units Ordered": (0, None),
    "Price": (0, None),
    "Discount": (0, 100),
    "Promotion": (0, 1),
    "Competitor Pricing": (0, None),
    "Epidemic": (0, 1),
    "Demand": (0, None)
}
positive_columns = ["Price", "Competitor Pricing", "Demand"]
if upload_file!=None:
    if upload_file.name.endswith("csv"):
        df=pd.read_csv(upload_file)
        if len(set(required_columns).difference(df.columns)) == 0:
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            if df.isnull().sum().sum()==0:
                valid_data=True
                if df["Date"].isnull().any():
                    valid_data = False
                    st.error("Invalid or missing dates found in Date column.")
                df["Product ID"] = df["Product ID"].astype(str).str.strip()
                df["Store ID"] = df["Store ID"].astype(str).str.strip()
                if (df["Product ID"].eq("").any() or df["Store ID"].eq("").any()):
                    valid_data = False
                    st.error("Product ID and Store ID cannot be empty.")
                if (df["Product ID"].str.len().gt(10).any() or df["Store ID"].str.len().gt(4).any()):
                    valid_data = False
                    st.error("Product ID cannot exceed 10 characters and Store ID cannot exceed 4 characters.")
                for i in numeric_columns:
                    numeric_check=pd.to_numeric(df[i], errors="coerce")
                    invalid_values=numeric_check.isnull().sum()
                    df[i]=pd.to_numeric(df[i], errors="coerce")
                    if invalid_values>0:
                        valid_data=False
                        st.error(f"{i} contains {invalid_values} values")
                if valid_data==True:
                    for column, limits in validation_rules.items():
                        minimum = limits[0]
                        maximum = limits[1]
                        if column in positive_columns:
                            if (df[column] <= minimum).any():
                                valid_data = False
                                st.error(f"{column} must contain values greater than {minimum}")
                        else:
                            if (df[column] < minimum).any():
                                valid_data = False
                                st.error(f"{column} contains values below the minimum allowed value of {minimum}")

                        if maximum is not None and (df[column] > maximum).any():
                            valid_data = False
                            st.error(f"{column} contains values above the maximum allowed value of {maximum}")
                        if column in ["Promotion", "Epidemic"]:
                            if not df[column].isin([0, 1]).all():
                                valid_data = False
                                st.error(f"{column} must contain only 0 or 1")
                if (df["Category"].isin(["Electronics", "Clothing", "Groceries", "Toys", "Furniture"]).all()and df["Region"].isin(["North", "South", "East", "West"]).all()and df["Weather Condition"].isin(["Snowy", "Cloudy", "Sunny", "Rainy"]).all()and df["Seasonality"].isin(["Winter", "Spring", "Summer", "Autumn"]).all()):
                    pass
                else:
                    valid_data = False
                    st.error("Invalid categorical values. Please check Category, Region, Weather Condition, and Seasonality.")
                if valid_data==True:
                    original_df = df.copy()
                    df["Inventory Coverage"]=df["Inventory Level"]/df["Demand"]
                    df = pd.get_dummies(df,columns=["Category", "Region", "Weather Condition", "Seasonality"],dtype=int)
                    df = df.reindex(columns=feature_columns, fill_value=0)
                    y_pred=model.predict(df)
                    original_df["Predicted Priority"] = y_pred
                    st.dataframe(original_df.head())
                    st.write(original_df.shape)
                    st.subheader("Inventory Priority Predictions")
                    st.write(original_df["Predicted Priority"])
                    st.subheader("Priority Distribution")
                    st.write(original_df["Predicted Priority"].value_counts())
                    for product_id in original_df["Product ID"].unique():
                        db.cur.execute("INSERT INTO products (product_id)VALUES (%s)ON CONFLICT (product_id) DO NOTHING;", (product_id,))
                    for _, row in original_df[["Store ID", "Region"]].drop_duplicates().iterrows():
                        db.cur.execute(
                        """INSERT INTO stores (store_id, region) VALUES (%s, %s) ON CONFLICT (store_id) DO UPDATE SET region = EXCLUDED.region;""",
                        (row["Store ID"], row["Region"]))
                    for _, row in original_df.iterrows():
                        db.cur.execute(""" INSERT INTO inventory (
                                product_id, store_id, date, inventory_level, units_ordered,
                                price, discount, promotion, competitor_pricing,
                                weather_condition, seasonality, epidemic, category, priority)
                                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                                ON CONFLICT (product_id, store_id, date)
                                DO UPDATE SET
                                inventory_level = EXCLUDED.inventory_level,
                                units_ordered = EXCLUDED.units_ordered,
                                price = EXCLUDED.price,
                                discount = EXCLUDED.discount,
                                promotion = EXCLUDED.promotion,
                                competitor_pricing = EXCLUDED.competitor_pricing,
                                weather_condition = EXCLUDED.weather_condition,
                                seasonality = EXCLUDED.seasonality,
                                epidemic = EXCLUDED.epidemic,
                                category = EXCLUDED.category,
                                priority = EXCLUDED.priority;""",(row["Product ID"],row["Store ID"],
                                row["Date"].date(),
                                row["Inventory Level"],
                                row["Units Ordered"],
                                row["Price"],
                                row["Discount"],
                                row["Promotion"],
                                row["Competitor Pricing"],
                                row["Weather Condition"],
                                row["Seasonality"],
                                row["Epidemic"],
                                row["Category"],
                                row["Predicted Priority"]
                            ))
                    for _, row in original_df.iterrows():
                        db.cur.execute("""INSERT INTO sales (product_id,store_id,date,units_sold,demand)VALUES (%s, %s, %s, %s, %s)
                                        ON CONFLICT (product_id, store_id, date)
                                        DO UPDATE SET
                                        units_sold = EXCLUDED.units_sold,
                                        demand = EXCLUDED.demand;""",(row["Product ID"],row["Store ID"],row["Date"].date(),row["Units Sold"],row["Demand"]))
                    db.conn.commit()
                    db.cur.execute("""SELECT DISTINCT ON (product_id, store_id)product_id,store_id,date,inventory_level,category,priority
                    FROM inventory
                    ORDER BY product_id, store_id, date DESC;""")
                    latest_inventory = db.cur.fetchall()    
                    latest_col = db.cur.description 
                    column_names = [item[0] for item in latest_col]
                    latest_df=pd.DataFrame(latest_inventory,columns=column_names)
                    priority_high = original_df.loc[original_df["Predicted Priority"] == "High",["Product ID", "Store ID", "Date", "Inventory Level", "Category", "Predicted Priority"]]
                    high_count = len(priority_high)
                    db.cur.execute("SELECT COUNT(*) FROM products")
                    total_product=db.cur.fetchone()[0]
                    db.cur.execute("SELECT COUNT(*) FROM stores")
                    total_stores=db.cur.fetchone()[0]
                    db.cur.execute("SELECT COUNT(*) FROM inventory")
                    total_inventory=db.cur.fetchone()[0]
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        metric1=st.metric("total products",total_product)
                    with col2:
                        metric2=st.metric("total stores",total_stores)
                    with col3:
                        metric3=st.metric("inventory",total_inventory)
                    with col4:
                        metric4=st.metric("high priority",high_count)
                    priority_counts = latest_df['priority'].value_counts()
                    labels={"x": "Inventory Priority","y": "Number of Products"}
                    fig=px.bar(x=priority_counts.index,y=priority_counts.values,labels={"x": "Inventory Priority","y": "Number of Products"},title="Inventory Priority Distribution")
                    st.plotly_chart(fig,theme=None)
                    cat_inven=latest_df.groupby('category')['inventory_level'].sum()
                    fig1=px.bar(x=cat_inven.index,y=cat_inven.values,labels={"x":"Product Category","y":"Total Inventory Quantity"},title="Inventory by Category")
                    st.plotly_chart(fig1,theme=None)
                    store_inven=latest_df.groupby('store_id')['inventory_level'].sum()
                    fig2=px.bar(x=store_inven.index,y=store_inven.values,labels={"x":"store id","y":"Total Inventory Quantity"},title="store by inventory")
                    st.plotly_chart(fig2,theme=None)
                    db.cur.execute("""SELECT inventory.product_id,inventory.store_id,inventory.date, inventory.inventory_level,sales.demand from inventory join sales on inventory.product_id = sales.product_id
                    AND inventory.store_id = sales.store_id
                    AND inventory.date = sales.date""")
                    latest_demand = db.cur.fetchall()
                    demand_col = db.cur.description
                    col_names = [item[0] for item in demand_col]
                    demand_df = pd.DataFrame(latest_demand, columns=col_names)
                    demand_df['date'] = pd.to_datetime(demand_df['date'])
                    monthly_df = demand_df.groupby(
                        demand_df['date'].dt.to_period('M')
                    ).agg({
                        'inventory_level': 'mean',
                        'demand': 'mean'
                    }).reset_index()

                    monthly_df['date'] = monthly_df['date'].astype(str)
                    fig3 = px.line(
                        monthly_df,
                        x='date',
                        y=['inventory_level', 'demand'],
                        labels={
                            'date': 'Month',
                            'value': 'Average Quantity',
                            'variable': 'Metric'
                        },
                        title='Monthly Demand vs Inventory Trends',
                        markers=True
                    )
                    st.plotly_chart(fig3, key="monthly_demand_inventory",theme=None)
                    st.write("Monthly data:")
                    st.dataframe(monthly_df)

                    st.write("Highest inventory month:")
                    st.dataframe(monthly_df.nlargest(3, 'inventory_level'))

                    st.write("Highest demand month:")
                    st.dataframe(monthly_df.nlargest(3, 'demand'))
                    if not priority_high.empty:
                        st.markdown(f"""
                            <div class="restock-alert" role="alert">
                            <div class="restock-icon">🚨</div>
                            <div>
                            <div class="restock-title">URGENT: Restock required immediately!</div>
                            <div class="restock-text">{high_count} high-priority item(s) need attention. See the list below.</div>
                            </div>
                            </div>
                            """, unsafe_allow_html=True)
                        st.dataframe(priority_high)
                    else:
                        st.success("No immediate restocking required!")
                    csv_data = latest_df.to_csv(index=False)
                    st.download_button(
                        label="Download CSV Report",
                        data=csv_data,
                        file_name="retailiq_inventory_report.csv",
                        mime="text/csv"
                    )


            else:
                st.error(f"invalid dataset! contains {df.isnull().sum().sum()} missing values")
            
        else:
            missing_columns = set(required_columns).difference(df.columns)
            st.error(f"Invalid dataset! Missing required columns: {', '.join(missing_columns)}")

    elif upload_file.name.endswith("xlsx"):
        df=pd.read_excel(upload_file)
        if len(set(required_columns).difference(df.columns)) == 0:
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            if df.isnull().sum().sum()==0:
                valid_data=True
                if df["Date"].isnull().any():
                    valid_data = False
                    st.error("Invalid or missing dates found in Date column.")
                df["Product ID"] = df["Product ID"].astype(str).str.strip()
                df["Store ID"] = df["Store ID"].astype(str).str.strip()
                if (df["Product ID"].eq("").any() or df["Store ID"].eq("").any()):
                    valid_data = False
                    st.error("Product ID and Store ID cannot be empty.")
                if (df["Product ID"].str.len().gt(10).any() or df["Store ID"].str.len().gt(4).any()):
                    valid_data = False
                    st.error("Product ID cannot exceed 10 characters and Store ID cannot exceed 4 characters.")
                for i in numeric_columns:
                    numeric_check=pd.to_numeric(df[i], errors="coerce")
                    invalid_values=numeric_check.isnull().sum()
                    df[i]=pd.to_numeric(df[i], errors="coerce")
                    if invalid_values>0:
                        valid_data=False
                        st.error(f"{i} contains {invalid_values} values")
                if valid_data==True:
                    for column, limits in validation_rules.items():
                        minimum = limits[0]
                        maximum = limits[1]
                        if column in positive_columns:
                            if (df[column] <= minimum).any():
                                valid_data = False
                                st.error(f"{column} must contain values greater than {minimum}")
                        else:
                            if (df[column] < minimum).any():
                                valid_data = False
                                st.error(f"{column} contains values below the minimum allowed value of {minimum}")

                        if maximum is not None and (df[column] > maximum).any():
                            valid_data = False
                            st.error(f"{column} contains values above the maximum allowed value of {maximum}")
                        if column in ["Promotion", "Epidemic"]:
                            if not df[column].isin([0, 1]).all():
                                valid_data = False
                                st.error(f"{column} must contain only 0 or 1")
                if (df["Category"].isin(["Electronics", "Clothing", "Groceries", "Toys", "Furniture"]).all()and df["Region"].isin(["North", "South", "East", "West"]).all()and df["Weather Condition"].isin(["Snowy", "Cloudy", "Sunny", "Rainy"]).all()and df["Seasonality"].isin(["Winter", "Spring", "Summer", "Autumn"]).all()):
                    pass
                else:
                    valid_data = False
                    st.error("Invalid categorical values. Please check Category, Region, Weather Condition, and Seasonality.")
                if valid_data==True:
                    original_df = df.copy()
                    df["Inventory Coverage"]=df["Inventory Level"]/df["Demand"]
                    df = pd.get_dummies(df,columns=["Category", "Region", "Weather Condition", "Seasonality"],dtype=int)
                    df = df.reindex(columns=feature_columns, fill_value=0)
                    y_pred=model.predict(df)
                    original_df["Predicted Priority"] = y_pred
                    st.dataframe(original_df.head())
                    st.write(original_df.shape)
                    st.subheader("Inventory Priority Predictions")
                    st.write(original_df["Predicted Priority"])
                    st.subheader("Priority Distribution")
                    st.write(original_df["Predicted Priority"].value_counts())
                    for product_id in original_df["Product ID"].unique():
                        db.cur.execute("INSERT INTO products (product_id)VALUES (%s)ON CONFLICT (product_id) DO NOTHING;", (product_id,))
                    for _, row in original_df[["Store ID", "Region"]].drop_duplicates().iterrows():
                        db.cur.execute(
                        """INSERT INTO stores (store_id, region) VALUES (%s, %s) ON CONFLICT (store_id) DO UPDATE SET region = EXCLUDED.region;""",
                        (row["Store ID"], row["Region"]))
                    for _, row in original_df.iterrows():
                        db.cur.execute(""" INSERT INTO inventory (
                                product_id, store_id, date, inventory_level, units_ordered,
                                price, discount, promotion, competitor_pricing,
                                weather_condition, seasonality, epidemic, category, priority)
                                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                                ON CONFLICT (product_id, store_id, date)
                                DO UPDATE SET
                                inventory_level = EXCLUDED.inventory_level,
                                units_ordered = EXCLUDED.units_ordered,
                                price = EXCLUDED.price,
                                discount = EXCLUDED.discount,
                                promotion = EXCLUDED.promotion,
                                competitor_pricing = EXCLUDED.competitor_pricing,
                                weather_condition = EXCLUDED.weather_condition,
                                seasonality = EXCLUDED.seasonality,
                                epidemic = EXCLUDED.epidemic,
                                category = EXCLUDED.category,
                                priority = EXCLUDED.priority;""",(row["Product ID"],row["Store ID"],
                                row["Date"].date(),
                                row["Inventory Level"],
                                row["Units Ordered"],
                                row["Price"],
                                row["Discount"],
                                row["Promotion"],
                                row["Competitor Pricing"],
                                row["Weather Condition"],
                                row["Seasonality"],
                                row["Epidemic"],
                                row["Category"],
                                row["Predicted Priority"]
                            ))
                    for _, row in original_df.iterrows():
                        db.cur.execute("""INSERT INTO sales (product_id,store_id,date,units_sold,demand)VALUES (%s, %s, %s, %s, %s)
                                        ON CONFLICT (product_id, store_id, date)
                                        DO UPDATE SET
                                        units_sold = EXCLUDED.units_sold,
                                        demand = EXCLUDED.demand;""",(row["Product ID"],row["Store ID"],row["Date"].date(),row["Units Sold"],row["Demand"]))
                    db.conn.commit()
                    db.cur.execute("""SELECT DISTINCT ON (product_id, store_id)product_id,store_id,date,inventory_level,category,priority
                    FROM inventory
                    ORDER BY product_id, store_id, date DESC;""")
                    latest_inventory = db.cur.fetchall()    
                    latest_col = db.cur.description 
                    column_names = [item[0] for item in latest_col]
                    latest_df=pd.DataFrame(latest_inventory,columns=column_names)
                    priority_high = original_df.loc[original_df["Predicted Priority"] == "High",["Product ID", "Store ID", "Date", "Inventory Level", "Category", "Predicted Priority"]]
                    high_count = len(priority_high)
                    db.cur.execute("SELECT COUNT(*) FROM products")
                    total_product=db.cur.fetchone()[0]
                    db.cur.execute("SELECT COUNT(*) FROM stores")
                    total_stores=db.cur.fetchone()[0]
                    db.cur.execute("SELECT COUNT(*) FROM inventory")
                    total_inventory=db.cur.fetchone()[0]
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        metric1=st.metric("total products",total_product)
                    with col2:
                        metric2=st.metric("total stores",total_stores)
                    with col3:
                        metric3=st.metric("inventory",total_inventory)
                    with col4:
                        metric4=st.metric("high priority",high_count)
                    priority_counts = latest_df['priority'].value_counts()
                    labels={"x": "Inventory Priority","y": "Number of Products"}
                    fig=px.bar(x=priority_counts.index,y=priority_counts.values,labels={"x": "Inventory Priority","y": "Number of Products"},title="Inventory Priority Distribution")
                    st.plotly_chart(fig,theme=None)
                    cat_inven=latest_df.groupby('category')['inventory_level'].sum()
                    fig1=px.bar(x=cat_inven.index,y=cat_inven.values,labels={"x":"Product Category","y":"Total Inventory Quantity"},title="Inventory by Category")
                    st.plotly_chart(fig1,theme=None)
                    store_inven=latest_df.groupby('store_id')['inventory_level'].sum()
                    fig2=px.bar(x=store_inven.index,y=store_inven.values,labels={"x":"store id","y":"Total Inventory Quantity"},title="store by inventory")
                    st.plotly_chart(fig2,theme=None)
                    db.cur.execute("""SELECT inventory.product_id,inventory.store_id,inventory.date, inventory.inventory_level,sales.demand from inventory join sales on inventory.product_id = sales.product_id
                    AND inventory.store_id = sales.store_id
                    AND inventory.date = sales.date""")
                    latest_demand = db.cur.fetchall()
                    demand_col = db.cur.description
                    col_names = [item[0] for item in demand_col]
                    demand_df = pd.DataFrame(latest_demand, columns=col_names)
                    demand_df['date'] = pd.to_datetime(demand_df['date'])
                    monthly_df = demand_df.groupby(
                        demand_df['date'].dt.to_period('M')
                    ).agg({
                        'inventory_level': 'mean',
                        'demand': 'mean'
                    }).reset_index()

                    monthly_df['date'] = monthly_df['date'].astype(str)
                    fig3 = px.line(
                        monthly_df,
                        x='date',
                        y=['inventory_level', 'demand'],
                        labels={
                            'date': 'Month',
                            'value': 'Average Quantity',
                            'variable': 'Metric'
                        },
                        title='Monthly Demand vs Inventory Trends',
                        markers=True
                    )
                    st.plotly_chart(fig3, key="monthly_demand_inventory")
                    st.write("Monthly data:")
                    st.dataframe(monthly_df)

                    st.write("Highest inventory month:")
                    st.dataframe(monthly_df.nlargest(3, 'inventory_level'))

                    st.write("Highest demand month:")
                    st.dataframe(monthly_df.nlargest(3, 'demand'))
                    if not priority_high.empty:
                        st.markdown(f"""
                            <div class="restock-alert" role="alert">
                            <div class="restock-icon">🚨</div>
                            <div>
                            <div class="restock-title">URGENT: Restock required immediately!</div>
                            <div class="restock-text">{high_count} high-priority item(s) need attention. See the list below.</div>
                            </div>
                            </div>
                            """, unsafe_allow_html=True)
                        st.dataframe(priority_high)
                    else:
                        st.success("No immediate restocking required!")
                    excel_buffer = BytesIO()
                    with pd.ExcelWriter(excel_buffer) as writer:
                        latest_df.to_excel(
                            writer,
                            sheet_name="Inventory Report",
                            index=False
                        )
                    st.download_button(
                        label="Download Excel Report",
                        data=excel_buffer.getvalue(),
                        file_name="retailiq_inventory_report.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
            else:
                st.error(f"invalid dataset! contains {df.isnull().sum().sum()} missing values")
        else:
            missing_columns = set(required_columns).difference(df.columns)
            st.error(f"Invalid dataset! Missing required columns: {', '.join(missing_columns)}")
    else:
        st.warning("File not supported")