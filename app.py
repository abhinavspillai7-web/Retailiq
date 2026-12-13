import pandas as pd
import joblib
import streamlit as st
import db_connection as db
import plotly.express as px
model = joblib.load("random_forest_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")
st.title("RetailIQ")
st.subheader("ML-Powered Inventory Priority Management")
upload_file=st.file_uploader("upload your inventory dataset  here",type=["csv","xlsx"])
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
                    priority_high=latest_df[latest_df['priority'] == 'High']
                    high_count=priority_high.shape[0]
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
                    st.plotly_chart(fig)
                    cat_inven=latest_df.groupby('category')['inventory_level'].sum()
                    fig1=px.bar(x=cat_inven.index,y=cat_inven.values,labels={"x":"Product Category","y":"Total Inventory Quantity"},title="Inventory by Category")
                    st.plotly_chart(fig1)
                    store_inven=latest_df.groupby('store_id')['inventory_level'].sum()
                    fig2=px.bar(x=store_inven.index,y=store_inven.values,labels={"x":"store id","y":"Total Inventory Quantity"},title="store by inventory")
                    st.plotly_chart(fig2)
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
                    priority_high=latest_df[latest_df['priority'] == 'High']
                    high_count=priority_high.shape[0]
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
                    st.plotly_chart(fig)
                    cat_inven=latest_df.groupby('category')['inventory_level'].sum()
                    fig1=px.bar(x=cat_inven.index,y=cat_inven.values,labels={"x":"Product Category","y":"Total Inventory Quantity"},title="Inventory by Category")
                    st.plotly_chart(fig1)
                    store_inven=latest_df.groupby('store_id')['inventory_level'].sum()
                    fig2=px.bar(x=store_inven.index,y=store_inven.values,labels={"x":"store id","y":"Total Inventory Quantity"},title="store by inventory")
                    st.plotly_chart(fig2)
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
            else:
                st.error(f"invalid dataset! contains {df.isnull().sum().sum()} missing values")
        else:
            missing_columns = set(required_columns).difference(df.columns)
            st.error(f"Invalid dataset! Missing required columns: {', '.join(missing_columns)}")
    else:
        st.warning("File not supported")