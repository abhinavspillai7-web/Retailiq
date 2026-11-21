import pandas as pd
df=pd.read_csv("sales_data.csv")
products=df[["Product ID"]].drop_duplicates()

