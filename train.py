import pandas as pd 
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
import joblib
df=pd.read_csv("sales_data.csv")
for i in ["Category", "Region", "Weather Condition", "Seasonality"]:
    print(i, df[i].unique())
print(df.shape)
print(df.columns)
print(df.head())
print(df.info())
print(df["Date"].min())
print(df["Date"].max())
print(df["Product ID"].nunique())
print(df["Store ID"].nunique())
print(df.describe())
print(df.duplicated().sum())
print(df["Inventory Level"].value_counts().describe())
print("Unique inventory levels:")
print(df["Inventory Level"].nunique())
print("\nMost frequent inventory levels:")
print(df["Inventory Level"].value_counts().head(10))
print(df["Date"].nunique())
print(df.groupby(["Store ID", "Product ID"]).size().describe())
df["Date"]=pd.to_datetime(df["Date"])
sample = df[
    (df["Store ID"] == "S001") &
    (df["Product ID"] == "P0001")
]
sample = sample.sort_values("Date")
print(sample[["Date", "Inventory Level", "Units Sold", "Units Ordered", "Demand"]].head(10))
df["Inventory Coverage"] = df["Inventory Level"] / df["Demand"]
print(df["Inventory Coverage"].describe())
print((df["Inventory Coverage"] < 1).sum())
print(((df["Inventory Coverage"] >= 1) & (df["Inventory Coverage"] < 2)).sum())
print((df["Inventory Coverage"] >= 2).sum())
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values(["Store ID", "Product ID", "Date"])
df["Next Day Coverage"] = (
    df.groupby(["Store ID", "Product ID"])["Inventory Coverage"].shift(-1)
)
print(df[["Inventory Coverage", "Next Day Coverage"]].corr())
print(df["Next Day Coverage"].isna().sum())
df["Priority"] = pd.cut(
    df["Next Day Coverage"],
    bins=[-float("inf"), 1, 2, float("inf")],
    labels=["High", "Medium", "Low"],
    right=False
)
df = df.dropna(subset=["Priority"])
print(df["Priority"].value_counts())
print(df["Product ID"].unique())
print(df["Category"].unique())
print(df["Region"].unique())
print(df["Weather Condition"].unique())
print(df["Seasonality"].unique())
df=pd.get_dummies(df, prefix=None, prefix_sep='_', dummy_na=False, columns=["Category","Region","Weather Condition","Seasonality"], drop_first=True, dtype=int)
print(df.shape)
print(df.columns)
print(df.head())
df = df.sort_values("Date").reset_index(drop=True)
X = df.drop(columns=["Priority", "Next Day Coverage", "Date", "Store ID", "Product ID"])
y = df["Priority"]
feature_columns = X.columns.tolist()
dates=df["Date"].drop_duplicates().to_list()
split_index=int(len(dates)*.8)
split_date = dates[split_index]
train_mask = df["Date"] < split_date
test_mask = df["Date"] >= split_date
print(len(dates))
print(split_index)
print(split_date)
X_train = X.loc[train_mask]
X_test = X.loc[test_mask]
y_train = y.loc[train_mask]
y_test = y.loc[test_mask]
print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)
print(df["Date"].min())
print(df["Date"].max())
print(df["Date"].nunique())
logistic_model=Pipeline(
    steps=[("scaler",StandardScaler()),("classifier",LogisticRegression(max_iter=1000))]
)
logistic_model.fit(X_train,y_train)
y_pred=logistic_model.predict(X_test)
accuracy=accuracy_score(y_test,y_pred)
print("accuracy:",accuracy)
print(classification_report(y_test, y_pred))
decision_tree_model=DecisionTreeClassifier(random_state=42)
decision_tree_model.fit(X_train,y_train)
dt_pred=decision_tree_model.predict(X_test)
dt_accuracy=accuracy_score(y_test,dt_pred)
print("accuracy:",dt_accuracy)
print(classification_report(y_test, dt_pred))
random_forest_model=RandomForestClassifier(n_estimators=100, random_state=42,min_samples_leaf=5)
random_forest_model.fit(X_train,y_train)
rf_pred=random_forest_model.predict(X_test)
rf_accuracy=accuracy_score(y_test,rf_pred)
rf_tuned_train = random_forest_model.score(X_train, y_train)
rf_tuned_test = random_forest_model.score(X_test, y_test)
print("Training Accuracy:", rf_tuned_train)
print("Testing Accuracy:", rf_tuned_test)
print("accuracy:",rf_accuracy)
print(classification_report(y_test, rf_pred))
lr_cm=confusion_matrix(y_test,y_pred)
print(lr_cm)
dt_cm=confusion_matrix(y_test,dt_pred)
print(dt_cm)
rf_cm=confusion_matrix(y_test,rf_pred)
print(rf_cm)
rf_tuned_model = RandomForestClassifier(n_estimators=130,max_depth=15,random_state=42)
rf_tuned_model.fit(X_train,y_train)
rf_tuned_train = rf_tuned_model.score(X_train, y_train)
rf_tuned_test = rf_tuned_model.score(X_test, y_test)
print("Training Accuracy:", rf_tuned_train)
print("Testing Accuracy:", rf_tuned_test)
rf_tuned_pred=rf_tuned_model.predict(X_test)
rf_tuned_accuracy=accuracy_score(y_test,rf_tuned_pred)
print("accuracy:",rf_tuned_accuracy)
print(classification_report(y_test, rf_tuned_pred))
joblib.dump(random_forest_model, "random_forest_model.pkl")
joblib.dump(feature_columns, "feature_columns.pkl")
loaded_model=joblib.load("random_forest_model.pkl")
pred=loaded_model.predict(X_test)
print((pred == rf_pred).all())
print(df["Promotion"].unique())
print(df["Epidemic"].unique())
for i in ["Category", "Region", "Weather Condition", "Seasonality"]:
    print(i, df[i].unique())

