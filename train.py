import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("data/laptop_prices.csv")
features = ["Brand", "RAM", "Storage", "ScreenSize", "Weight", "CPU", "GPU", "OS"]
target = "Price"

X = df[features]
y = df[target]

categorical_features = ["Brand", "CPU", "GPU", "OS"]
numeric_features = ["RAM", "Storage", "ScreenSize", "Weight"]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

joblib.dump(model, "models/model.pkl")
joblib.dump(preprocessor, "models/preprocessor.pkl")
joblib.dump(StandardScaler(), "models/scaler.pkl")
print("Model files created successfully.")
