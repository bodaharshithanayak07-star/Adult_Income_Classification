import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("adult.csv")

# Remove spaces from text columns
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# Remove rows with missing values
df.replace("?", pd.NA, inplace=True)
df.dropna(inplace=True)

# Convert all categorical columns to numbers
df = pd.get_dummies(df, drop_first=True)

# Split features and target
X = df.drop("income_>50K", axis=1)
y = df["income_>50K"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "model.pkl")
joblib.dump(list(X.columns), "columns.pkl")

print("Model trained and saved successfully!")