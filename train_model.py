import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib

# Load dataset
df = pd.read_csv("dataset.csv")

# -------------------------------
# SELECT ONLY REQUIRED FEATURES
# -------------------------------
features = [
    "Age at enrollment",
    "Previous qualification",   # ✅ correct column
    "Scholarship holder",
    "Tuition fees up to date",
    "Displaced",
    "Gender",
    "Curricular units 1st sem (approved)",
    "Curricular units 2nd sem (approved)",
    "Unemployment rate",
    "GDP"
]

X = df[features]

# Target
mapping = {
    "Graduate": 0,
    "Enrolled": 1,
    "Dropout": 2
}
y = df["Target"].map(mapping)

# -------------------------------
# TRAIN TEST SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# SCALING
# -------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------------
# TRAIN MODEL
# -------------------------------
model = RandomForestClassifier()
model.fit(X_train, y_train)

# -------------------------------
# SAVE FILES
# -------------------------------
joblib.dump(model, "dropout_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("✅ Model trained and saved successfully!")