import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print("1. Starting...")

print("2. Loading dataset...")
df = pd.read_excel("PCOS_data_without_infertility2.xlsx", sheet_name="Full_new")

print("3. Cleaning columns...")
df.columns = df.columns.str.strip()

print("4. Dropping unnecessary columns...")
df = df.drop(columns=["Sl. No", "Patient File No.", "Unnamed: 44"], errors='ignore' )

print("5. Selecting features...")

selected_features = [
    "Age (yrs)",
    "Weight (Kg)",
    "Height(Cm)",
    "BMI",
    "Pulse rate(bpm)",
    "Cycle(R/I)",
    "Cycle length(days)",
    "Weight gain(Y/N)",
    "hair growth(Y/N)",
    "Skin darkening (Y/N)",
    "Hair loss(Y/N)",
    "Pimples(Y/N)",
    "Fast food (Y/N)",
    "Reg.Exercise(Y/N)"
]

X = df[selected_features]
y = df["PCOS (Y/N)"]

print("6. Encoding...")
X = pd.get_dummies(X, drop_first=True)

print("Final Features:\n", X.columns)

print("7. Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("8. Training model...")
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight='balanced'
)

model.fit(X_train, y_train)

print("9. Evaluating...")
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

print("10. Saving model...")
joblib.dump(model, "pcos_model.pkl")
joblib.dump(X.columns, "model_features.pkl")

print("✅ DONE — Model ready!")