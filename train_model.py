"""Train and save the loan-approval model (RF.sav).

Follows the same steps as MY PROJECT.ipynb: fill the missing values, one-hot
encode the categorical columns, split 85/15, and fit a random forest.
Run it with the scikit-learn version pinned in requirements.txt so the saved
model and the deployed app always match:

    python train_model.py
"""
import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# The column order the model is trained on. streamlit_app.py builds its input
# row from model.feature_names_in_, so the two files can't drift apart.
FEATURES = [
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term",
    "Credit_History", "Male", "Married_yes",
    "Dependents_0", "Dependents_1", "Dependents_2", "Dependents_3+",
    "Graduate", "Self_Employed_yes", "Rural", "Semiurban", "Urban",
]

data = pd.read_csv("train.csv")

# Missing values: mode for the categorical columns, median for the numeric ones
for col in ["Gender", "Married", "Dependents", "Self_Employed", "Credit_History"]:
    data[col] = data[col].fillna(data[col].mode()[0])
for col in ["LoanAmount", "Loan_Amount_Term"]:
    data[col] = data[col].fillna(data[col].median())

# One-hot encoding, keeping the same dummy columns the notebook keeps
X = data[["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
          "Loan_Amount_Term", "Credit_History"]].copy()
X["Male"] = (data["Gender"] == "Male").astype(int)
X["Married_yes"] = (data["Married"] == "Yes").astype(int)
for level in ["0", "1", "2", "3+"]:
    X[f"Dependents_{level}"] = (data["Dependents"].astype(str) == level).astype(int)
X["Graduate"] = (data["Education"] == "Graduate").astype(int)
X["Self_Employed_yes"] = (data["Self_Employed"] == "Yes").astype(int)
for area in ["Rural", "Semiurban", "Urban"]:
    X[area] = (data["Property_Area"] == area).astype(int)
X = X[FEATURES]

# Target: Y -> 1 (approved), N -> 0 (not approved)
y = data["Loan_Status"].map({"Y": 1, "N": 0})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=3
)

classifier = RandomForestClassifier(
    n_estimators=1000, max_features=15, max_depth=5, bootstrap=True,
    random_state=3,
)
classifier.fit(X_train, y_train)

accuracy = accuracy_score(y_test, classifier.predict(X_test))
print(f"Training rows: {len(X_train)}   Test rows: {len(X_test)}")
print(f"Test accuracy: {accuracy:.4f}")

with open("RF.sav", "wb") as f:
    pickle.dump(classifier, f)
print("Saved RF.sav")
