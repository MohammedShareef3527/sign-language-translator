import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

dataset_folder = "dataset"

X = []
y = []

for file in os.listdir(dataset_folder):

    if file.endswith(".csv"):

        label = file.replace(".csv", "")

        df = pd.read_csv(dataset_folder + "/" + file, header=None)

        for _, row in df.iterrows():
            X.append(row.tolist())
            y.append(label)

print("Total Samples:", len(X))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

joblib.dump(model, "model.pkl")

print("Model saved as model.pkl")
