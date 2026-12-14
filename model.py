import pandas as pd 
from sklearn.base import clone
from sklearn.model_selection import train_test_split

df = pd.read_csv("urbandata_cleaned.csv")
print("Data Shape -",df.shape)

print("Failure values", df["failure"].unique())

X = df.drop(columns=["failure", "inspector_id"], errors="ignore")
Y = df["failure"].astype(int)

print("\nClass Distribution:")
print(Y.value_counts())
print("\nClass Distribution (%):")
print((Y.value_counts(normalize=True) * 100).round(2))

X_dev, X_test, Y_dev, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42, stratify=Y)
X_train, X_val, Y_train, Y_val = train_test_split(X_dev, Y_dev, test_size=0.25, random_state=42, stratify=Y_dev)

print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))



from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

categorical = ["inspection_season", "inspection_window"]
numerical = [col for col in X.columns if col not in categorical]

numerical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),   
    ("onehot", OneHotEncoder(handle_unknown="ignore"))  
])
preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical),
    ("categorical", categorical_pipeline, categorical)
])

print("Numerical features:", numerical)
print("Categorical features:", categorical)



from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score)

experiments = []

for c in[0.01, 0.1,1, 10, 100]:
    experiments.append(("Logistic Regression", f"(C={c})", LogisticRegression(C=c, max_iter = 2000, random_state=42)))

for depth in [2,3,5,8,10]:
     experiments.append(("Decision Tree", f"(Depth={depth})", DecisionTreeClassifier(max_depth = depth, random_state=42)))

for neurons in[5, 10, 20, 50, 100]:
    experiments.append(("Neural Network", f"(Neurons={neurons})", MLPClassifier(hidden_layer_sizes=(neurons,), max_iter = 2000, random_state=42)))

results= []
trained_models = []

for model_name, config, clf in experiments:
    pipe = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", clf)
    ])
    pipe.fit(X_train, Y_train)

    Y_pred = pipe.predict(X_val)
    Y_prob = pipe.predict_proba(X_val)[:, 1]
    accuracy = accuracy_score(Y_val, Y_pred)
    precision = precision_score(Y_val, Y_pred, zero_division=0)
    recall = recall_score(Y_val, Y_pred)
    f1 = f1_score(Y_val, Y_pred)
    roc_auc = roc_auc_score(Y_val, Y_prob)

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc,
        "Config": config
    })
    trained_models.append((model_name, pipe))

df_results = pd.DataFrame(results)
print(df_results.round(4).to_string(index = False))
df_results.to_csv("validation_results.csv", index=False)

best_index = df_results["F1 Score"].idxmax()
best_config = df_results.loc[best_index]
print("\nBest Validation Configuration")
print(best_config)


final_model = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("classifier", LogisticRegression(C=1, max_iter = 2000, random_state=42))
])
final_model.fit(X_dev, Y_dev)

print("FInal model: Logistic Regression (C=1)")
print("FInal training records:", len(X_dev))

Y_test_pred = final_model.predict(X_test)
Y_test_prob = final_model.predict_proba(X_test)[:, 1]
test_accuracy = accuracy_score(Y_test, Y_test_pred)
test_precision = precision_score(Y_test, Y_test_pred, zero_division=0)
test_recall = recall_score(Y_test, Y_test_pred)
test_f1 = f1_score(Y_test, Y_test_pred)
test_roc_auc = roc_auc_score(Y_test, Y_test_prob)

test_results = {
    "Accuracy": test_accuracy,
    "Precision": test_precision,
    "Recall": test_recall,
    "F1 Score": test_f1,
    "ROC AUC": test_roc_auc
}

print("FInal test Results")
for metric, value in test_results.items():
    print(f"{metric}: {value:.4f}")

pd.DataFrame([test_results]).to_csv(
    "final_test_results.csv", index=False
)

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

cm = confusion_matrix(Y_test, Y_test_pred, labels =[0,1])
print("Confusion Matrix:\n", cm)

display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Failure","Failure"])
display.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)

best_results = df_results.groupby("Model")["F1 Score"].max()

plt.figure(figsize=(8, 5))
ax = best_results.plot(
    kind="bar",
    color=["steelblue", "seagreen", "orange"]
)

ax.bar_label(ax.containers[0], fmt="%.4f")

plt.title("Best Validation F1 Score by Model")
plt.ylabel("F1 Score")
plt.xlabel("Model")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=300)



feature_names = final_model.named_steps["preprocessor"].get_feature_names_out()
coefficients = final_model.named_steps["classifier"].coef_[0]
importance = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
}).sort_values(by="Coefficient", key=abs, ascending=False)
importance["Importance"] = importance["Coefficient"].abs()

print("Feature Importance:\n", importance.round(4).to_string(index=False))
importance.to_csv("feature_importance.csv", index=False)

importance["Feature"] = importance["Feature"].str.replace("numerical__", "")
importance["Feature"] = importance["Feature"].str.replace("categorical__", "")
importance["Feature"] = importance["Feature"].str.replace("_", " ").str.title()

top_features = importance.head(10).sort_values("Importance")
plt.figure(figsize=(9, 5))
plt.barh(top_features["Feature"], top_features["Importance"], color="blue")

plt.title("Top 10 Predictive Features")
plt.xlabel("Absolute Logistic Regression Coefficient")
plt.tight_layout()
plt.savefig("top_features.png", dpi=300)

plt.close("all")

import joblib
joblib.dump(final_model, "final_model.joblib")
print("\nFinal model saved successfully")

import sklearn
import sys
print("\nEnvironment Information:")
print("\nPython version:", sys.version)
print("scikit-learn version:", sklearn.__version__)
print("pandas version:", pd.__version__)