"""
Predictive Modeling Using Machine Learning
Dataset: Titanic (classic supervised learning benchmark) via seaborn
Goal: Predict passenger survival
"""
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc, classification_report

sns.set_theme(style="whitegrid")
OUT = "/home/claude/p2_predictive/"

df = sns.load_dataset("titanic")
print(df.shape)
print(df.isna().sum())

# Cleaning / feature prep
df = df[["survived","pclass","sex","age","sibsp","parch","fare","embarked"]].copy()
df['age'] = df['age'].fillna(df['age'].median())
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
le_sex = LabelEncoder(); df['sex'] = le_sex.fit_transform(df['sex'])
le_emb = LabelEncoder(); df['embarked'] = le_emb.fit_transform(df['embarked'])

X = df.drop(columns="survived")
y = df["survived"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
}

results = {}
plt.figure(figsize=(7,6))
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    results[name] = acc
    print(f"\n== {name} == acc={acc:.3f}")
    print(classification_report(y_test, preds))

    # ROC curve
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test)[:,1]
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.2f})")

plt.plot([0,1],[0,1],'k--', alpha=0.4)
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Model Comparison")
plt.legend()
plt.tight_layout(); plt.savefig(OUT + "roc_curves.png", dpi=150); plt.close()

# Best model confusion matrix
best_name = max(results, key=results.get)
best_model = models[best_name]
preds = best_model.predict(X_test)
cm = confusion_matrix(y_test, preds)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", xticklabels=["Did not survive","Survived"], yticklabels=["Did not survive","Survived"])
plt.title(f"Confusion Matrix - {best_name}")
plt.ylabel("Actual"); plt.xlabel("Predicted")
plt.tight_layout(); plt.savefig(OUT + "confusion_matrix.png", dpi=150); plt.close()

# Feature importance (Random Forest)
rf = models["Random Forest"]
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(7,5))
sns.barplot(x=importances.values, y=importances.index, palette="crest")
plt.title("Feature Importance (Random Forest)")
plt.tight_layout(); plt.savefig(OUT + "feature_importance.png", dpi=150); plt.close()

# Accuracy comparison chart
plt.figure(figsize=(6,4))
sns.barplot(x=list(results.keys()), y=list(results.values()), palette="viridis")
plt.ylim(0,1); plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.xticks(rotation=15)
plt.tight_layout(); plt.savefig(OUT + "accuracy_comparison.png", dpi=150); plt.close()

print("\nBest model:", best_name, results[best_name])
import json
with open(OUT + "results.json","w") as f:
    json.dump({"accuracies": results, "best_model": best_name, "best_acc": results[best_name],
               "feature_importance": importances.to_dict()}, f, indent=2)
