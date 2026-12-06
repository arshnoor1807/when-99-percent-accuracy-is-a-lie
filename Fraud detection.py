
# Importing libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
    roc_curve
)


# Generating the synthetic dataset

X, y = make_classification(
    n_samples=2000,
    n_features=6,
    n_informative=4,
    n_redundant=1,
    weights=[0.98, 0.02],
    random_state=42
)

print("Shape of X:", X.shape)
print("Shape of y:", y.shape)

print("First 5 observations:")
print(X[:5])

print("First 5 labels:")
print(y[:5])


# Creating a DataFrame

df = pd.DataFrame(
    X,
    columns=[
        "feature_1",
        "feature_2",
        "feature_3",
        "feature_4",
        "feature_5",
        "feature_6"
    ]
)

df["fraud"] = y

print(df.head())
print(df.shape)


# Exploring class distribution

print("\nClass distribution:")
print(df["fraud"].value_counts())

print("\nClass distribution in percentage:")
print(df["fraud"].value_counts(normalize=True) * 100)


# Separating features and target

X = df.drop("fraud", axis=1)
y = df["fraud"]


# Splitting the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# Feature scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Scaled training data:", X_train.shape)
print("Scaled testing data:", X_test.shape)


# Training the original Logistic Regression model

model = LogisticRegression(
    random_state=42,
    max_iter=1000
)

model.fit(X_train, y_train)

print("Model training completed!")


# Making predictions at the default threshold (0.50)

y_pred = model.predict(X_test)

print("First 20 actual labels:")
print(y_test[:20].values)

print("\nFirst 20 predicted labels:")
print(y_pred[:20])


# Evaluating the original model

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)


# Getting predicted fraud probabilities

y_prob = model.predict_proba(X_test)[:, 1]

print("First 20 fraud probabilities:")
print(y_prob[:20])

print("\nMaximum fraud probability:")
print(y_prob.max())

print("Probabilities of actual fraud cases:")
print(y_prob[y_test.values == 1])


# Original model: threshold experiment (0.15)

threshold_015 = 0.15

y_pred_015 = (y_prob >= threshold_015).astype(int)

print("New confusion matrix:")
print(confusion_matrix(y_test, y_pred_015))

print("\nNew accuracy:",
      accuracy_score(y_test, y_pred_015))

print("New precision:",
      precision_score(y_test, y_pred_015, zero_division=0))

print("New recall:",
      recall_score(y_test, y_pred_015, zero_division=0))

print("New F1:",
      f1_score(y_test, y_pred_015, zero_division=0))


# Training class-weighted Logistic Regression

model_balanced = LogisticRegression(
    class_weight="balanced",
    random_state=42,
    max_iter=1000
)

model_balanced.fit(X_train, y_train)

print("Balanced model training completed!")


# Balanced model: default threshold (0.50)

y_pred_balanced = model_balanced.predict(X_test)

print("Balanced model confusion matrix:")
print(confusion_matrix(y_test, y_pred_balanced))


# Balanced model: threshold experiment (0.60)

y_prob_balanced = model_balanced.predict_proba(X_test)[:, 1]

threshold_060 = 0.60

y_pred_balanced_060 = (
    y_prob_balanced >= threshold_060
).astype(int)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_balanced_060))

print("\nAccuracy:",
      accuracy_score(y_test, y_pred_balanced_060))

print("Precision:",
      precision_score(y_test, y_pred_balanced_060, zero_division=0))

print("Recall:",
      recall_score(y_test, y_pred_balanced_060, zero_division=0))

print("F1 Score:",
      f1_score(y_test, y_pred_balanced_060, zero_division=0))


# Precision-Recall curve

precision_values, recall_values, thresholds = precision_recall_curve(
    y_test,
    y_prob_balanced
)

print("Precision values:")
print(precision_values)

print("\nRecall values:")
print(recall_values)

print("\nThreshold values:")
print(thresholds)

plt.plot(recall_values, precision_values)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")

plt.grid()
plt.show()


# Average Precision

ap = average_precision_score(
    y_test,
    y_prob_balanced
)

print("Average Precision:", ap)


# ROC curve and ROC-AUC

fpr, tpr, roc_thresholds = roc_curve(
    y_test,
    y_prob_balanced
)

auc = roc_auc_score(
    y_test,
    y_prob_balanced
)

print("False Positive Rate:")
print(fpr)

print("\nTrue Positive Rate:")
print(tpr)

print("\nROC AUC Score:", auc)

plt.plot(
    fpr,
    tpr,
    label=f"ROC Curve (AUC = {auc:.3f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")

plt.legend()
plt.grid()
plt.show()


# Comparing original model with balanced model

y_prob_original = model.predict_proba(X_test)[:, 1]

print(
    "Original ROC-AUC:",
    roc_auc_score(y_test, y_prob_original)
)

print(
    "Original Average Precision:",
    average_precision_score(y_test, y_prob_original)
)
