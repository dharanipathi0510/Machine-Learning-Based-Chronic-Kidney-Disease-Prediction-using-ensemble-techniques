import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix)
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import StackingClassifier, AdaBoostClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# ===============================
# LOAD DATASET
# ===============================
dataset = pd.read_csv("kidney_disease_1000.csv")

# ===============================
# BASIC CLEANING
# ===============================
dataset.replace("?", np.nan, inplace=True)
dataset = dataset.apply(lambda x: x.str.strip() if x.dtype == "object" else x)

# ===============================
# ENCODING
# ===============================
binary_map = {
    'normal':0,'abnormal':1,
    'notpresent':0,'present':1,
    'yes':1,'no':0,
    'good':1,'poor':0
}

cols_to_replace = ['rbc','pc','pcc','ba','htn','dm','cad','appet','pe','ane']

for col in cols_to_replace:
    if col in dataset.columns:
        dataset[col] = dataset[col].replace(binary_map)

# ===============================
# TARGET FIX
# ===============================
dataset['classification'] = dataset['classification'].astype(str).str.strip()

dataset['classification'] = dataset['classification'].replace({
    'ckd\t': 'ckd',
    'ckd ': 'ckd',
    '\tckd': 'ckd',
    'notckd ': 'notckd'
})

dataset['classification'] = dataset['classification'].map({'ckd':1,'notckd':0})
dataset = dataset.dropna(subset=['classification'])

# ===============================
# NUMERIC CONVERSION
# ===============================
numeric_cols = ['sg','al','su','bgr','bu','sc','sod','pot',
                'hemo','pcv','wbcc','rbcc']

for col in numeric_cols:
    dataset[col] = pd.to_numeric(dataset[col], errors='coerce')

# ===============================
# FEATURE SELECTION
# ===============================
features = ['sg','hemo','rbcc','htn']
X = dataset[features]
y = dataset['classification']

# ===============================
# SPLIT
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)

# ===============================
# HANDLE MISSING VALUES
# ===============================
train_median = X_train.median(numeric_only=True)
X_train = X_train.fillna(train_median)
X_test = X_test.fillna(train_median)

# ===============================
# ADD NOISE
# ===============================
X_train = X_train + np.random.normal(0, 0.01, X_train.shape)

# ===============================
# SCALING
# ===============================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ===============================
# MODELS
# ===============================
xgb = XGBClassifier(n_estimators=40, max_depth=2, learning_rate=0.1,
                    random_state=42, use_label_encoder=False, eval_metric='logloss')

lgbm = LGBMClassifier(n_estimators=40, num_leaves=2, max_depth=2, verbosity=-1)

ada = AdaBoostClassifier(n_estimators=40, learning_rate=0.5, random_state=42)

# ===============================
# STACKING (IMPROVED)
# ===============================
stack_model = StackingClassifier(
    estimators=[('xgb', xgb), ('lgbm', lgbm)],
    final_estimator=ada,
    cv=5,
    passthrough=True
)

# ===============================
# TRAIN
# ===============================
stack_model.fit(X_train_scaled, y_train)

# ===============================
# EVALUATION
# ===============================
train_pred = stack_model.predict(X_train_scaled)
test_pred = stack_model.predict(X_test_scaled)


print("\nSTACKING MODEL ACCURACY")
print("Training Accuracy :", round(accuracy_score(y_train, train_pred)*100,2), "%")
print("Testing Accuracy  :", round(accuracy_score(y_test, test_pred)*100,2), "%")

print("\nClassification Report\n")
print(classification_report(y_test, test_pred))

print("Confusion Matrix\n")
print(confusion_matrix(y_test, test_pred))

# ===============================
# CONFUSION MATRIX GRAPH
# ===============================
cm = confusion_matrix(y_test, test_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
from sklearn.metrics import precision_score, recall_score, f1_score

# Accuracy
accuracy = accuracy_score(y_test, test_pred)

# Precision
precision = precision_score(y_test, test_pred)

# Recall
recall = recall_score(y_test, test_pred)

# F1 Score
f1 = f1_score(y_test, test_pred)

print("\nEvaluation Metrics")
print("Accuracy :", round(accuracy*100,2), "%")
print("Precision:", round(precision*100,2), "%")
print("Recall   :", round(recall*100,2), "%")
print("F1 Score :", round(f1*100,2), "%")

from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# Get probability scores
y_prob = stack_model.predict_proba(X_test_scaled)[:, 1]

# Calculate ROC values
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

# Plot ROC Curve
plt.figure()
plt.plot(fpr, tpr, label="AUC = " + str(round(roc_auc, 2)))
plt.plot([0, 1], [0, 1], linestyle='--')  # Random line
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()
# ===============================
# LEARNING CURVE
# ===============================
X_full = X.fillna(train_median)
X_full_scaled = scaler.fit_transform(X_full)

train_sizes, train_scores, test_scores = learning_curve(
    stack_model, X_full_scaled, y, cv=5
)

plt.figure()
plt.plot(train_sizes, train_scores.mean(axis=1), label="Train")
plt.plot(train_sizes, test_scores.mean(axis=1), label="Validation")
plt.xlabel("Training Size")
plt.ylabel("Score")
plt.title("Learning Curve")
plt.legend()
plt.show()

# ===============================
# CROSS VALIDATION
# ===============================
cv_scores = cross_val_score(stack_model, X_full_scaled, y, cv=5)
print("\nAverage CV Accuracy:", round(cv_scores.mean()*100,2), "%")


# ===============================
# SAVE MODEL
# ===============================
pickle.dump(stack_model, open("Kidney_Model.pkl", "wb"))
pickle.dump(scaler, open("Scaler.pkl", "wb"))

print("\nModel saved successfully!")

# ===============================
# MANUAL INPUT
# ===============================
print("\nEnter Patient Details")

sg = float(input("Specific Gravity: "))
hemo = float(input("Hemoglobin: "))
rbcc = float(input("RBC Count: "))
htn = int(input("Hypertension (1/0): "))

patient = pd.DataFrame({
    'sg':[sg],
    'hemo':[hemo],
    'rbcc':[rbcc],
    'htn':[htn]
})

patient_scaled = scaler.transform(patient)
prediction = stack_model.predict(patient_scaled)

if prediction[0] == 1:
    print("Patient likely has CKD")
else:
    print("Patient likely does NOT have CKD")