import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from catboost import CatBoostClassifier
import matplotlib.pyplot as plt

# =============================
# 1. LOAD YOUR DATA
# =============================
df = pd.read_csv("train3.csv")

# Target variable
TARGET = "Exited"

# Features
features = [
    'CreditScore','Tenure','NumOfProducts','HasCrCard',
    'Gender_Female','Gender_Male',
    'Age_Balance','Age_Active','Credit_Geo_Ger','Credit_Geo_Fra','Credit__Geo_Spa',
    'Balance_to_Salary','Products_per_Year','Card_Activity',
    'Log_Balance','Log_Salary','Age_Bin'
]

X = df[features]
y = df[TARGET]

# =============================
# 2. TRAIN/TEST SPLIT (STRATIFIED)
# =============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Check imbalance
print("Target distribution in training set:")
print(y_train.value_counts(normalize=True))

# =============================
# 3. CATBOOST MODEL FOR IMBALANCED DATA
# =============================
# CatBoost handles imbalance with scale_pos_weight parameter

pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)

model = CatBoostClassifier(
    iterations=500,
    learning_rate=0.1,
    depth=6,
    scale_pos_weight=pos_weight,
    random_state=42,
    eval_metric='AUC',
    verbose=100,
    use_best_model=True,
    od_type='Iter',
    od_wait=50
)

# =============================
# 4. TRAIN THE MODEL
# =============================
model.fit(
    X_train, y_train,
    eval_set=(X_test, y_test),
    plot=False
)

# =============================
# 5. PREDICT + EVALUATE
# =============================
y_pred_prob = model.predict_proba(X_test)[:,1]
y_pred = (y_pred_prob > 0.5).astype(int)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("AUC Score:")
print(roc_auc_score(y_test, y_pred_prob))

# =============================
# 6. FEATURE IMPORTANCE PLOT
# =============================
importances = model.get_feature_importance()
indices = np.argsort(importances)

# plt.figure(figsize=(10, 14))
# plt.barh(range(len(indices)), importances[indices])
# plt.yticks(range(len(indices)), [features[i] for i in indices])
# plt.title("CatBoost Feature Importance")
# plt.show()

# =============================
# 7. PREDICT ON TEST DATA
# =============================
# Load test data
test_df = pd.read_csv("test2.csv")

# Select same features used in training
X_test_data = test_df[features]

# Get predictions
y_pred_prob_test = model.predict_proba(X_test_data)[:,1]
y_pred_test = (y_pred_prob_test > 0.5).astype(int)
id = test_df['id']

# =============================
# 8. CREATE SUBMISSION FILE
# =============================
submission = pd.DataFrame({
    'id': id,
    'Probability': y_pred_prob_test
})

submission.to_csv('submission2.csv', index=False)
print("Submission file created: submission2.csv")
print("\nFirst 10 predictions:")
print(submission.head(10))