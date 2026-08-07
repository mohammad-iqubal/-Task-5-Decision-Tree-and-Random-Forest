
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# ==================================================
# 1. LOAD DATASET
# ==================================================

df = pd.read_csv("heart.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())


# ==================================================
# 2. DATA CLEANING
# ==================================================

# Remove duplicate rows
df = df.drop_duplicates()

# Remove missing values
df = df.dropna()

print("\nAfter Cleaning:")
print("Dataset Shape:", df.shape)


# ==================================================
# 3. SAVE CLEANED DATASET
# ==================================================

df.to_csv(
    "cleaned_heart.csv",
    index=False
)

print("\nCleaned dataset saved as cleaned_heart.csv")


# ==================================================
# 4. DEFINE FEATURES AND TARGET
# ==================================================

# Independent variables
X = df.drop("target", axis=1)

# Target variable
y = df["target"]


# ==================================================
# 5. TRAIN-TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# ==================================================
# 6. DECISION TREE CLASSIFIER
# ==================================================

tree_model = DecisionTreeClassifier(
    random_state=42
)

tree_model.fit(
    X_train,
    y_train
)


# Predictions
tree_train_pred = tree_model.predict(X_train)

tree_test_pred = tree_model.predict(X_test)


# Accuracy
tree_train_accuracy = accuracy_score(
    y_train,
    tree_train_pred
)

tree_test_accuracy = accuracy_score(
    y_test,
    tree_test_pred
)


print("\n========== DECISION TREE ==========")

print(
    "Training Accuracy:",
    tree_train_accuracy
)

print(
    "Testing Accuracy:",
    tree_test_accuracy
)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        tree_test_pred
    )
)


# ==================================================
# 7. VISUALIZE DECISION TREE
# ==================================================

plt.figure(
    figsize=(20, 10)
)

plot_tree(
    tree_model,
    feature_names=X.columns,
    class_names=[
        "No Disease",
        "Disease"
    ],
    filled=True,
    max_depth=3,
    fontsize=8
)

plt.title(
    "Decision Tree Classifier"
)

plt.show()


# ==================================================
# 8. CONTROL OVERFITTING
# ==================================================

controlled_tree = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

controlled_tree.fit(
    X_train,
    y_train
)


controlled_train_pred = controlled_tree.predict(
    X_train
)

controlled_test_pred = controlled_tree.predict(
    X_test
)


controlled_train_accuracy = accuracy_score(
    y_train,
    controlled_train_pred
)

controlled_test_accuracy = accuracy_score(
    y_test,
    controlled_test_pred
)


print("\n========== CONTROLLED DECISION TREE ==========")

print(
    "Training Accuracy:",
    controlled_train_accuracy
)

print(
    "Testing Accuracy:",
    controlled_test_accuracy
)


# ==================================================
# 9. RANDOM FOREST
# ==================================================

random_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

random_forest.fit(
    X_train,
    y_train
)


rf_pred = random_forest.predict(
    X_test
)


rf_accuracy = accuracy_score(
    y_test,
    rf_pred
)


print("\n========== RANDOM FOREST ==========")

print(
    "Random Forest Accuracy:",
    rf_accuracy
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        rf_pred
    )
)


# ==================================================
# 10. MODEL ACCURACY COMPARISON
# ==================================================

print("\n========== MODEL COMPARISON ==========")

print(
    "Decision Tree Accuracy:",
    tree_test_accuracy
)

print(
    "Controlled Tree Accuracy:",
    controlled_test_accuracy
)

print(
    "Random Forest Accuracy:",
    rf_accuracy
)


# ==================================================
# 11. FEATURE IMPORTANCE
# ==================================================

feature_importance = pd.Series(
    random_forest.feature_importances_,
    index=X.columns
)

feature_importance = feature_importance.sort_values(
    ascending=False
)


print("\n========== FEATURE IMPORTANCE ==========")

print(feature_importance)


# ==================================================
# 12. FEATURE IMPORTANCE GRAPH
# ==================================================

plt.figure(
    figsize=(10, 7)
)

feature_importance.sort_values().plot(
    kind="barh"
)

plt.xlabel(
    "Importance"
)

plt.ylabel(
    "Feature"
)

plt.title(
    "Random Forest Feature Importance"
)

plt.grid(True)

plt.show()


# ==================================================
# 13. CROSS-VALIDATION
# ==================================================

tree_cv_scores = cross_val_score(
    controlled_tree,
    X,
    y,
    cv=5,
    scoring="accuracy"
)


rf_cv_scores = cross_val_score(
    random_forest,
    X,
    y,
    cv=5,
    scoring="accuracy"
)


print("\n========== CROSS-VALIDATION ==========")

print(
    "Decision Tree CV Scores:",
    tree_cv_scores
)

print(
    "Decision Tree Mean CV Accuracy:",
    tree_cv_scores.mean()
)


print(
    "\nRandom Forest CV Scores:",
    rf_cv_scores
)

print(
    "Random Forest Mean CV Accuracy:",
    rf_cv_scores.mean()
)


# ==================================================
# 14. FINAL RESULT
# ==================================================

print("\n========== FINAL RESULT ==========")

print(
    f"Decision Tree Test Accuracy: "
    f"{tree_test_accuracy:.4f}"
)

print(
    f"Controlled Tree Test Accuracy: "
    f"{controlled_test_accuracy:.4f}"
)

print(
    f"Random Forest Test Accuracy: "
    f"{rf_accuracy:.4f}"
)

print(
    f"Decision Tree CV Accuracy: "
    f"{tree_cv_scores.mean():.4f}"
)

print(
    f"Random Forest CV Accuracy: "
    f"{rf_cv_scores.mean():.4f}"
)
