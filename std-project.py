# ============================================================
# STUDENT PERFORMANCE PREDICTION SYSTEM USING MACHINE LEARNING
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

print("All libraries imported successfully!")


# ============================================================
# 2. LOAD EXCEL DATASET
# ============================================================

df = pd.read_excel(r"C:\Users\ADMIN\Desktop\student_performance_dataset.xlsx")

print("\nDataset loaded successfully!")

print("\nFirst 5 records:")
print(df.head())


# ============================================================
# 3. UNDERSTANDING THE DATASET
# ============================================================

print("\nDataset Information:")
df.info()

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())


# ============================================================
# 4. DATA PREPROCESSING
# ============================================================

# Remove duplicate records

df = df.drop_duplicates()

# Numerical columns

numerical_columns = [
    "Study_Hours",
    "Attendance",
    "Previous_Marks",
    "Assignments",
    "Internal_Marks"
]

# Fill missing numerical values with median

for column in numerical_columns:
    df[column] = df[column].fillna(
        df[column].median()
    )

# Fill missing Final_Result with mode

df["Final_Result"] = df["Final_Result"].fillna(
    df["Final_Result"].mode()[0]
)

print("\nMissing values after preprocessing:")
print(df.isnull().sum())


# ============================================================
# 5. ENCODE PASS / FAIL
# ============================================================

label_encoder = LabelEncoder()

df["Final_Result"] = label_encoder.fit_transform(
    df["Final_Result"]
)

print("\nFinal_Result after encoding:")
print(df["Final_Result"].value_counts())

print("\nEncoding used:")

for number, label in enumerate(label_encoder.classes_):
    print(label, "=", number)


# ============================================================
# 6. EXPLORATORY DATA ANALYSIS
# ============================================================

# Study Hours vs Previous Marks

plt.figure(figsize=(8, 5))

sns.scatterplot(
    x="Study_Hours",
    y="Previous_Marks",
    data=df
)

plt.title("Study Hours vs Previous Marks")
plt.xlabel("Study Hours")
plt.ylabel("Previous Marks")

plt.show()


# Attendance vs Previous Marks

plt.figure(figsize=(8, 5))

sns.scatterplot(
    x="Attendance",
    y="Previous_Marks",
    data=df
)

plt.title("Attendance vs Previous Marks")
plt.xlabel("Attendance (%)")
plt.ylabel("Previous Marks")

plt.show()


# Pass / Fail Distribution

plt.figure(figsize=(6, 5))

sns.countplot(
    x="Final_Result",
    data=df
)

plt.title("Pass / Fail Distribution")
plt.xlabel("Final Result")
plt.ylabel("Number of Students")

plt.show()


# ============================================================
# 7. FEATURE SELECTION
# ============================================================

features = [
    "Study_Hours",
    "Attendance",
    "Previous_Marks",
    "Assignments",
    "Internal_Marks"
]

X = df[features]

y = df["Final_Result"]

print("\nSelected Features:")
print(features)


# ============================================================
# 8. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)


# ============================================================
# 9. FEATURE SCALING
# ============================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)


# ============================================================
# 10. CREATE MACHINE LEARNING MODELS
# ============================================================

logistic_model = LogisticRegression(
    random_state=42
)

decision_tree_model = DecisionTreeClassifier(
    random_state=42
)

naive_bayes_model = GaussianNB()

svm_model = SVC(
    random_state=42
)


# ============================================================
# 11. TRAIN THE MODELS
# ============================================================

logistic_model.fit(
    X_train_scaled,
    y_train
)

decision_tree_model.fit(
    X_train,
    y_train
)

naive_bayes_model.fit(
    X_train_scaled,
    y_train
)

svm_model.fit(
    X_train_scaled,
    y_train
)

print("\nAll four models trained successfully!")


# ============================================================
# 12. MAKE PREDICTIONS
# ============================================================

logistic_prediction = logistic_model.predict(
    X_test_scaled
)

decision_tree_prediction = decision_tree_model.predict(
    X_test
)

naive_bayes_prediction = naive_bayes_model.predict(
    X_test_scaled
)

svm_prediction = svm_model.predict(
    X_test_scaled
)


# ============================================================
# 13. MODEL EVALUATION FUNCTION
# ============================================================

def evaluate_model(model_name, actual, predicted):

    accuracy = accuracy_score(
        actual,
        predicted
    )

    precision = precision_score(
        actual,
        predicted,
        zero_division=0
    )

    recall = recall_score(
        actual,
        predicted,
        zero_division=0
    )

    f1 = f1_score(
        actual,
        predicted,
        zero_division=0
    )

    print("\n========================================")
    print(model_name)
    print("========================================")

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1-Score :", round(f1, 4))

    print("\nClassification Report:")

    print(
        classification_report(
            actual,
            predicted,
            zero_division=0
        )
    )

    return accuracy, precision, recall, f1


# ============================================================
# 14. EVALUATE LOGISTIC REGRESSION
# ============================================================

lr_results = evaluate_model(
    "Logistic Regression",
    y_test,
    logistic_prediction
)


# ============================================================
# 15. EVALUATE DECISION TREE
# ============================================================

dt_results = evaluate_model(
    "Decision Tree",
    y_test,
    decision_tree_prediction
)


# ============================================================
# 16. EVALUATE NAIVE BAYES
# ============================================================

nb_results = evaluate_model(
    "Naive Bayes",
    y_test,
    naive_bayes_prediction
)


# ============================================================
# 17. EVALUATE SVM
# ============================================================

svm_results = evaluate_model(
    "Support Vector Machine",
    y_test,
    svm_prediction
)


# ============================================================
# 18. MODEL COMPARISON TABLE
# ============================================================

results = pd.DataFrame({

    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Naive Bayes",
        "SVM"
    ],

    "Accuracy": [
        lr_results[0],
        dt_results[0],
        nb_results[0],
        svm_results[0]
    ],

    "Precision": [
        lr_results[1],
        dt_results[1],
        nb_results[1],
        svm_results[1]
    ],

    "Recall": [
        lr_results[2],
        dt_results[2],
        nb_results[2],
        svm_results[2]
    ],

    "F1_Score": [
        lr_results[3],
        dt_results[3],
        nb_results[3],
        svm_results[3]
    ]
})


print("\n========================================")
print("MODEL COMPARISON")
print("========================================")

print(
    results.round(4)
)


# ============================================================
# 19. MODEL COMPARISON GRAPH
# ============================================================

results_plot = results.set_index("Model")

results_plot.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Machine Learning Model Comparison")

plt.xlabel("Models")

plt.ylabel("Score")

plt.xticks(rotation=0)

plt.ylim(0, 1)

plt.legend(
    title="Metrics"
)

plt.tight_layout()

plt.show()


# ============================================================
# 20. CONFUSION MATRIX - LOGISTIC REGRESSION
# ============================================================

cm_lr = confusion_matrix(
    y_test,
    logistic_prediction
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm_lr,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix - Logistic Regression")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.show()


# ============================================================
# 21. CONFUSION MATRIX - DECISION TREE
# ============================================================

cm_dt = confusion_matrix(
    y_test,
    decision_tree_prediction
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm_dt,
    annot=True,
    fmt="d",
    cmap="Greens"
)

plt.title("Confusion Matrix - Decision Tree")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.show()


# ============================================================
# 22. CONFUSION MATRIX - NAIVE BAYES
# ============================================================

cm_nb = confusion_matrix(
    y_test,
    naive_bayes_prediction
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm_nb,
    annot=True,
    fmt="d",
    cmap="Oranges"
)

plt.title("Confusion Matrix - Naive Bayes")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.show()


# ============================================================
# 23. CONFUSION MATRIX - SVM
# ============================================================

cm_svm = confusion_matrix(
    y_test,
    svm_prediction
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm_svm,
    annot=True,
    fmt="d",
    cmap="Purples"
)

plt.title("Confusion Matrix - SVM")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.show()


# ============================================================
# 24. FIND BEST MODEL
# ============================================================

best_index = results["Accuracy"].idxmax()

best_model_name = results.loc[
    best_index,
    "Model"
]

best_accuracy = results.loc[
    best_index,
    "Accuracy"
]

print("\n========================================")
print("BEST MODEL")
print("========================================")

print("Best Model:", best_model_name)

print(
    "Best Accuracy:",
    round(best_accuracy * 100, 2),
    "%"
)


# ============================================================
# 25. SELECT BEST MODEL
# ============================================================

if best_model_name == "Logistic Regression":

    final_model = logistic_model
    use_scaling = True

elif best_model_name == "Decision Tree":

    final_model = decision_tree_model
    use_scaling = False

elif best_model_name == "Naive Bayes":

    final_model = naive_bayes_model
    use_scaling = True

else:

    final_model = svm_model
    use_scaling = True


# ============================================================
# 26. NEW STUDENT PREDICTION
# ============================================================

new_student = pd.DataFrame({

    "Study_Hours": [3],

    "Attendance": [80],

    "Previous_Marks": [65],

    "Assignments": [70],

    "Internal_Marks": [68]

})

print("\n========================================")
print("NEW STUDENT DETAILS")
print("========================================")

print(new_student)


# Scale the new student if required

if use_scaling:

    new_student_input = scaler.transform(
        new_student
    )

else:

    new_student_input = new_student


# Make prediction

prediction = final_model.predict(
    new_student_input
)


# Convert 0/1 back to Pass/Fail

predicted_result = label_encoder.inverse_transform(
    prediction
)


print("\n========================================")
print("STUDENT PERFORMANCE PREDICTION")
print("========================================")

print(
    "Predicted Result:",
    predicted_result[0]
)


# ============================================================
# 27. IDENTIFY AT-RISK STUDENTS
# ============================================================

if use_scaling:

    all_student_input = scaler.transform(X)

else:

    all_student_input = X


all_predictions = final_model.predict(
    all_student_input
)


# Convert predictions to Pass/Fail

df["Predicted_Result"] = label_encoder.inverse_transform(
    all_predictions
)


# Select students predicted as Fail

at_risk_students = df[
    df["Predicted_Result"] == "Fail"
]


print("\n========================================")
print("AT-RISK STUDENTS")
print("========================================")

print(at_risk_students)


# ============================================================
# 28. SAVE AT-RISK STUDENTS
# ============================================================

at_risk_students.to_excel(
    "at_risk_students.xlsx",
    index=False
)

print(
    "\nAt-risk student list saved successfully!"
)

print(
    "File name: at_risk_students.xlsx"
)


# ============================================================
# 29. FINAL PROJECT RESULT
# ============================================================

print("\n========================================")
print("PROJECT COMPLETED SUCCESSFULLY!")
print("========================================")

print(
    "Best Machine Learning Model:",
    best_model_name
)

print(
    "Best Accuracy:",
    round(best_accuracy * 100, 2),
    "%"
)

print(
    "Student Performance Prediction System "
    "is ready!"
)