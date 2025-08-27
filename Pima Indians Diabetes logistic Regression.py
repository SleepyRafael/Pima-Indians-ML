import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Load data
data = pd.read_csv(r"C:\Users\arafa\OneDrive\Documents\ML journey\Pima Indians Diabetes\diabetes_fixed2.csv")

# Features and target
X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

# Split into train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Normalize features using training set mean/std
train_mean = np.mean(X_train, axis=0)
train_std = np.std(X_train, axis=0)

X_train = (X_train - train_mean) / train_std
X_test = (X_test - train_mean) / train_std

# Sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Cross-entropy loss
def calculate_error(outcome, predicted_outcome):
    log_error = -np.mean(outcome * np.log(predicted_outcome + 1e-15) + (1 - outcome) * np.log(1 - predicted_outcome + 1e-15))
    return log_error

# Predictions
def make_predictions(X, slopes, intercept):
    return sigmoid(np.dot(X, slopes) + intercept)

# Compute gradient for slopes
def slope_gradient(outcome, predicted_outcome, X):
    gradients = []
    for i in range(X.shape[1]):
        feature_gradient = -np.mean((outcome - predicted_outcome) * X[:, i])
        gradients.append(feature_gradient)
    return gradients

# Compute gradient for intercept
def intercept_gradient(outcome, predicted_outcome):
    return -np.mean(outcome - predicted_outcome)

# Gradient descent
def gradient_descent(X, y, learning_rate=0.0003, iterations=250000):
    slopes = np.zeros(X.shape[1])
    intercept = 0.0
    all_costs = []

    for i in range(iterations):
        prediction = make_predictions(X, slopes, intercept)
        cost = calculate_error(y, prediction)
        all_costs.append(cost)

        features_grad = slope_gradient(y, prediction, X)
        intercept_grad = intercept_gradient(y, prediction)

        slopes -= learning_rate * np.array(features_grad)
        intercept -= learning_rate * intercept_grad

        if i % 5000 == 0:
            print(f"Iteration: {i}, Cost: {cost:.6f}")

    # Plot cost over iterations
    plt.plot(all_costs)
    plt.xlabel('Iteration')
    plt.ylabel('Cost')
    plt.show()

    return slopes, intercept, all_costs

# Train the model
final_slopes, final_intercept, costs = gradient_descent(X_train, y_train)

# Evaluate on training set
train_predictions = make_predictions(X_train, final_slopes, final_intercept)
train_pred_classes = (train_predictions >= 0.5).astype(int)
train_accuracy = np.mean(train_pred_classes == y_train)
print(f"Training Accuracy: {train_accuracy * 100:.2f}%")

# Evaluate on test set
test_predictions = make_predictions(X_test, final_slopes, final_intercept)
test_pred_classes = (test_predictions >= 0.5).astype(int)
test_accuracy = np.mean(test_pred_classes == y_test)
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

thresholds = 100 # thresholds between 0 and 1, 100 of em
tpr_list = []
fpr_list = []
F1_list = []
for t in range(thresholds):
    y_pred = (test_predictions >= t / 100).astype(int)

    TP = np.sum((y_test == 1) & (y_pred == 1))
    FP = np.sum((y_test == 0) & (y_pred == 1))
    FN = np.sum((y_test == 1) & (y_pred == 0))
    TN = np.sum((y_test == 0) & (y_pred == 0))

    TPR = TP / (TP + FN)  # Recall / Sensitivity
    FPR = FP / (FP + TN)  # Fall-out
    Precision = TP / (TP + FP + 1e-15)  # avoid division by zero
    F1 = 2 * (Precision * TPR) / (Precision + TPR + 1e-15)
    tpr_list.append(TPR)
    fpr_list.append(FPR)
    F1_list.append(F1)

for i in range(len(F1_list)):
    if F1_list[i] == max(F1_list):
        best_threshold = i / 100
        best_F1 = F1_list[i]
        print(f"Best F1 Score: {best_F1:.4f} at threshold {best_threshold:.2f}")

plt.plot(fpr_list, tpr_list, marker='.')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()

# Use best threshold
best_threshold = 0.64
test_pred_classes = (test_predictions >= best_threshold).astype(int)
test_accuracy = np.mean(test_pred_classes == y_test)
print(f"Test Accuracy at threshold {best_threshold}: {test_accuracy * 100:.2f}%")


