# Pima Indians Diabetes Prediction
Training Accuracy: 76.87%
Test Accuracy: 75.32%
Best F1 Score: 0.6809 at threshold 0.64
Test Accuracy at threshold 0.64: 80.52%
## Description
This project implements a **logistic regression model from scratch** to predict diabetes using the Pima Indians Diabetes dataset. The model is trained using **gradient descent** (no scikit-learn classifier used) to demonstrate the underlying mechanics of logistic regression.

## Features
- Data normalization using training set mean and standard deviation
- Sigmoid activation function
- Cross-entropy loss calculation
- Gradient computation for slopes (weights) and intercept
- Model training via gradient descent
- ROC curve and F1 score analysis across different thresholds
- Evaluation on both training and test datasets

## Project Structure
- `diabetes_fixed2.csv` - dataset  
- `Pima Indians Diabetes Linear Regression.py` - Python script implementing logistic regression from scratch  
- `.gitignore` - ignores unnecessary files and datasets  
- `README.md` - this file

## How to Run
Clone the repo:
```bash
git clone https://github.com/SleepyRafael/Pima-Indians-ML.git
```

Install dependencies:
```bash
pip install pandas numpy matplotlib scikit-learn
```

Run the Python script:
```bash
python "Pima Indians Diabetes Linear Regression.py"
```

## Outputs
Example output:
```text
Iteration: 0, Cost: 0.693147
Iteration: 5000, Cost: 0.602312
...
Training Accuracy: 78.12%
Test Accuracy: 76.30%
F1 Score at threshold 0.50: 0.7350
```

- ROC curve is plotted with **False Positive Rate** on the X-axis and **True Positive Rate** on the Y-axis.

## Notes & Tips
- The script normalizes features using the training set mean/std, so do **not** normalize using the test set statistics.
- The `.gitignore` should exclude large data files (e.g., `*.csv`) if you don't want to push datasets to GitHub. Consider adding a sample data file `diabetes_sample.csv` (small) for demonstration and keep the full dataset out of the repo or in a `Data/` folder excluded from Git.
- If you want to reproduce results exactly, set `random_state` in `train_test_split` (this script already uses `random_state=42`).

## License
This project is released under the MIT License. See the `LICENSE` file for details.
