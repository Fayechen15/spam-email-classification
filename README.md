# Spam Email Classification with Machine Learning

Predicting whether an email is spam using supervised classification models on the [UCI Spambase dataset](https://archive.ics.uci.edu/dataset/94/spambase) (4,601 emails, 57 features).

## Overview
This project compares four classification models: K-Nearest Neighbors, Logistic Regression, Linear SVM, and RBF-kernel SVM. Each model's hyperparameters are tuned with 10-fold cross-validation. Starting from three hand-picked features, I then test whether adding more features improves the best model.

## Approach
1. **Feature selection**: Picked three predictors based on how spam is usually written: `char_freq_!` (urgency), `char_freq_$` (money and pricing), and `word_freq_free` (promotional language).
2. **Exploratory analysis**: All three features are heavily right-skewed and mostly zero, so I standardized them before using distance-based models.
3. **Modeling**: Used a stratified 75/25 train/test split. Each model runs in a `StandardScaler` pipeline, and `GridSearchCV` with 10-fold cross-validation tunes its hyperparameters.
4. **Feature expansion**: Reran the best model with three more features (`word_freq_remove`, `word_freq_money`, and a capital-letter run-length feature).

## Results

| Model | Features | Best parameters | CV accuracy | Test accuracy |
|---|---|---|---|---|
| KNN | 3 | k = 9 | 0.866 | 0.863 |
| Logistic Regression | 3 | C = 10 | 0.831 | 0.824 |
| Linear SVM | 3 | C = 1 | 0.840 | 0.836 |
| RBF SVM | 3 | C = 1, γ = 100 | 0.872 | 0.864 |
| **RBF SVM** | **6** | **C = 10, γ = 100** | **0.910** | **0.902** |

## Key Findings
- The non-linear models (RBF SVM, KNN) beat the linear models, which suggests the relationship between these features and spam is not purely linear.
- For KNN, very small k overfit (k = 1 scored 0.841) and large k underfit. Performance peaked around k = 9.
- Adding three features to the RBF SVM raised test accuracy from 86.4% to 90.2%.
- Cross-validation and test accuracy were close for every model, so the cross-validation estimates generalized well.

## Tools
Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · Google Colab

## How to Run
Open `spam_classification.ipynb` in Jupyter or Google Colab. Download `spambase.data` from the UCI link above, or use the course version `spam_dataset.csv`, and put it in the same directory.
