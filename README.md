[README.md](https://github.com/user-attachments/files/36260812/README.1.md)
# 🌲 Machine Learning: Random Forest & Core Algorithms

A learning repository combining **hands-on Random Forest work** (food delivery time prediction) with my **handwritten Machine Learning notes** covering the algorithms I studied, from linear regression to ensemble methods and clustering.

---

## 📁 Repository Structure

```
├── Random_Forest.ipynb        # Food Delivery Time prediction (Decision Tree → Random Forest)
├── Machine_Learning-4.pdf     # 35 pages of handwritten ML notes (GoodNotes)
├── Food_Delivery_Times.csv    # Dataset used in the notebook (add if size allows)
└── README.md
```

---

## 🍔 Project: Food Delivery Time Prediction

**Goal:** predict `Delivery_Time_min` for an order from distance, weather, traffic, time of day, vehicle type, preparation time and courier experience.

| Feature | Type |
|---|---|
| Distance_km | Numeric |
| Preparation_Time_min | Numeric |
| Courier_Experience_yrs | Numeric (30 missing) |
| Weather | Categorical (30 missing) |
| Traffic_Level | Categorical (30 missing) |
| Time_of_Day | Categorical (30 missing) |
| Vehicle_Type | Categorical |
| **Delivery_Time_min** | **Target (regression)** |

### Workflow in the notebook
1. **Load & inspect** the data (shape, dtypes, missing values, skewness).
2. **Target transformation:** log-transform of the delivery time to reduce skew (skewness 0.51 → -0.62).
3. **Preprocessing with a `Pipeline` + `ColumnTransformer`:**
   - Categorical: `SimpleImputer(most_frequent)` → `OneHotEncoder`
   - Numeric: `SimpleImputer(median)`
4. **Train/test split:** 80/20, `random_state=42`.
5. **Baseline: Decision Tree** (`max_depth=5`).
6. **Random Forest Regressor** (`n_estimators=100`).
7. **Hyperparameter search setup** with `RandomizedSearchCV`:
   - `n_estimators`: 100–500
   - `max_depth`: 3, 5, 7
   - `min_samples_leaf`: 1, 3, 5, 7
   - `max_features`: `sqrt`, 0.5, 1.0

### Results so far

| Model | Train R² | Test R² |
|---|---|---|
| Decision Tree (max_depth=5) | 0.825 | 0.748 |

> 🚧 **Work in progress:** Random Forest evaluation, the tuning run, the "predict a new order" demo and model saving (`joblib`) are still to be completed. Results will be added here once those cells are run.

---

## 📒 Handwritten Notes: What's Inside `Machine_Learning-4.pdf`

| # | Topic | Key ideas covered |
|---|---|---|
| 1 | **ML Overview** | Supervised vs unsupervised, regression vs classification, training data → model → hypothesis |
| 2 | **Linear Regression** | Best-fit line, hypothesis `hθ(x)=θ0+θ1x`, residual error, cost function (MSE), global minima |
| 3 | **Gradient Descent** | Update rule, learning rate, convergence |
| 4 | **Regression Metrics** | R², Adjusted R² (penalises useless predictors), MAE |
| 5 | **Overfitting & Underfitting** | Bias–variance trade-off, generalised model |
| 6 | **Ridge & Lasso** | L2 and L1 regularisation, penalty term λ |
| 7 | **Logistic Regression** | Why linear regression fails for classification, sigmoid, threshold, log-loss |
| 8 | **Class Imbalance** | Class weights |
| 9 | **Classification Metrics** | Confusion matrix, accuracy, precision, recall, F1-score |
| 10 | **Naive Bayes** | Bayes' theorem, worked loan-repayment example, Laplace smoothing |
| 11 | **K-Nearest Neighbours** | Classifier & regressor, Euclidean/Manhattan distance, choosing K, feature scaling |
| 12 | **Decision Tree** | Root/decision/leaf nodes, Gini impurity, weighted Gini, entropy, information gain |
| 13 | **Ensemble Learning** | Bagging, boosting, stacking, majority voting vs averaging, sampling with/without replacement |
| 14 | **Random Forest** | Random rows + random features, many trees, voting (classification) / average (regression) |
| 15 | **AdaBoost** | Weak learners (stumps), sample weights, error, alpha, weight updates |
| 16 | **XGBoost** | Start with average prediction, fit trees to errors, repeat until loss is minimal |
| 17 | **Unsupervised Learning** | Clustering vs supervised learning |
| 18 | **K-Means** | Centroids, iterative assignment, choosing K with WCSS |
| 19 | **Hierarchical Clustering** | Agglomerative clustering, dendrogram, single/complete/average linkage |

---

## 🧠 Quick Concept Summary

- **Bagging (Random Forest):** each tree learns from a random sample of rows (with replacement) and features; predictions are combined, so errors of individual trees average out.
- **Boosting (AdaBoost, XGBoost):** trees are built one after another, each focusing on the mistakes of the previous one.
- **Gini vs Entropy:** Gini is simpler and faster; entropy with information gain is used when choosing among many features.
- **KNN is distance-based:** features must be scaled (e.g. `StandardScaler`) or large-valued columns like salary dominate.
- **Adjusted R²** is preferred over R² when comparing models with different numbers of features.

---

## 🛠️ Tech Stack

`Python` · `Pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `scikit-learn`

## ▶️ How to Run

```bash
git clone https://github.com/anushkamandal93/<repo-name>.git
cd <repo-name>
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Random_Forest.ipynb
```

## 🔮 Next Steps
- [ ] Evaluate the Random Forest (R², MAE, RMSE) and compare with the Decision Tree
- [ ] Run `RandomizedSearchCV` and report the best parameters
- [ ] Plot feature importances
- [ ] Save the final model and add a prediction example
- [ ] Add notes on DBSCAN and SVM

## 👩‍💻 Author
**Anushka Mandal**: B.Tech CSE (Data Science), RGPV Bhopal
GitHub: [@anushkamandal93](https://github.com/anushkamandal93)
