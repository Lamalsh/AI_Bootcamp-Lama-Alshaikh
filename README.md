# Customer Next-Month Spending - Classification Project

**Author:** Lama Alshaikh | **Program:** Tuwaiq AI Bootcamp | **Topic:** Supervised Learning (Classification)

Predict which customers will be **high spenders next month**, using their purchase history and profile information, and compare seven classification algorithms.

---

## 1. Problem Statement

An e-commerce company wants to know **which customers will spend at least 250 SAR next month**, so it can focus retention and marketing efforts on them.

- **Task:** binary classification
- **Target:** `high_spender_next_month` = 1 if the customer's net spending in **October 2026** is >= 250 SAR, otherwise 0 (customers with no October purchases count as 0 spend)
- **Prediction date:** 2026-09-30. Only information available on or before this date is used as input.

## 2. Dataset Description

Two raw files provided by the bootcamp:

| File | Rows x Columns | One row = |
|---|---|---|
| `customer_profiles_challenge.csv` | 420 x 11 | one customer |
| `customer_transactions_challenge.csv` | 4,887 x 13 | one order line of a customer |

The tables are linked by `customer_id` (one customer to many transactions). The final modeling table has **one row per customer (420 rows)**.

**Time windows**

| Window | Dates | Use |
|---|---|---|
| Historical | 2026-06-01 to 2026-09-30 | build features |
| Target | 2026-10-01 to 2026-10-31 | build the target only |

**Target balance:** 217 customers (51.7%) not high, 203 (48.3%) high - the classes are almost balanced, so accuracy is a meaningful metric.

**Net order spend** (used to build the target and the spending features):
`item_subtotal - discount + shipping_fee - refund`, floored at 0 for delivered and returned orders; cancelled orders count as 0.

## 3. Exploratory Data Analysis

Main findings (EDA on the training part only, so the test set stays untouched):

- Spending-size features separate the classes best (single-feature ROC-AUC): `historical_net_spend` 0.74, `frequency_orders` 0.68, `total_quantity` 0.66, `category_diversity` 0.64.
- `recency_days` is below 0.5 (0.42): recently active customers are more likely to be high spenders.
- `monthly_spend_trend_slope` looks weak (0.53) but the High class has a much wider spread, which led to volatility features.
- Loyalty tier shows a clear order: the share of high spenders rises from Bronze (~0.33) to Silver (~0.53), Gold (~0.63) and Platinum (~0.77).
- Demographics (age, income, household size, tenure) and discount, promo, return and cancellation rates are close to AUC 0.5.
- City and marketing opt-in show almost no difference between classes.

![class split plots](images/feature_distributions.png)

## 4. Data Preprocessing

**Data quality issues found and handled**

| Issue | Action |
|---|---|
| 17 exact duplicate transaction rows, 9 transaction IDs with conflicting records | removed exact duplicates, kept the first record per ID, preserved conflicts for audit (4,861 transactions remain) |
| 20 transactions with a missing order date | excluded (guessing a date could leak October into the history) |
| Inconsistent order-status labels (case, spaces) | cleaned to delivered / returned / cancelled |
| Invalid ages (-3, 0, 122, 145) and household sizes (0, 18) | set to missing, imputed later inside the pipeline |
| Missing income (18), tenure (8), preferred channel (12) | handled inside the pipeline (no leakage) |
| Mixed date formats in `order_date` and `customer_since` | parsed to datetime |

**Modeling preprocessing (fitted on training data only, inside sklearn pipelines)**

- Numeric: median imputation + `StandardScaler`
- Categorical: most-frequent imputation + one-hot encoding (`drop="first"`, unknown categories ignored)
- Train/test split: 80/20, `random_state=42`, stratified by the target (336 train / 84 test; the test set has 43 not-high and 41 high customers)

**Leakage audit**

- No October data is used as input; October is used only to build `y`.
- `october_net_spend` (the target source) is excluded.
- `app_sessions_30d` and `support_tickets_90d` are excluded because their measurement windows are not documented and may include October.
- `avg_order_value`, `avg_monthly_purchase_frequency` and `high_household_flag` are excluded as redundant.

## 5. Feature Engineering

All features use June-September data only.

| Group | Examples |
|---|---|
| RFM | `recency_days`, `frequency_orders`, `historical_net_spend` |
| Order behavior | `total_quantity` |
| Discounts and promotions | `discount_rate`, `promo_usage_rate` |
| Returns and cancellations | `return_rate`, `cancellation_rate` |
| Variety and preference | `category_diversity`, `app_order_share` |
| Time-based | `monthly_spend_trend_slope` |
| Added after EDA | `months_above_250`, `active_months`, `last_2m_avg_spend`, `recent_vs_overall`, `abs_trend_slope`, `avg_days_between_orders`, `loyalty_tier_ord` (loyalty tier as an ordered 0-3 scale), `spend_to_income` |
| Profile | `customer_tenure_days` and cleaned age, income, household size, preferred channel |

**Feature selection**

1. Redundant features (absolute correlation >= 0.85, weaker one dropped): `max_month_spend`, `spend_std`, `last_month_spend`, `spend_to_income`, `total_quantity`. This leaves 21 numeric features plus `preferred_channel`.
2. `SelectKBest` inside each model's pipeline (k and the score function - ANOVA F or mutual information - are tuned by cross-validation, so each fold selects features from its own training part only).

Four of the models that used selection agreed on the same core features: `historical_net_spend`, `months_above_250`, `abs_trend_slope`, `loyalty_tier_ord` and `app_order_share`.

## 6. Model Implementation

Seven classifiers, each in a pipeline (`preprocessor` -> `SelectKBest` -> model, except Naive Bayes, which has its own preprocessing). Hyperparameters were tuned with `GridSearchCV` (5-fold stratified CV, scoring = F1) on the training set only.

| Model | Selected hyperparameters | Feature selection |
|---|---|---|
| Logistic Regression | C=0.1, penalty=l1 | k=5 (mutual information) |
| KNN | n_neighbors=7, weights=uniform | k=8 (mutual information) |
| Decision Tree | criterion=gini, max_depth=7, min_samples_leaf=3, min_samples_split=2 | all features |
| Random Forest | n_estimators=200, max_depth=3, min_samples_leaf=10, max_features=sqrt | all features |
| Gradient Boosting | n_estimators=100, learning_rate=0.05, max_depth=1, subsample=0.8 | k=5 (mutual information) |
| SVC | kernel=rbf, C=10, gamma=0.01 | k=10 (mutual information) |
| Naive Bayes (hybrid) | alpha= 5.0 , var_smoothing=0.01| k_num= 8, score_func = f_classif |

**Hybrid Naive Bayes:** `GaussianNB` for numeric features (after a quantile-to-normal transform) and `CategoricalNB` for categorical features; the two log-posteriors are combined and the class prior is subtracted once.

## 7. Model Comparison

All models are evaluated on the same held-out test set (84 customers) at the default threshold 0.5. Sorted by average rank across the five metrics:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Avg rank |
|---|---|---|---|---|---|---|
| **Gradient Boosting** | 0.667 | 0.676 | 0.610 | 0.641 | **0.763** | **2.1** |
| Decision Tree | 0.667 | 0.638 | 0.732 | 0.682 | 0.687 | 2.9 |
| Logistic Regression | 0.631 | 0.609 | 0.683 | 0.644 | 0.735 | 3.7 |
| KNN | 0.643 | 0.657 | 0.561 | 0.605 | 0.729 | 4.0 |
| Naive Bayes (hybrid) | 0.631 | 0.614 | 0.659 | 0.635 | 0.732 | 4.3 |
| Random Forest | 0.619 | 0.629 | 0.537 | 0.579 | 0.742 | 5.1 |
| SVC | 0.619 | 0.655 | 0.463 | 0.543 | 0.720 | 5.9 |
| *Baseline: majority class* | 0.512 | 0.000 | 0.000 | 0.000 | 0.500 | - |
| *Baseline: always "High"* | 0.488 | 0.488 | 1.000 | 0.656 | 0.500 | - |

![model comparison](images/model_comparison.png)
![ROC curves](images/roc_curves.png)

**Uncertainty:** with only 84 test customers, accuracy and AUC each have a standard error of about +/-0.05. 95% bootstrap intervals (1,000 resamples of the test set):

[TODO: paste the bootstrap table - Accuracy 95% CI and ROC-AUC 95% CI for each model]

Repeated 5-fold CV ROC-AUC on the training set (3 repeats), as a second opinion:

[TODO: paste the repeated-CV table]

## 8. Best Model

**Gradient Boosting** performed best overall:

- Highest ROC-AUC (0.763) and highest precision (0.676), tied-highest accuracy (0.667), and the best average rank (2.1).
- Its cross-validation F1 on the training set (0.660) is close to its test F1 (0.641), so its performance holds up on unseen data. KNN (CV F1 0.67 vs 0.61 on test), Random Forest (0.642 vs 0.579) and SVC (0.665 vs 0.543) dropped by more.
- The Decision Tree has the highest F1 and recall, but the lowest ROC-AUC (0.687), and its F1 (0.682) is only slightly above the trivial "always predict High" baseline (0.656).

**Why it performed better (likely reasons):**

- The best configuration uses shallow trees (depth 1), a small learning rate and 80% row sampling, so it builds an additive model with strong built-in regularization - well suited to a small (336 training rows), noisy dataset.
- Boosting corrects the errors of previous trees one after another, so it captures step-like effects (for example the number of months above 250 SAR, or loyalty tier) that the linear model cannot, and it avoids the high variance of a single tree.
- Selecting 5 features removed weak, noisy columns.

**Confusion matrix (Gradient Boosting, threshold 0.5):** 31 true negatives, 12 false positives, 16 false negatives, 25 true positives.

![Gradient Boosting confusion matrix](images/cm_Gradient_Boosting.png)

**Important caveat:** the differences between the top models are within the noise of an 84-row test set (see the intervals above). Gradient Boosting is the best choice on this split and the most consistent, but the evidence does not prove it is much better than Logistic Regression, which is nearly as good with a simpler, interpretable model.

## 9. Evaluation Results

- Metrics: accuracy, precision, recall, F1-score, confusion matrix and ROC-AUC (table above; confusion matrices for every model are in `images/`).
- Every model beats the majority-class accuracy of 0.512 by 0.11-0.15.
- **Threshold exploration (not used in the table):** lowering the decision threshold trades precision for recall. For example, Gradient Boosting at a threshold of 0.30 reached recall 0.88 but precision fell to 0.57 and accuracy to 0.62. Because the classes are balanced and accuracy dropped, the default 0.5 was kept; a business that cares more about catching every high spender could choose a lower threshold.

## 10. Conclusion

- Next-month high spenders can be predicted moderately well (best ROC-AUC 0.76, accuracy about 0.67 against a 0.51 baseline).
- Past spending level and consistency matter most: `historical_net_spend`, `months_above_250`, volatility of monthly spend and loyalty tier.
- Demographic and discount-related features add little.

**Limitations**

- Small dataset (420 customers; 84 in the test set), so differences between the top models are not statistically clear.
- Only four months of history and one target month.
- `app_sessions_30d` and `support_tickets_90d` were excluded because their time windows are unknown; they might help if confirmed to be pre-cutoff.

**Ideas for improvement**

- Collect more history and validate on several future months instead of one random split.
- Add more behavioral features (for example product-category spend trends).
- Use repeated or nested cross-validation for a firmer model ranking.

## 11. Repository Structure and How to Run

```
.
|-- README.md
|-- classification_customer_spending.ipynb   # full workflow: EDA -> features -> models -> comparison
|-- data/                                    # customer_profiles_challenge.csv, customer_transactions_challenge.csv
|-- images/                                  # figures used in this README
|-- results_classification_final.csv         # final comparison table
`-- requirements.txt
```

```bash
pip install -r requirements.txt
jupyter notebook classification_customer_spending.ipynb   # Kernel > Restart & Run All
```

**Libraries:** pandas, numpy, scikit-learn, scipy, matplotlib, seaborn, jupyter.
