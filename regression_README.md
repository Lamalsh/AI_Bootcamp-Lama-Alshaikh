# Customer Next-Month Spending Prediction (Regression)

Predicting how much each e-commerce customer will spend in **October 2026**, using only behaviour and profile information available on **30 September 2026**. Six supervised regression algorithms are tuned and compared.

---

## 1. Problem Statement

An e-commerce company wants to estimate **how much each customer will spend next month**, so it can plan marketing and retention actions.

- **Task:** supervised regression
- **Target:** `october_net_spend` – a customer's net spending (SAR) between 2026-10-01 and 2026-10-31
- **Prediction date (cut-off):** 2026-09-30
- **Rule:** no October information may be used as a model input (it is used only to build the target)

## 2. Dataset Description

Two raw files, joined on `customer_id` (one customer → many transactions):

| File | Rows | Columns | Description |
|---|---|---|---|
| `customer_profiles_challenge.csv` | 420 | 11 | One row per customer: city, loyalty tier, age, household size, income, preferred channel, marketing opt-in, sign-up date, etc. |
| `customer_transactions_challenge.csv` | 4,887 | 13 | One row per order line: date, product category, quantity, item subtotal, discount, shipping fee, refund, order status, sales channel, payment method, promo code |

**Time windows**

| Window | Dates | Use |
|---|---|---|
| Historical | 2026-06-01 → 2026-09-30 | Build model features |
| Target | 2026-10-01 → 2026-10-31 | Build `october_net_spend` only |

The final modeling table has **one row per customer (420 rows)**.

## 3. Repository Structure

```
├── README.md
├── requirements.txt
├── Lama_Customer_Spending_Regression_Student_Workbook.ipynb   # full analysis, all 6 models
└── data/
    ├── customer_profiles_challenge.csv
    └── customer_transactions_challenge.csv
```

> If you place the CSVs in a `data/` folder, update `CUSTOMERS_PATH` and `TRANSACTIONS_PATH` in the first notebook cell accordingly.

## 4. Exploratory Data Analysis & Data Quality

The raw data was deliberately messy. Issues found and how they were handled:

| Issue | Evidence | Handling |
|---|---|---|
| Missing values (profiles) | `customer_since` 8, `annual_income_sar` 18, `preferred_channel` 12 | Income/age/household imputed **after** the train/test split; channel → `Unknown` |
| Missing values (transactions) | `order_date` 20, `product_category` 35, `payment_method` 28 | Rows without a date are excluded from features and target (a guessed date could leak October into history) |
| Duplicates | 17 exact duplicate transaction rows; 9 transaction IDs with conflicting records | Exact duplicates removed; first record kept per `transaction_id`; conflicts preserved for audit |
| Invalid ages | min −3, max 145 | Ages ≤ 0 or > 100 set to missing, then imputed |
| Household size | zeros and values up to 18 | Zero → missing; very high values flagged during review |
| Quantity / subtotal | negative quantities, negative subtotals, subtotals up to 22,000 | Net spend is clipped at 0; extreme values reviewed, not blindly deleted |
| Inconsistent labels | city and loyalty-tier casing / spacing / aliases | Standardised (`strip`, `casefold`, alias mapping) |
| Mixed date formats | `YYYY-MM-DD` and `DD/MM/YYYY` | Parsed with `format="mixed", dayfirst=True` |

### Target definition – *Net Order Spend*

For each transaction:

```
net_order_spend = item_subtotal − discount + shipping_fee − refund      (floored at 0)
```

- **Delivered / Returned** orders count (returns reduce spend through the refund amount)
- **Cancelled** orders count as 0
- Customers with no October purchases get `october_net_spend = 0`

### Target behaviour

- Right-skewed: mean ≈ 367.82 SAR, median ≈ 237.72 SAR, skewness ≈ 3.93
- 50 of 420 customers (11.9 %) have zero spend: 42 made no October purchase, 8 had October orders that were cancelled

## 5. Feature Engineering

Only historical transactions (June–September) are used. **19 final features** (15 numerical + 4 categorical):

| Group | Features |
|---|---|
| RFM | `recency_days`, `frequency_orders`, `historical_net_spend` |
| Order behaviour | `total_quantity` |
| Promotions | `discount_rate`, `promo_usage_rate` |
| Returns / cancellations | `return_rate`, `cancellation_rate` |
| Variety / channel | `category_diversity`, `app_order_share` |
| Time-based | `monthly_spend_trend_slope` (slope of Jun–Sep monthly spend) |
| Profile | `age`, `household_size`, `annual_income_sar`, `customer_tenure_days` |
| Categorical | `city`, `loyalty_tier`, `preferred_channel`, `marketing_opt_in` |

### Leakage audit

- `app_sessions_30d` and `support_tickets_90d` were **excluded**: their measurement windows are not documented, so they might contain October activity.
- `avg_order_value`, `avg_monthly_purchase_frequency` and `high_household_flag` were dropped as redundant with other features.
- All imputation, scaling and encoding is fitted **on the training set only** (inside a scikit-learn `Pipeline`).

## 6. Data Preprocessing

| Feature type | Steps |
|---|---|
| Numerical | Median imputation → `StandardScaler` |
| Categorical | Most-frequent imputation → `OneHotEncoder(drop="first", handle_unknown="ignore")` |

- **Split:** 80 % train / 20 % test (`test_size=0.20`, `random_state=42`) → 336 train, 84 test customers
- **Tuning:** `GridSearchCV`, 5-fold `KFold` (shuffled, `random_state=42`), scoring = negative RMSE. The preprocessor sits inside the pipeline, so each CV fold is preprocessed without seeing its validation data.

## 7. Models Implemented

| Model | Hyperparameters searched | Best parameters |
|---|---|---|
| Linear Regression | none (baseline) | – |
| K-Nearest Neighbors | `n_neighbors` 3–51, `weights`, `p` | `n_neighbors=41`, `weights=uniform`, `p=2` |
| Decision Tree | `max_depth`, `min_samples_split`, `min_samples_leaf` | `max_depth=2`, `min_samples_split=2`, `min_samples_leaf=5` |
| Random Forest | `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features` | `n_estimators=100`, `max_depth=None`, `min_samples_split=10`, `min_samples_leaf=3`, `max_features=sqrt` |
| Gradient Boosting | `n_estimators`, `learning_rate`, `max_depth`, `min_samples_leaf`, `subsample` | `n_estimators=100`, `learning_rate=0.01`, `max_depth=2`, `min_samples_leaf=5`, `subsample=1.0` |
| SVR | `kernel`, `C`, `epsilon`, `gamma` | `kernel=rbf`, `C=1000`, `epsilon=25`, `gamma=auto` |

## 8. Model Comparison & Evaluation Results

Metrics on the held-out test set (84 customers), sorted by RMSE:

| Rank | Model | MAE (SAR) | RMSE (SAR) | R² | Best CV RMSE (train) |
|---:|---|---:|---:|---:|---:|
| 1 | **Linear Regression** | 210.68 | **273.99** | **0.331** | – |
| 2 | SVR (tuned) | **207.83** | 284.34 | 0.280 | 441.02 |
| 3 | Random Forest (tuned) | 228.45 | 285.76 | 0.272 | 422.03 |
| 4 | Gradient Boosting (tuned) | 231.86 | 293.39 | 0.233 | 410.08 |
| 5 | KNN (tuned) | 228.77 | 296.83 | 0.215 | 440.62 |
| 6 | Decision Tree (tuned) | 224.31 | 297.32 | 0.212 | 411.81 |

**Metric meaning**

- **MAE** – average absolute miss in riyals (e.g. 210 SAR ≈ typical error per customer)
- **RMSE** – like MAE but punishes large misses more; sensitive to a few very high spenders
- **R²** – share of the variation in October spend explained by the model

## 9. Best Model

**Linear Regression** is the best-performing model: it has the lowest RMSE (273.99 SAR) and the highest R² (0.331), explaining about a third of the variation in October spend. SVR has a slightly lower MAE (207.83 vs 210.68 SAR), but a worse RMSE and R².

**Why it performed better (likely reasons)**

1. **The signal looks simple and roughly additive.** The strongest Linear Regression coefficients are loyalty tier (Platinum +291.8, Gold +163.4, Silver +94.0), historical net spend (+220.7), and the monthly spend trend (+165.1). These are monotonic effects that a linear model captures well.
2. **Tuning chose the simplest settings for the flexible models.** The best Decision Tree has depth 2, and the best Gradient Boosting uses learning rate 0.01 with depth-2 trees. When the search keeps pushing toward very low complexity, extra flexibility is mostly fitting noise.
3. **Small dataset.** With 336 training rows and 19 features (more after one-hot encoding), KNN, trees and forests have little data to learn local structure from. KNN needed a large `k` (41), meaning heavy smoothing.
4. **Skewed target.** A handful of very large spenders dominate squared error. Averaging-based models (KNN, trees, forests) cannot predict beyond what they have seen in training, so they struggle with the extremes.

**Important caveat:** the gaps between models are small and the test set has only 84 customers. All models also scored a much higher RMSE in cross-validation (≈ 410–441) than on the test set (≈ 274–297), so the test split is a relatively easy one and the ranking could change under a different split. Linear Regression is therefore best on this split, but the honest conclusion is that *no model is dramatically better than the others*, and the simplest, most interpretable model is a sensible choice.

## 10. Error Analysis (Linear Regression)

| Spending group | Customers | Mean actual | Mean predicted | MAE | Mean error (pred − actual) |
|---|---:|---:|---:|---:|---:|
| High spenders | 18 | 841.79 | 604.86 | 297.58 | −236.93 |
| Other spenders | 52 | 205.67 | 314.95 | 166.99 | +109.28 |
| Zero spenders | 14 | 0.00 | 261.24 | 261.24 | +261.24 |

The model **underestimates high spenders** and **overestimates customers who spent nothing**, pulling predictions toward the average. This is typical for a right-skewed target with many zeros.

## 11. Conclusion

- A customer's **loyalty tier, past spending, and recent spending trend** are the most useful signals for predicting next-month spend.
- Linear Regression gives the best overall accuracy (RMSE ≈ 274 SAR, R² ≈ 0.33) while being the easiest to explain.
- Tree-based models and SVR did not beat it on this small dataset, even after hyperparameter tuning.
- About two-thirds of the variation in spending remains unexplained, so predictions are best used for ranking and segmenting customers, not for exact per-customer forecasts.

## 12. Limitations & Future Work

- Only 420 customers and a single 80/20 split – use repeated or nested cross-validation for a more reliable ranking.
- Zero-spend customers and extreme spenders are poorly predicted. Ideas: a two-stage model (will they buy? → how much?), a log-transformed target, or a loss that is robust to outliers.
- Add regularised linear models (Ridge / Lasso) and more time-based features (e.g. spend in the last 30 days vs the previous 30).
- `app_sessions_30d` and `support_tickets_90d` could be added back if their time windows are confirmed to end on or before 30 September.

## 13. How to Run

```bash
git clone <repo-url>
cd <repo-folder>
pip install -r requirements.txt
jupyter notebook Lama_Customer_Spending_Regression_Student_Workbook.ipynb
```

Run the cells from top to bottom. The notebook is organised as: data understanding → data-quality investigation → target construction → feature engineering → leakage audit → preprocessing → Linear Regression → five additional models with tuning → comparison → interpretation and error analysis.
