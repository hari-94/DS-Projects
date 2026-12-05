# DS-Projects

Machine learning and statistics projects from my Post Graduate Program in Data Science and Engineering (Great Lakes Executive Learning, completed March 2022). Each folder holds the notebook and, where the licence allows, the data.

Contact: [linkedin.com/in/hari-prasath-u--](https://www.linkedin.com/in/hari-prasath-u--/) | [hari-94.github.io](https://hari-94.github.io)

## Highlight: loan default risk classification

`Classification problems/Financial Risk Assesment.ipynb`

**Problem.** Predict which of 252,000 loan applicants will default (`Risk_Flag`). Only about 12% default, so accuracy alone is misleading.

**Data and preparation.** 252,000 rows by 14 columns (income, age, experience, marital status, house and car ownership, profession, city, state, years in job and house). Cleaned inconsistent labels (for example `M`/`married`, `Y`/`YES`/`yes`), dropped the ID column and a `Dependents` column that was almost entirely one value, removed 6 rows during outlier treatment, encoded categoricals and scaled numerics. Checked multicollinearity with VIF and dropped `CURRENT_HOUSE_YRS` (VIF 13.4) so every remaining feature sits at 6.6 or below. 70/30 split: 176,395 training rows and 75,599 test rows, of which 9,367 are defaulters.

**Models compared (test set, default class):**

| Model | Default recall | Default precision | Cohen's kappa |
|---|---:|---:|---:|
| Logistic regression, baseline | 0% | 0% | 0.00 |
| Logistic regression + Youden threshold from ROC | 62% | 14% | 0.03 |
| Decision tree | 82% | 51% | 0.56 |
| Decision tree, GridSearchCV-tuned (5-fold) | 4% | 59% | 0.06 |
| Random forest, tuned (entropy, 70 trees) | 53% | 61% | 0.51 |
| AdaBoost and Gradient Boosting, defaults | about 0% | | about 0.00 |
| XGBoost | 50% | 60% | 0.49 |
| Stack: decision tree + random forest, gradient-boosting meta-learner, balanced class weights | 67% | 59% | 0.57 |

**What I learned**
- The baseline model scored 88% accuracy while catching none of the defaulters. For imbalanced data, accuracy hides the failure, so I judged models by recall, precision, F1, ROC-AUC and Cohen's kappa.
- Moving the decision threshold using Youden's index lifted recall from 0% to 62% on the same logistic model, at a cost in precision.
- Tuning with plain accuracy as the objective made the decision tree worse for the minority class (recall fell from 82% to 4%). Tuning has to optimise the metric that matches the business cost, such as recall or F1.
- The tuned random forest fit the training set much better than the test set (kappa 0.72 against 0.51), a sign of overfitting.
- Class-weighted stacking gave the best balance, about 67% recall and 59% precision with accuracy 90%, but a single decision tree was close (kappa 0.56 against 0.57). A more complex model was not clearly better.

**Techniques shown:** data cleaning, outlier treatment, VIF and recursive feature elimination, logistic regression, decision trees, random forests, AdaBoost, gradient boosting, XGBoost, stacking, GridSearchCV hyperparameter tuning, class weighting, ROC and threshold selection, kappa and confusion-matrix evaluation.

## Other projects

| Folder | Task | What it shows |
|---|---|---|
| `Regression Problems/` | Life expectancy across 124 countries | Iterative OLS regression with statsmodels, dummy variables, comparing models by adjusted R-squared (0.71 up to 0.83 with the best feature set) |
| `Time Series/` | CO2 at Mauna Loa (monthly) | Auto-ARIMA test RMSE 9.73 (MAPE 2.7%); seasonal SARIMA test RMSE 4.75 (MAPE 1.2%), so modelling the seasonality roughly halved the error |
| `Time Series/` | Hourly highway vehicle counts | Compared linear regression with simple, Holt and Holt-Winters smoothing; the best simple smoothing (alpha 0.02) reached RMSE about 1,351 against 1,363 for regression, and untuned trend and seasonal smoothing did far worse |
| `Time Series/` | Quarterly courier shipments | Time-series basics: decomposition and forecasting set-up |
| `NLP/` | Multi-label tagging of blog posts (gender, age band, topic) from a corpus of about 681,000 posts, sampled to 1,000 | Text cleaning, stop-word removal, lemmatisation, count vectorisation, one-vs-rest logistic regression; sample-averaged F1 0.82, precision 0.80, recall 0.76 |
| `Unsupervised Learning/` | Grouping regions by CO2 emissions, energy use, GDP and population | Standardisation and hierarchical clustering with a dendrogram; cophenetic correlation 0.80; two clusters (234 and 820 records) |
| `Stock_primary_Analysis.py` | Stock price data download | Pulls historical prices for AAPL, MSFT, GOOGL, AMZN and PG (2022 to 2024) with yfinance into a pandas DataFrame |

## Run it

Python 3 with pandas, NumPy, scikit-learn, statsmodels, XGBoost, matplotlib and seaborn. Open any notebook in Jupyter. Paths in the notebooks point to my local machine, so change the `read_csv` path to the data file in the same folder.
