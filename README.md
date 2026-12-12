# Retail Credit Risk Scorecard: Logistic Regression vs. XGBoost

**Tech stack:** Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Jupyter

This project builds a retail credit scorecard the way a bank would, then **validates** it the way an independent model-risk team would. It covers the whole lifecycle: merge and clean the data, check data quality, select variables, build a WOE logistic regression scorecard, calibrate it to points, validate it, and test it against an XGBoost "challenger" to see whether a more complex model is worth it.

The main point of the project is the validation side. Many course projects stop once a model is trained. In industry, someone else has to check independently whether the model is any good, stable, and better than the current one, and be willing to say "no".

## How it's organised

Run the notebooks in order. Each one reads the file the previous one saved. Every notebook follows the same simple layout: an **objective**, numbered steps with code, charts and tables, an **Observations** note after each step, and a **summary table** at the end. All shared calculations (WOE, IV, VIF, PSI, Gini/KS) live in `scorecard_utils.py`, so every step uses the same definitions.

| Step | Notebook | What it does |
|---|---|---|
| 1 | `step1_load_Data.ipynb` | Load application, behavioural and bureau data; check keys and that the two `Default` columns agree; merge one-to-one |
| 2 | `step2_VintageAnalysis_and_sampling.ipynb` | Fix one target (`Default_y`); vintage analysis on **simulated** dates (method demo only); one stratified 70/30 Train/Test split used by all later steps |
| 3 | `step3_Data_Preperation.ipynb` | Data-quality checks on Train: duplicates, missing values, range checks (flagged, not deleted), IQR outliers, correlation/VIF; IV screen; sampling-risk and reject-inference assessment |
| 4 | `step4_segmentation.ipynb` | Income segments with realistic thresholds; K-Means fitted on Train and applied to Test |
| 5 | `step5_Variable_Reduction.ipynb` | Policy exclusion (Age) → sequential filters on Train: IV ≥ 0.10 → leakage review → WOE trend → VIF < 5 on WOE values; saves the 26 numeric risk variables |
| 6 | `step6_Model_Creation.ipynb` | WOE binning + logistic regression on Train, with a coefficient sign check |
| 7 | `step7_Score_Calibration.ipynb` | Factor/Offset calibration (base 600, PDO 20, base odds from Train) → points table; arithmetic check; bad rate by score band for Train and Test separately |
| 8 | `step8_Model_Validation.ipynb` | Test-only validation: AUC/Gini/KS with bootstrap confidence interval, rank order, concordance, precision/recall/F1 at a matched 80% approval rate, score PSI, and CSI across all 26 risk variables |
| 9 | `step9_challenger_Model_Xgboost.ipynb` | Champion (same WOE scorecard, bins re-learnt in each fold) vs regularised XGBoost with 5-fold out-of-fold cross-validation, benchmarking Gini, KS, PSI and precision/recall/F1 on equal footing; in-sample vs out-of-fold overfitting check |

## What I found

### Data quality (Step 3)
- No missing values, duplicates or impossible values.
- Two logical inconsistencies, **flagged and kept**: 20 customers have more employment years than their age allows, and 5 have a newest credit account older than their oldest. Neither variable ends up in the final model.
- `Worst_Current_Status` was the only variable with IQR outliers (7 customers). They were kept, because in credit data extreme delinquency is a real risk signal.

### Variable selection (Step 5, Train only)

| Stage | Variables left |
|---|---|
| Candidates after policy exclusion of `Age` | 29 |
| IV ≥ 0.10 | 19 |
| WOE trend (at most one turning point) | 6 |
| VIF < 5 (on WOE values) | 6 |

Final variables: `Credit_Utilization_Ratio`, `Behavior_Repayment_Score`, `Outstanding_Loans`, `Worst_Current_Status`, `Education_Level`, `No_of_Inquiries_6M`. All six coefficients have the expected (negative) sign.

### Champion on the held-out Test sample (Steps 6-8, 30 customers, 9 defaults)

| Metric | Train (in-sample) | Test |
|---|---|---|
| AUC | 0.833 | 0.595 |
| Gini | 0.666 | 0.190 |
| KS | 0.558 | 0.270 |
| Gini 95% bootstrap interval | | −0.31 to 0.65 |
| Precision / recall, lowest 20% declined | | 0.43 / 0.33 |
| Score PSI, Train vs Test (5 buckets) | | 0.289 |

The drop from Train to Test, and a confidence interval that includes zero, mean the model's real predictive power **cannot be distinguished from chance** on this sample.

**Feature stability (CSI, Train vs Test) across all 26 risk variables:** 7 stable, 11 moderate shift, 8 significant shift. Because the split is random, these shifts reflect sampling noise from a 30-customer test set (about 6 customers per bin), not a change in the population. On a real portfolio, flagged variables would be investigated before approval.

### Champion vs challenger (Step 9, 5-fold out-of-fold on all 100 customers)

Both models are compared on the same out-of-fold scores with Gini, KS, PSI (development vs validation sample), and precision/recall/F1 at a matched 80% approval rate (`Champion_vs_Challenger.xlsx`, `Overfitting_Check.xlsx`).

| Metric (out-of-fold) | Champion (WOE LR) | Challenger (XGBoost, regularised) |
|---|---|---|
| AUC | 0.505 | 0.429 |
| Gini | 0.010 | −0.141 |
| KS | 0.176 | 0.024 |
| Precision / Recall / F1 (80% approval) | 0.25 / 0.17 / 0.20 | 0.30 / 0.20 / 0.24 |
| PSI (dev vs validation) | 0.209 | 0.323 |
| Fold AUC std | 0.106 | 0.072 |
| Overfitting gap (in-sample − out-of-fold AUC) | 0.299 | 0.337 |

| Overfitting check | In-sample AUC | Out-of-fold AUC | Gap |
|---|---|---|---|
| Champion (WOE LR) | 0.804 | 0.505 | 0.299 |
| Challenger (XGBoost, regularised) | 0.766 | 0.429 | 0.337 |
| XGBoost (default settings) | 1.000 | 0.597 | 0.403 |

*Note: the regularised XGBoost uses random subsampling, so its exact numbers can vary slightly between XGBoost versions (these were produced with XGBoost 3.4). In every run tested, it was not better than the champion and overfit more, so the recommendation does not change.*

Both models are close to random out-of-fold (AUC about 0.5). The challenger is **not better** on discrimination (its Gini is lower) and overfits **more** (gap 0.337 vs 0.299), so the decision rule **retains the champion**. Unregularised XGBoost shows the overfitting risk most clearly: a perfect in-sample AUC of 1.000 falls to 0.597 on unseen customers (gap 0.403). It also shows how noisy results are at this size: its out-of-fold AUC is the highest of the three, yet it memorised the training data completely.

**Decision rule:** the challenger replaces the champion only if it is clearly better out-of-fold (Gini higher by more than 0.10) *and* does not overfit more. Step 9 applies this rule in code and prints the recommendation automatically. A small difference on 100 customers is within noise, so it does not justify replacing a transparent scorecard with a less explainable model.

## My conclusion

On this dataset **neither model is fit for real credit decisions**. With 100 customers and 30 defaults, discrimination is weak and very uncertain, and the gap between in-sample and out-of-fold performance shows how easily models overfit at this size. That is the result a validator should report rather than hide. I would keep the WOE logistic regression as the champion for its transparency and revisit XGBoost with a larger, time-stamped dataset.

## Limitations

- **Small sample (n = 100, 30 defaults).** All results show the validation *process*; they are not evidence about a real portfolio.
- **Few defaults per variable.** 21 training defaults for 6 variables (3.5 per variable) is well below the common rule of thumb of about 10, so overfitting risk is high.
- **No out-of-time test.** The data has no application dates, so the vintage analysis uses simulated dates and the model cannot be tested on later customers. Cross-validation controls for overfitting but not for drift over time.
- **Reject inference not possible.** The data only contains approved customers, so the model may be biased for the full applicant population.
- **Two inverted-U variables.** `Credit_Utilization_Ratio` and `Behavior_Repayment_Score` are riskiest at both ends. This is hard to justify in business terms and is likely noise. With more data, bins should be merged until the trend is monotonic.
- **Optimistic Step 9 numbers.** Variables were selected on the 70 training customers, who also appear in the cross-validation folds. This flatters both models equally.
- **PSI and CSI with a random split** measure sampling noise, not drift over time.

## Changes from the first version

| Problem in the first version | Fix |
|---|---|
| Two target definitions (`DPD_90 >= 1` in Step 2, `Default_y` elsewhere), which disagree for 47 of 100 customers | One target, `Default_y`, checked in Step 1 |
| Vintage analysis used random dates without saying so; its Train/Test/OOT split was never used | Dates clearly labelled **simulated**; one split made in Step 2 and used by every later step |
| IV, WOE checks and K-Means used all 100 rows, including Test (data leakage) | All selection, binning and clustering learnt on Train only |
| Step 5's WOE-trend filter was computed and then discarded; IV flags were never acted on | Filters applied in sequence, each feeding the next |
| Strongest categorical variable (`Education_Level`) silently dropped by a numeric-only VIF step | VIF computed on WOE values, so categorical variables are kept |
| No policy exclusions for protected characteristics | `Age` excluded before modelling (`Marital_Status` already fails the IV screen) |
| Income segments used 30,000 / 70,000 thresholds, so every customer was "High Income" | Thresholds of 10 and 20 lakh |
| PDO was 50 in Step 6 and 20 in Step 7; Step 7's Factor/Offset were never applied | One calibration (PDO 20) in Step 7, used to build the points, with an arithmetic check |
| Calibration deciles mixed training and test customers | Bands shown separately for Train and Test |
| Step 9's "champion" was a plain logistic regression on raw values, not the WOE scorecard | Champion is the same WOE + logistic regression pipeline, with bins re-learnt in each fold |
| Step 9 "PSI" compared the first 50 rows with the last 50 rows | PSI now compares each model's out-of-fold scores for the development (Train) vs validation (Test) sample; fold-to-fold AUC spread added |
| README claimed LR won on every metric, including PSI, where it was worse | Results reported as they come out |
| Step 9 only ran because its cells had been executed out of order | All notebooks run top to bottom |
| WOE bins with zero goods or bads were dropped | Counts smoothed by 0.5 so every bin keeps a WOE |

## Running it yourself

```
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks from Step 1 to Step 9, top to bottom. Steps 1-8 were executed for this version and include their outputs; Step 9 needs `xgboost` installed and fills in its outputs when you run it.

## Files

- `customer_scorecard_input.xlsx`, `bureau_data.xlsx`: raw input data (never modified)
- `scorecard_utils.py`: shared WOE / IV / VIF / PSI / metric functions
- `merged_customer_data.xlsx` → `step2_sampled_data.xlsx` → `step3_prepared_data.xlsx` → `step4_segmented_data.xlsx` → `Final_Model_Dataset.xlsx`: the data at each stage
- `vintage_summary_SIMULATED.xlsx`: vintage table from simulated dates (method demo only)
- `step3_iv_screen_train.xlsx`, `risk_variables.csv`, `final_variables.csv`, `model_variables.csv`: variable selection records
- `Model_WOE_and_Coefficients.xlsx`, `Customer_PD.xlsx`: model bins, coefficients and predicted probabilities
- `Final_Scorecard.xlsx`, `Customer_Scores.xlsx`: points table, calibration parameters and every customer's score
- `Validation_Summary_Test.xlsx`: Step 8 summary, CSI for the model variables and for all 26 risk variables
- `Champion_vs_Challenger.xlsx`, `Overfitting_Check.xlsx`: Step 9 comparison and overfitting check
