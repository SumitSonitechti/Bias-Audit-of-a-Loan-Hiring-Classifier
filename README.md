# Bias Audit of a Loan / Hiring Classifier

MLE Case Study 5 (AI201B) by **Sumit Soni** (202501100400329)  

This project examines a Logistic Regression-based loan approval classifier to identify potential age-related demographic bias. It uses IBM AI Fairness 360 (AIF360) to measure fairness, applies Reweighing and Equalized Odds post-processing to minimize disparities, and utilizes SHAP to make individual model predictions understandable to stakeholders.

## Problem Statement

Automated loan and hiring systems can achieve reasonable overall accuracy while still treating different demographic groups unfairly. For example, applicants belonging to one age group may receive significantly fewer approvals than another group.

Since accuracy alone cannot reveal such disparities, this project evaluates the classifier using two key fairness criteria provided by AIF360:

- **Demographic Parity** — Measures whether different demographic groups receive approvals at comparable rates. Ideally, Statistical Parity Difference should be close to `0`, while Disparate Impact should approach `1.0`.
- **Equalized Odds** — Evaluates whether qualified applicants across demographic groups have similar True Positive Rates and unqualified applicants have comparable False Positive Rates. Average Odds Difference and Equal Opportunity Difference should ideally be close to `0`.

## Dataset

The project uses the UCI Statlog German Credit dataset (`data/german.data`), containing 1,000 applicant records and 20 input features.

- **Target (`credit_approved`)**: `1` represents Good Credit / Approved (70.0%), while `0` represents Bad Credit / Denied (30.0%).
- **Protected Attribute (`age_25_or_older`)**: `1` indicates applicants aged 25 or above (851 applicants, 71.9% historical approval rate), while `0` represents applicants below 25 (149 applicants, 59.1% historical approval rate).
- The original UCI categorical codes (`A11`, `A34`, etc.) are converted into meaningful labels to improve readability in SHAP visualizations.

## Methodology

1. **Data Preparation and Splitting**: Categorical variables are transformed using one-hot encoding (`drop_first=True`). The dataset is divided into stratified training, validation, and testing sets using a 60 / 20 / 20 ratio, maintaining the distribution of age groups and approval labels. Continuous numerical features are standardized using `StandardScaler`, fitted exclusively on the training data. The protected attribute `age_25_or_older` remains unchanged as an exact `0 / 1` value.

2. **Baseline Fairness Evaluation**: A Logistic Regression classifier (`max_iter=1000`) is trained as the baseline model. Its performance is measured using accuracy and AIF360 Demographic Parity and Equalized Odds metrics on the test dataset.

3. **Pre-processing with Reweighing**: AIF360 sample weights are calculated using the training data. Approved applicants below 25 receive an increased weight of `1.189`, whereas approved applicants aged 25 or above receive a reduced weight of `0.973`. Logistic Regression is retrained using these weights. The impact of changing only the protected attribute (`age < 25` to `age >= 25`) on model predictions is also examined.

4. **Post-processing with Equalized Odds (`EqOddsPostprocessing`)**: The AIF360 Equalized Odds post-processing algorithm is fitted on the validation dataset (`seed=42`) to reduce differences in TPR and FPR between age groups. The resulting fairness adjustment is evaluated on both baseline and reweighed test predictions.

5. **Model Explainability using SHAP**: `shap.LinearExplainer` is applied to the reweighed Logistic Regression model. It identifies the most influential features across the dataset and generates individual waterfall explanations for selected approved and denied applicants.

## Technologies and Tools

Python, pandas, scikit-learn, IBM AI Fairness 360 (`aif360`), SHAP (`shap`), matplotlib, and Jupyter Notebook.

## Results and Performance Evaluation

![Fairness Comparison](outputs/fairness_comparison.png)

| Stage | Accuracy | Balanced Acc | ROC-AUC | Demographic Parity Diff (SPD) | Disparate Impact (DI) | Equal Opportunity Diff (TPR) | FPR Diff | Average Odds Diff (EqOdds) |
|---|---|---|---|---|---|---|---|---|
| Baseline (LogReg) | 0.745 | 0.675 | 0.782 | -0.131 | 0.828 | -0.147 | 0.000 | -0.073 |
| Reweighing | 0.750 | 0.679 | 0.775 | 0.020 | 1.026 | -0.027 | 0.208 | 0.091 |
| EqOdds Post-processing | 0.740 | 0.662 | — | -0.031 | 0.959 | -0.091 | 0.167 | 0.038 |
| Reweighing + EqOdds | 0.755 | 0.677 | — | -0.076 | 0.902 | -0.044 | -0.021 | -0.032 |

### Key Findings

- **Baseline Model**: The initial classifier exceeds the standard `±0.10` fairness threshold for both Demographic Parity (`-0.131`) and Equal Opportunity (`-0.147`). This indicates that qualified applicants below 25 are approved less frequently. During the protected-attribute sensitivity test, changing `age_25_or_older` from `0` to `1` for the 30 under-25 test applicants increases the average approval probability by `+0.0265` and changes one prediction solely because of age.

- **Reweighing**: Applying sample weights substantially reduces the Demographic Parity gap to `0.020` (DI `1.026`) and improves Equal Opportunity Difference to `-0.027`. However, the FPR Difference increases to `+0.208`. This happens alongside a reversal in the `age_25_or_older` coefficient, changing from `+0.1713` to `-0.3849`, as the model compensates for correlated proxy features.

- **Equalized Odds Post-processing**: This approach reduces the Equalized Odds disparity approximately by half (`-0.073` to `+0.038`), while producing a relatively small 0.5% reduction in accuracy.

- **Combined Reweighing + EqOdds**: Combining both fairness techniques produces the most balanced overall test results, achieving `0.755` accuracy, SPD `-0.076`, DI `0.902`, TPR Difference `-0.044`, FPR Difference `-0.021`, and Average Odds Difference `-0.032`. All fairness difference metrics remain within the `±0.10` range.

## Understanding Individual Predictions with SHAP

![Global SHAP Summary](outputs/shap_summary.png)

The global SHAP analysis highlights checking account status, credit history, loan duration, installment rate, and loan amount as the primary features influencing the model's log-odds predictions.

### Explanation of a Denied Applicant

![Denied Applicant Explanation](outputs/shap_individual_denied.png)

- **Denied Applicant (Test #178, under 25, Reweighed P = 34.0%)**: The strongest factors contributing to the denial include a lengthy 45-month loan period (`-0.875`), an active checking account with a balance below `0 DM` (`-0.627` / `-0.31`), and the absence of a longer established critical-cleared credit history (`-0.501`). In the baseline model, the applicant's age below 25 negatively influenced the prediction (`-0.142` SHAP). After applying Reweighing, age no longer acts as a negative factor (`+0.319`).

### Explanation of an Approved Applicant

![Approved Applicant Explanation](outputs/shap_individual_approved.png)

- **Approved Applicant (Test #14, age >= 25, Reweighed P = 99.6%)**: Several factors contribute positively to the approval decision, including having no overdraft in the checking account (`+0.832`), maintaining stable employment for 4–7 years (`+0.697`), having a relatively short 12-month loan duration (`+0.36`), and possessing savings of at least 1,000 DM (`+0.33`).

When `EqOddsPostprocessing` is applied after classification, SHAP continues to explain the underlying risk score generated by the model. The post-processing algorithm then introduces a group-level fairness adjustment during the final decision-making stage.

## Repository Structure

```text
bias_audit.ipynb      Complete notebook covering fairness auditing,
                      mitigation techniques, visualizations, and SHAP analysis
data/german.data      UCI Statlog German Credit dataset (1,000 records)
outputs/              Fairness comparison and SHAP visualizations
requirements.txt      Required Python libraries and dependencies
```

## How to Run the Project

Follow these commands to install the dependencies and launch the Jupyter Notebook:

```bash
pip install -r requirements.txt
jupyter notebook bias_audit.ipynb
```
