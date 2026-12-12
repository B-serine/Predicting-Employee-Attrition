README
 · MD
# Employee Attrition Prediction
 
Solution for the Kaggle Playground Series **S6E12: Employee Attrition Prediction**.
The task is to predict the probability that an employee leaves (`attrition`). The metric is **ROC-AUC**.
 
## Approach
 
- **Exploration:** target rate, data types, missing values and duplicate rows.
- **Feature engineering:** career ratios (income per level, tenure share, time since promotion), burnout and workload combinations, pay compared with peers in the same role or level, and category pairs. No feature uses the target.
- **Models:** LightGBM, XGBoost and CatBoost, each with early stopping.
- **Validation:** 5-fold stratified cross-validation with the same folds for every model.
- **Blend:** a weighted average of the three models, with weights chosen by out-of-fold AUC.
- **Output:** `submission.csv` with `id` and `attrition` probabilities between 0 and 1.

## Requirements
 
Python 3.9+, pandas, numpy, scikit-learn, lightgbm, xgboost, catboost. A GPU is optional and speeds up XGBoost and CatBoost.
