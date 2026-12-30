# Workora Data Analytics – Task 7
## Predictive Customer Churn Analysis

**Project:** Zephyrlink Fibre – Churn Prediction  
**Candidate:** Irugu Bhavyasri  
**Tools:** Python, Pandas, NumPy, Matplotlib, Scikit-learn, Jupyter Notebook

### 1. Project Objective
The objective was to develop a machine-learning classification model to predict customer churn probability and identify customers who are at risk of leaving.

### 2. Dataset Preparation
- Total records: 5,000 customers.
- Total columns: 16.
- Target variable: Churned.
- Churn rate: 21.1%.
- Training records: 4,000.
- Testing records: 1,000.

CustomerID and ChurnReason were excluded from modelling. ChurnReason was identified as a data leakage column because it is only available after a customer leaves.

Categorical features were encoded using OneHotEncoder, and numerical features were scaled using MinMaxScaler. A stratified 80/20 train-test split with random_state=42 was used.

### 3. Models Developed
Three models were trained and evaluated:

1. Logistic Regression – initial model.
2. Balanced Logistic Regression – used class_weight='balanced' to handle class imbalance.
3. Random Forest Classifier – used 300 estimators and balanced class weights.

### 4. Model Comparison

| Metric | Initial Logistic Regression | Balanced Logistic Regression | Random Forest |
|---|---:|---:|---:|
| Accuracy | 0.785 | 0.690 | 0.693 |
| Precision | 0.444 | 0.382 | 0.378 |
| Recall | 0.076 | 0.763 | 0.701 |
| F1-score | 0.130 | 0.509 | 0.491 |
| ROC-AUC | 0.763 | 0.764 | 0.744 |

### 5. Selected Model and Threshold
Balanced Logistic Regression was selected because it achieved the highest recall, F1-score and ROC-AUC among the three models.

The selected prediction threshold was 0.60, which provided the highest F1-score (0.511) among the tested thresholds.

Final test performance:
- Accuracy: 74.2%
- Precision: 42.6%
- Recall: 64.0%
- F1-score: 51.1%
- ROC-AUC: 0.764

### 6. Important Churn Indicators
The model coefficients indicated the following associations:

**Higher churn risk:**
- More customer support tickets.
- Month-to-month contracts.
- Ultra plan category.
- Age band 18–24.

**Lower churn risk:**
- Longer customer tenure.
- Two-year contracts.
- Basic and Standard plans.

These are model associations and do not establish causation.

### 7. Prediction Export
The model generated churn risk predictions for 1,000 test customers.

Exported file: `churn_risk_scores.csv`

Risk distribution:
- Low risk: 323 customers.
- Medium risk: 360 customers.
- High risk: 317 customers.

Predicted outcomes:
- Predicted churn: 317 customers.
- Predicted not churn: 683 customers.

The exported CSV contains CustomerID, ChurnProbability, RiskBand and PredictedChurn. Validation confirmed 1,000 records with no missing values.

### 8. Business Recommendations
- Prioritize high-risk customers for retention campaigns.
- Investigate recurring customer support issues.
- Encourage suitable longer-term contracts.
- Monitor churn risk regularly.
- Evaluate retention strategies using actual customer outcomes.

### 9. Limitations
The dataset is simulated and does not represent real business customers. Model predictions indicate risk, not certainty. The model should be validated using real-world data before business deployment.

### 10. Conclusion
The project successfully developed and evaluated three classification models for customer churn prediction. Balanced Logistic Regression performed best overall, with a final F1-score of 0.511 and ROC-AUC of 0.764 at the selected threshold of 0.60. The exported risk scores can demonstrate how machine learning can support customer retention prioritization.
