# Predicting Depression
This Project explores the use of machine learning to predict depression status using data from kaggle's Exploring Mental Health Data competition.
 
## Overview
Mental Health and Human Behavior can be difficult to measure because they are influenced by many factors. I chose this project to better understand how machine learning can identify patterns within mental health data and how accurately it can predict depression status. My focus was to accurately predict depression status based on demographic, lifestyle, academic, and work-related factors. I approached this problem using binary classification with Logistic regression. I explored the relationships between different features, cleaned and prepared the data, and compared the performance of models with and without balanced class weights. The selected model achieved a validation accuracy of 93.86%, final test accuracy of 93.77%, and Kaggle private score of 93.905%. While the model performed well, I also wanted to understand its limitations and recognize that predicting depression status from a dataset is not the same as diagnosing depression in real life.


## Summary of Workdone

### Data

Tabular data provided in CSV format.
Contains demographic, behavioral, lifestyle, academic, and work-related information.

Numerical Features
1. Age
2. Academic Pressure
3. Work Pressure
4. CGPA
5. Study Satisfaction
6. Job Satisfaction
7. Work/Study Hours
8. Financial Stress

Categorical Features 
1. Gender
2. City
3. Working Professional or Student
4. Profession
5. Sleep Duration
6. Dietary Habits
7. Degree
8. Have you ever had suicidal thoughts ?
9. Family History of Mental Illness

**Dataset Size**

| Dataset | Observations | Columns |
|---|---:|---:|
| Training Dataset | 140,700 | 20 |
| Kaggle Test Dataset | 93,800 | 19 |
  
* The original training dataset contains 20 columns, including the ID and target variable. After removing ID and Name, 17 input features remained.
  
   
#### Class Distribution

* Depression Status:
- No Depression (0) : 81.83%
- Depression (1) : 18.17%

The dataset is imbalanced, meaning there are considerably more observations classified as 0 than 1. This was important to consider when evaluating model.


**Data Splitting**

| Dataset | Percentage | Observations |
|---|---:|---:|
| Training | 70% | 98,490 |
| Validation | 15% | 21,105 |
| Internal Testing | 15% | 21,105 |

Stratified sampling was used to maintain approximately the same class distribution across all three samples.

#### Preprocessing / Clean up

Before training the models, several steps steps were taken to prepare data:

| Cleaning Method | Purpose |
|---|---|
| Remove ID and Name | Remove irrelevant identifying information |
| Replace selected missing values with 0 | Represent potentially non-applicable information |
| Replace missing categorical values with Unknown | Preserve observations |
| Group unusual categories into Other | Reduce unnecessary categories |
| Median Imputation | Handle remaining missing numerical values |
| One-Hot Encoding | Convert categorical features into numerical representations |
| StandardScaler | Standardize numerical features |

Many missing values appeared in features that may not apply to both students and working professionals. Instead of removing these observations, I preserved them while accounting for the missing information.

The imputation, scaling, and encoding parameters were learned from the training sample and then applied to the validation and test samples to reduce data leakage.

## Data Visualization

#### Age Distribution

![Age by Depression Status](Age%20by%20Depression%20Status.png)
 
* The depression group generally consisted of younger individuals compared to the no-depression group. This suggest that age may be a useful feature for classification.

#### Financial Stress

![Financial Stress by Depression Status](Financial%20Stress%20by%20Depression%20Status.png)
* Higher levels of financial stress appeared more frequently among individuals classified with depression.

#### Sleep Duration

![Sleep Duration by Depression Status](Sleep%20Duration%20Status.png)
* Shorter sleep durations were more common within the depression group.

#### Dietary Habits 

![Dietary Habits by Depression Status](Dietary%20Habits%20by%20Depression%20Status.png)
* Unhealthy dietary habits were more represented within the depression group.

#### Problem Formulation

The problem was formulated as a supervised binary classification task.

Input: 17 demographic, behavioral, lifestyle, and environmental features after removing identifying columns.

Output:
* 0 = No Depression
* 1 = Depression

### Models
Three models were evaluated:
1. Baseline Model (DummyClassifier)
- Used as a reference point for comparing model performance. It predicted the majority class regardless of the input features.
2. Logistic Regression
- This model was selected because target variable is binary. The algorithm learns relationships between the input features and the target variables, uses sigmoid function to estimate the probability of an observation belonging to the positive class.
3. Balanced Logistic Regression
- Uses the same algorithm but adjust class weights to account for class imbalance. I included this model to determine if giving greater importance to the minority class would improve the identification of depression cases.


**Loss Function, Optimizer, and Hyperparameters**

| Parameter | Logistic Regression | Balanced Logistic Regression |
|---|---|---|
| Loss Function | Log Loss | Weighted Log Loss |
| Optimizer | LBFGS | LBFGS |
| Regularization | L2 | L2 |
| C | 1.0 | 1.0 |
| Maximum Iterations | 1000 | 1000 |
| Tolerance | 0.0001 | 0.0001 |
| Class Weight | None | Balanced |


### Training
The models were developed using Python Jupyter Notebook on macOS.
Libraries used:
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

The training dataset was used to learn model parameters, the validation dataset was used to compare model performance, and the internal test dataset was used to evaluate the selected model on unseen data.

Logistic regression was trained using a maximum of 1,000 optimization iterations. Training stopped when the optimizer reached its convergence criteria or the maximum number of iterations.

A main challenge was the imbalance within the target variable. This was addressed by comparing standard Logistic Regression with a model that used balanced class weights. Handling missing values without removing significant portion of the data was another challenge.
After selecting the best-performing model and completing the internal evaluation, a separate Logistic Regression model was trained using all 140,700 labeled observations to generate the final Kaggle predictions.

### Performance Comparison
The models were evaluated using four performance metrics:
- Accuracy: Proportion of total predictions that were correct
- Precision: Proportion of predicted depression cases that positive depression label
- Recall: proportion of actual positive depression cases correctly identified
- F1-Score: Mean of precision and recall

Accuracy was the primary evaluation metric because it was the metric used in kaggle competition.

#### Validation Results

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Baseline | 81.83% | 0.00% | 0.00% | 0.00% |
| Logistic Regression | 93.86% | 84.27% | 81.43% | 82.83% |
| Balanced Logistic Regression | 91.55% | 70.26% | 92.72% | 79.95% |

Standard logistic Regression achieved the highest accuracy, precision, and F1-score.

Balanced Logistic Regression achieved the highest recall, indicating that it was more effective at identifying positive depression cases. However, this also resulted in more false positives and lower overall accuracy.

### Final Internal Test Results

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 93.77% |
| Precision (Depression) | 84.52% |
| Recall (Depression) | 80.44% |
| F1-Score (Depression) | 82.43% |
| Total Observations | 21,105 |
| Correct Predictions | 19,790 |
| Incorrect Predictions | 1,315 |


### Confusion Matrix

![Confusion Matrix](Confusion_Matrix.png) 

### Kaggle Submission results

| Evaluation Dataset | Accuracy |
|---|---:|
| Validation | 93.86% |
| Internal Testing | 93.77% |
| Kaggle Public Score | 94.109% |
| Kaggle Private Score | 93.905% |


### Conclusions

The results demonstrate that Logistic Regression can effectively classify depression status within the selected dataset. 
Standard Logistic regression improved validation accuracy by 12.03% compared to the baseline model and overall achieved the best performance. 
Although Balance Logistic regression had lower accuracy it identified a greater proportion of depression cases. This highlights the importance of considering multiple evaluation metrics, especially when working with imbalanced mental health data.
In a real-world mental health setting, recall may specifically be important because failing to identify someone who needs further assessment could have serious consequences. 
Finally, depression is a complex condition that cannot be fully understood through a limited number of measurable features. The model predicts dataset labels and should not be interpreted as a clinical diagnostic tool.

### Future Work
Future improvements could include:
- Comparing Logistic Regression with other classification algorithms, such as Random Forest or Gradient Boosting.
- Exploring alternative methods for handling missing values and class imbalance.
- Investigating feature importance to better understand which variables contribute most to predictions
- Exploring different classifications thresholds to improve the balance between precision and recall
- Evaluating the model using independently collected, real-world mental health data

## How to reproduce results

### Overview of files in repository
| File | Description |
|---|---|
| mental.health.ipynb | Complete machine learning project and Python code |
| README.md | Project documentation and results |
| submission.csv | Final predictions submitted to Kaggle |
| requirements.txt | Required Python libraries |
| images/png | Project visualizations and evaluation results |
* 
* Note that all of these notebooks should contain enough text for someone to understand what is happening.

### Software Setup
This project requires Python and Jupyter Notebook.
- Install the required libraries using:
  pip install pandas numpy matplotlib scikit-learn jupyter 

### Data

Download the dataset from the Exploring Mental Health Data competition.
The following files are required:
- train.csv
- test.csv
- sample_submission.csv
Place downloaded files in same directory as Jupyter Notebook.

### Training
1. Open Jupyter Notebook
2. Run cells in order
3. Complete exploratory analysis and preprocessing sections
4. Split the data into training, validation, and internal test datasets
5. Train the baseline, Logistic Regression, and Balanced Logistic Regression models
6. Compare model performance and select best-performed model

#### Performance Evaluation



## Citations

- Kaggle.Exploring Mental Health Data — https://www.kaggle.com/competitions/playground-series-s4e11
- Scikit-learn
- Pandas
