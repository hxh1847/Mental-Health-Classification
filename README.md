# Predicting Depression: Exploring Mental Health through Machine Learning 
This Project explores the use of machine learning to predict depression status using data from kaggle's Exploring Mental Health Data competition.
 
## Overview
Mental Health and Human Behavior can be difficult to measure because they are influenced by many factors. I chose this project to better understand how machine learning can identify patterns within mental health data and how accurately it can predict depression status. My focus was to accurately predict depression status based on demographic, lifestyle, academic, and work-related factors. I approached this problem using binary classification with Logistic regression. I explored the relationships between different features, cleaned and prepared the data, and compared the performance of models with and without balanced class weights. The selected model achieved a validation accuracy of 93.86%, final test accuracy of 93.77%, and Kaggle private score of 93.905%.

## Summary of Workdone

### Data

Tabular data provided in CSV format.
Contains demographic, behavioral, lifestyle, academic, and work-related information.

* Labeled trading dataset: 140,700
* Unlabeled Kaggle Test dataset: 93,800
* Total: 234,500
  
* The original training dataset contains 19 columns, including the ID and target variable. After removing ID and Name, 17 input features remained.
  
* Main Features Include:
  - Age and Gender
  - Academic Pressure and Work Pressure
  - Financial Stress
  - Sleep Duration
  - Dietary Habits
  - Study and Job Satisfaction
  - Work/Study Hours
  - Family History of Mental Illness
  - History of Suicidal Thoughts
 * The target variable 'Depression', represented by two possible outcomes:
   - 0: No Depression
   - 1: Depression
   
#### Class Distribution

* Depression Status:
- No Depression (0) : 81.83%
Depression (1) : 18.17%

The dataset is imbalanced, meaning there are considerably more observations classified as 0 than 1. This was important to consider when evaluating model.

#### Data Split
Training : 70% (98,490)
Validation : 15% (21,105)
Testing : 15% (21,105)

stratified sampling was used to maintain approximately the same class distribution across all three samples.

#### Preprocessing / Clean up

Before training the models, several steps steps were taken to prepare data:
- Removed the ID and Name columns because they were not considered meaningful predictors.
- Replaced missing numerical values in academic and work-related features with 0 to represent unavailable information
- Replaced missing categorical values with "Unknown"
- Grouped unusual responses in Sleep Duration and Dietary Habits into an "Other" category
- Used median imputation for remaining missing numerical values
- Applied standardization to numerical features using StandardScaler
- Applied one-hot encoding to convert categorical features into numerical values

Many missing values appeared in features that may not apply to both students and working professionals. Instead of removing these observations, I preserved them while accounting for the missing information.


The imputation, scaling, and encoding parameters were learned from the training sample and then applied to the validation and test samples to reduce data leakage.

#### Data Visualization

Show a few visualization of the data and say a few words about what you see.

##### Age Distribution
![Age Distribution](age_distribution.png)

* The depression group generally consisted of younger individuals compared to the no-depression group. This suggest that age may be a useful feature for classification.

##### Financial Stress
![Financial Stress](financial_stress.png)
* Higher levels of financial stress appeared more frequently among individuals classified with depression.

##### Sleep Duration
![Sleep Duration](sleep_duration.png)
* Shorter sleep durations were more common within the depression group.

##### Dietary Habits
![Dietary Habits](dietary_habits.png)
Unhealthy dietary habits were more represented within the depression group.

### Problem Formulation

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

* Parameters |                     Configuration
- Loss function       |           Log Loss
- Optimizer           |           LBFGS
- Regularization      |           L2
- Regularization Parameter (C) |  1.0
- Maximum Iterations  |           1,000
- Convergence Tolerance |        0.0001
- Standard Model Class Weight   | None
- Balanced Model Class Weight   | Balanced
- Data Split Random State       | 42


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

****After selecting the best-performing model and completing the internal evaluation, a separate Logistic Regression model was trained using all 140,700 labeled observations to generate the final Kaggle predictions.****

### Performance Comparison
The models were evaluated using four performance metrics:
- Accuracy: Proportion of total predictions that were correct
- Precision: Proportion of predicted depression cases that positive depression label
- Recall: proportion of actual positive depression cases correctly identified
- F1-Score: Mean of precision and recall

Accuracy was the primary evaluation metric because it was the metric used in kaggle competition.

### Validation results 

xx

Standard logistic Regression achieved the highest accuracy, precision, and F1-score.

Balanced Logistic Regression achieved the highest recall, indicating that it was more effective at identifying positive depression cases. However, this also resulted in more false positives and lower overall accuracy.

### Final Internal Test Results
xx

### Confusion Matrix

### Kaggle Submission results
xx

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


* In this section, provide instructions at least one of the following:
   * Reproduce your results fully, including training.
   * Apply this package to other data. For example, how to use the model you trained.
   * Use this package to perform their own study.
* Also describe what resources to use for this package, if appropirate. For example, point them to Collab and TPUs.

### Overview of files in repository

* 
* Note that all of these notebooks should contain enough text for someone to understand what is happening.

### Software Setup
* List all of the required packages.
* If not standard, provide or point to instruction for installing the packages.
* Describe how to install your package.

### Data

* Point to where they can download the data.
* Lead them through preprocessing steps, if necessary.

### Training

* Describe how to train the model

#### Performance Evaluation

* Describe how to run the performance evaluation.


## Citations

* Provide any references.
