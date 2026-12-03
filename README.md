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
insert image 
* The depression group generally consisted of younger individuals compared to the no-depression group. This suggest that age may be a useful feature for classification.

##### Financial Stress
insert image

* Higher levels of financial stress appeared more frequently among individuals classified with depression

##### Sleep Duration


##### Dietary Habits


### Problem Formulation



* Define:
  * Input / Output
  * Models
    * Describe the different models you tried and why.
  * Loss, Optimizer, other Hyperparameters.

### Training

* Describe the training:
  * How you trained: software and hardware.
  * How did training take.
  * Training curves (loss vs epoch for test/train).
  * How did you decide to stop training.
  * Any difficulties? How did you resolve them?

### Performance Comparison

* Clearly define the key performance metric(s).
* Show/compare results in one table.
* Show one (or few) visualization(s) of results, for example ROC curves.

### Conclusions

* State any conclusions you can infer from your work. Example: LSTM work better than GRU.

### Future Work

* What would be the next thing that you would try.
* What are some other studies that can be done starting from here.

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
