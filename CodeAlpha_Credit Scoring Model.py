
# Project creadit card scoring 

'''
1 : banda defaulter hey , ise loan nai dena , 
0 : banda sai hey bank trust kr sakta hey 
'''

import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 
from sklearn.model_selection import train_test_split , GridSearchCV , RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score , classification_report , confusion_matrix , roc_auc_score ,log_loss
from imblearn.over_sampling import SMOTE
from collections import Counter
import time 
import joblib


df = pd.read_csv('CodeAlpha_Credit Scoring Model/cs-training.csv').drop('Unnamed: 0' , axis=1)
print(df.head())

df_original = df.copy()

# looking columns of this dataset
print('-'*50)
print('columns of this dataset')
print(df.columns)
print(len(df.columns))

# check shape of this dataset
print('-'*50)
print('Shape of this dataset')  
print(df.shape)    # (150000, 11)

# check null values
print('-'*50)
print('check Null Values')
print(df.isnull().sum())
'''
MonthlyIncome & NumberOfDependents  has null values , first of all we will check if the data is randomly
missing then we can remove , if the data is missing in pattern then not possible , if we remove , we will
lose tha data
'''

# check info
print('-'*50) 
print('Info of this dataset')
print(df.info())

# check statistical summary of numerical columns
print('-'*50)
print('statistical summary of numerical columns')
print(df.describe())

#==================
# Data Cleaning 
#==================

# check data is randomly missing or missing in pattern
full_data_mean = df.mean(numeric_only=True)

# find mean of rows where data is missing 
missing_MonthlyIncome_rows = df[df['MonthlyIncome'].isnull()]
missing_NumberOfDependents_rows = df[df['NumberOfDependents'].isnull()]
missing_MonthlyIncome_mean = missing_MonthlyIncome_rows.mean(numeric_only=True)
missing_NumberOfDependents_mean = missing_NumberOfDependents_rows.mean()

# create comparison df 
comparison_df = pd.DataFrame({
    'Full Data Mean' : full_data_mean ,
    'Missing_MonthlyIncome_rows_mean' : missing_MonthlyIncome_mean ,
    'Missing_NumberOfDependents_rows_Mean' : missing_NumberOfDependents_mean
})
print(comparison_df)

'''
so the data is missing in pattern not randomly , so its dangerous if we remove missing data then we lose too much data , 
we will fill empty rows with median
'''

# filling empty rows with median 
df.fillna({'MonthlyIncome': df['MonthlyIncome'].median(),
           'NumberOfDependents': df['NumberOfDependents'].median()},
          inplace=True)
print('Filling Empty Rows With Median Successfully')
 

#--------------------------
# check outliers

cols_to_boxplot = ['SeriousDlqin2yrs', 'RevolvingUtilizationOfUnsecuredLines', 'age',
       'NumberOfTime30-59DaysPastDueNotWorse', 'DebtRatio', 'MonthlyIncome',
       'NumberOfOpenCreditLinesAndLoans', 'NumberOfTimes90DaysLate',
       'NumberRealEstateLoansOrLines', 'NumberOfTime60-89DaysPastDueNotWorse',
       'NumberOfDependents']

plt.figure(figsize=(10,8))
for i,col in enumerate(cols_to_boxplot) :
    plt.subplot(3 , 4 , i+1)
    sns.boxplot(y=df[col])
plt.tight_layout()
plt.savefig(r'C:\GitHub Repositories\CodeAlpha_Credit Scoring Model\graph\Outliers.png' , dpi=300)
print('Outliers Graph save Successfully')


#----------------------------
# check unique values for each coulmn 
print('-'*50)
print(df.nunique())

#RevolvingUtilizationOfUnsecuredLines , DebtRatio , MonthlyIncome . these column  has countinuous data

#-----------------------------
# capping 

# RevolvingUtilizationOfUnsecuredLines  :  values must be 0 or 1 , so we will set 2 for safety , data type if float so we use 2.0
df['RevolvingUtilizationOfUnsecuredLines'] = df['RevolvingUtilizationOfUnsecuredLines'].clip(upper=2.0)

# DebtRatio  : possible it might be above 0 and 2 , we will set 1.5
df['DebtRatio'] = df['DebtRatio'].clip(upper=1.5)

# 50 + loans are comming in the boxplot , but this can never happen
# we are setting 10 loans but this is also too much  
df['NumberRealEstateLoansOrLines'] = df['NumberRealEstateLoansOrLines'].clip(upper=10)

# dependents 20 plus might be possible but it has extreme outliers
df['NumberOfDependents'] = df['NumberOfDependents'].clip(upper=10)

due_cols = ['NumberOfTime30-59DaysPastDueNotWorse',
            'NumberOfTime60-89DaysPastDueNotWorse',
            'NumberOfTimes90DaysLate']
for col in due_cols:
    df[col] = df[col].clip(upper=10)


# Now we will use IQR Capping these columns ('MonthlyIncome', 'age')
IQR_cap_cols = ['MonthlyIncome', 'age']
# 'MonthlyIncome' :  Lower Bound : -1342.50 , Upper Bound :  12645.50
# 'age' : Lower Bound :  8.00 , Upper Bound :  96.00

def apply_iqr_capping(df , columns) :
    for column in columns:
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)

        IQR = Q3 - Q1

        # set boundries 
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        df[column] = np.where(df[column] < lower_bound, lower_bound, df[column])
        df[column] = np.where(df[column] > upper_bound, upper_bound, df[column])
    
        print(f'capping successfully for {df[column]}')

        print(f'Lower Bound : {lower_bound : .2f} , Upper Bound : {upper_bound : .2f}')
        print('-'*50)

apply_iqr_capping(df , IQR_cap_cols)
  
#------------------------------
#outlieres after fixing 

cols_to_boxplot = ['SeriousDlqin2yrs', 'RevolvingUtilizationOfUnsecuredLines', 'age',
       'NumberOfTime30-59DaysPastDueNotWorse', 'DebtRatio', 'MonthlyIncome',
       'NumberOfOpenCreditLinesAndLoans', 'NumberOfTimes90DaysLate',
       'NumberRealEstateLoansOrLines', 'NumberOfTime60-89DaysPastDueNotWorse',
       'NumberOfDependents']

plt.figure(figsize=(10,8))
for i,col in enumerate(cols_to_boxplot) :
    plt.subplot(3 , 4 , i+1)
    sns.boxplot(y=df[col])
plt.suptitle('Outliers After Fixing')
plt.tight_layout()
plt.savefig(r'C:\GitHub Repositories\CodeAlpha_Credit Scoring Model\graph\Outliers After Fixing.png' , dpi=300)
print('Outliers Graph After fixing save Successfully')
print('Outliers are successfully fixed')

#=======================
# feature Enginnering
#=======================

# adding three late payment column to a Total Late
df['TotalLate'] = (df['NumberOfTime30-59DaysPastDueNotWorse'] + 
                   df['NumberOfTime60-89DaysPastDueNotWorse'] + 
                   df['NumberOfTimes90DaysLate'])

# Age is very important in credit scoring , oftenly the income source changed after 65 years
df['IsRetired'] = np.where(df['age'] > 65 , 1 , 0)

# how many payment remained after returning debt 
df['MonthlyBalance'] = df['MonthlyIncome'] - (df['MonthlyIncome'] * df['DebtRatio'])

print('Feature Enginnering Complete. New Coulmns Has been Added.')

#--------------------------------

# outliers fater feature enginnering

cols_to_boxplot =['TotalLate', 'IsRetired', 'MonthlyBalance']

plt.figure(figsize=(10,8))
for i,col in enumerate(cols_to_boxplot) :
    plt.subplot(1 , 3 , i+1)
    sns.boxplot(y=df[col])
plt.tight_layout()
plt.savefig(r'C:\GitHub Repositories\CodeAlpha_Credit Scoring Model\graph\Outliers After Feature Engineering.png' , dpi=300)
print('Outliers after feature engineering Graph save Successfully')




# Check skewness of data 

cols_to_histogram = ['SeriousDlqin2yrs', 'RevolvingUtilizationOfUnsecuredLines', 'age',
       'NumberOfTime30-59DaysPastDueNotWorse', 'DebtRatio', 'MonthlyIncome',
       'NumberOfOpenCreditLinesAndLoans', 'NumberOfTimes90DaysLate',
       'NumberRealEstateLoansOrLines', 'NumberOfTime60-89DaysPastDueNotWorse',
       'NumberOfDependents', 'TotalLate', 'IsRetired', 'MonthlyBalance']

plt.figure(figsize=(10,8))
for i , col in enumerate(cols_to_histogram) :
    plt.subplot(5,3,i+1)
    sns.histplot(df[col] , kde=True)
    
plt.tight_layout()
plt.savefig(r'C:\GitHub Repositories\CodeAlpha_Credit Scoring Model\graph\Skewness of data.png' ,dpi=300)
print('Graph of Skewness save successfully')

#=====================
# Log Transformation
#=====================
# we will apply log transformation of these column for normal distribution

# List of skewed countinuous columns
skewed_cols = [
    'RevolvingUtilizationOfUnsecuredLines',
    'DebtRatio',
    'MonthlyIncome',
    'NumberOfOpenCreditLinesAndLoans'
]
for col in skewed_cols:
    df[col] = np.log1p(df[col])

print('Log Transformation applied to skewed columns')


#-------------------------------

#====================
# separate Features
#====================
X = df.drop('SeriousDlqin2yrs', axis=1)
y = df['SeriousDlqin2yrs']

#====================
# Splitting the data
#====================

# splitting the data (80% for training and 20% for testing)
X_train , X_test , y_train , y_test = train_test_split(X , y , test_size=0.2 , random_state=42)


#===================================
# check the data is imbalance or not
# ==================================
value_counts = df['SeriousDlqin2yrs'].value_counts()

plt.figure(figsize=(8,6))
sns.barplot(x=value_counts.index , y=value_counts.values , color='skyblue')
plt.title('Check Data Is Imbalance Or Not')
plt.savefig(r'C:\GitHub Repositories\CodeAlpha_Credit Scoring Model\graph\Check Imbalance Data.png' ,dpi=300)

# check data percentage (how much percentage of 0 or 1 )
percentage = df['SeriousDlqin2yrs'].value_counts(normalize=True)*100
print(percentage.round(2))

# the data is imbalance , we will use smote to handle this data

# initialize smote
smote = SMOTE(random_state=42)
# only resample of training data 
X_train_res , y_train_res = smote.fit_resample(X_train , y_train)

# check new class balance
print('-'*50)
print('Resampled Dataset shape :')
print(Counter(y_train_res))
print('-'*50)



#==================
# Feature Scaling
#==================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_res)
X_test_scaled = scaler.transform(X_test)

#============
# Modeling
#============

#--------------------
# Logistic regression
#--------------------

# First we will apply Logistic regression
lr_model = LogisticRegression(C=1.0)
lr_model.fit(X_train_scaled , y_train_res)
y_pred_lr = lr_model.predict(X_test_scaled)

print('-'*50)
print('results of Logistic Regression')
print(f'Accuracy : {accuracy_score(y_test , y_pred_lr)*100 : .2f}')
print(f'Classification report :') 
print(classification_report(y_test, y_pred_lr))
print('Confusion Matrix')
cm = confusion_matrix(y_test , y_pred_lr)
print(cm)
print('-'*50)

plt.figure(figsize=(6,5))
sns.heatmap(cm , annot=True , cmap='coolwarm' , fmt='d')
plt.title('Confusion Matrix of Logistic regtression')
plt.savefig(r'C:\GitHub Repositories\CodeAlpha_Credit Scoring Model\graph\cm of Logistic Regression.png' , dpi=300)

'''
#----------------
# Random forest
#----------------

start_time_rf = time.time() # training start

# parameter_tuning
param_dist_rf = {
    'n_estimators': [100, 200, 300],       # Kitne trees banayein
    'max_depth': [None, 10, 20, 30],       # Tree ki maximum depth
    'max_features': ['sqrt', 'log2'],      # Har split pe kitne features consider karein
    'min_samples_split': [2, 5, 10],       # Node split hone ke liye minimum samples
    'min_samples_leaf': [1, 2, 4],         # Leaf node mein minimum samples
    'bootstrap': [True, False]             # Bootstrap sampling use karein ya nahi
}
random_search_rf = RandomizedSearchCV(RandomForestClassifier(random_state=42), 
                                      n_iter=250 ,
                                      param_distributions=param_dist_rf,
                                      cv=3,
                                      scoring='f1', # too much usefull for imbalance
                                      n_jobs=-1,
                                      verbose=2 # for live progress
                                      ) 
random_search_rf.fit(X_train_scaled , y_train_res)
best_model_rf = random_search_rf.best_estimator_
y_pred_rf = best_model_rf.predict(X_test_scaled)

#=======================================
# Save best parameter , model and scaler
#=======================================
# NOTE: save best parameters for again use 
best_params_rf = random_search_rf.best_params_  # it returns Dictionary
pd.DataFrame([best_params_rf]).to_csv("Best Parameters RF.csv", index=False)  # [best_params] this will create list that might be easily convert in row in dataframe

# save model and scaler
joblib.dump(best_model_rf, r'C:\GitHub Repositories\CodeAlpha_Credit Scoring Model\best_model_rf.pkl')
joblib.dump(scaler , r'C:\GitHub Repositories\CodeAlpha_Credit Scoring Model\Scaler.pkl')

print('-'*50)
print('results of Random forest Classifier')
print(f'Accuracy : {accuracy_score(y_test , y_pred_rf)*100 : .2f}')
print(f'Classification report :') 
print(classification_report(y_test, y_pred_rf))
print('Confusion Matrix')
cm = confusion_matrix(y_test , y_pred_rf)
print(cm)

end_time_rf = time.time()

print("Total training time of Random Forest (seconds):", end_time_rf - start_time_rf)
print("Total training time Random Forest (minutes):", (end_time_rf - start_time_rf)/60)

print('-'*50)

plt.figure(figsize=(6,5))
sns.heatmap(cm , annot=True , cmap='coolwarm' , fmt='d')
plt.title('Confusion Matrix of Random Forest')
plt.savefig(r'C:\GitHub Repositories\CodeAlpha_Credit Scoring Model\graph\cm of Random forest.png' , dpi=300)

'''

#-----------
# XG Boost
#-----------
print('training of XG Boost Start')
start_time_xg = time.time()
para_dist_xg = {
    'n_estimators': [100 ,200,  300, 500 , 800 , 1000],        # Kitne trees banayein
    'max_depth': [3, 5, 7],         # Tree ki depth
    'learning_rate': [0.01, 0.05, 0.1], # Step size shrinkage
    'subsample': [0.7, 0.8, 0.9],           # Row sampling
    'colsample_bytree': [0.7, 0.8, 0.9],    # Column sampling per tree
    'gamma': [0, 1, 5]                 # Minimum loss reduction
}
random_search_xg = RandomizedSearchCV(XGBClassifier(random_state=42), n_iter=250,
                                      param_distributions=para_dist_xg , cv=5 , scoring='f1' , n_jobs=-1, verbose=2)
random_search_xg.fit(X_train_scaled , y_train_res)
best_model_xg = random_search_xg.best_estimator_
y_pred_xg = best_model_xg.predict(X_test_scaled)

# Probability predictions (needed for AUC & Log Loss)
y_pred_proba = best_model_xg.predict_proba(X_test_scaled)[:, 1]

y_pred_proba_no_slicing = best_model_xg.predict_proba(X_test_scaled) # for printing without slicing 
print('-'*50)
print('probability of xg boost')
print(y_pred_proba_no_slicing)
print('-'*50)

# NOTE: save best parameters for again use 
best_params_xg = random_search_xg.best_params_
pd.DataFrame([best_params_xg]).to_csv("Best Parameters XGBoost.csv", index=False)

# save model and scaler 
joblib.dump(best_model_xg, r'C:\GitHub Repositories\CodeAlpha_Credit Scoring Model\best_model_XGBoost.pkl')
print('Model Saved Successfully')
joblib.dump(scaler , r'C:\GitHub Repositories\CodeAlpha_Credit Scoring Model\Scaler.pkl')
print('Scaler Saved Successfully')


print('-'*50)
print('results of XGBoost Classifier')
print(f'Accuracy : {accuracy_score(y_test , y_pred_xg)*100 : .2f}')
print(f'Classification report :') 
print(classification_report(y_test, y_pred_xg))
print('Confusion Matrix')
cm = confusion_matrix(y_test , y_pred_xg)
print(cm)
# ROC-AUC
roc_auc = roc_auc_score(y_test, y_pred_proba)
print("ROC-AUC Score:", roc_auc)

# Log Loss
logloss = log_loss(y_test, y_pred_proba)
print("Log Loss:", logloss)


end_time_xg = time.time()

print("Total training time XG Boost (seconds):", end_time_xg - start_time_xg)
print("Total training time XG Boost (minutes):", (end_time_xg - start_time_xg)/60)

print('-'*50)

plt.figure(figsize=(6,5))
sns.heatmap(cm , annot=True , cmap='coolwarm' , fmt='d')
plt.title('Confusion Matrix of XG Boost')
plt.savefig(r'C:\GitHub Repositories\CodeAlpha_Credit Scoring Model\graph\cm of XG Boost .png' , dpi=300)



'''
---------------------------
probability of xg boost
[[0.9961658  0.00383418]
 [0.9984509  0.00154913]
 [0.99115396 0.00884602]
 ...
 [0.96047735 0.03952266]
 [0.9970925  0.00290752]
 [0.996765   0.00323498]]
--------------------------------
Model Saved Successfully
Scaler Saved Successfully
--------------------------------
results of XGBoost Classifier
Accuracy :  93.19
Classification report :
              precision    recall  f1-score   support

           0       0.95      0.98      0.96     28044
           1       0.46      0.25      0.33      1956

    accuracy                           0.93     30000
   macro avg       0.70      0.62      0.65     30000
weighted avg       0.92      0.93      0.92     30000

Confusion Matrix
[[27460   584]
 [ 1458   498]]
ROC-AUC Score: 0.8375688536039919
Log Loss: 0.19475228004882114
Total training time XG Boost (seconds): 2172.2696838378906
Total training time XG Boost (minutes): 36.20449473063151
-------------------------------------------------------------
PS C:\CodeAlpha_Credit Scoring Model>

'''