import numpy as np
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression,RidgeClassifier
from sklearn.ensemble import RandomForestClassifier,VotingClassifier,StackingClassifier
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import warnings
warnings.filterwarnings('ignore')



df=pd.read_csv('loan_prediction.csv')
print(df.head(5))


df.drop(columns='Loan_ID',inplace=True)
print('\nFinal Selected Column: ',df.columns)


X=df.drop(columns='Loan_Status')
y=df['Loan_Status']


numeric_features = X.select_dtypes(include = ['int64','float64']).columns
categorical_features = X.select_dtypes(include = ['object']).columns

# For numeric Features
numeric=Pipeline(
    steps=[
        ('imputer',SimpleImputer(strategy='median')),
        ('scaler',StandardScaler())
    ]
)

# For Catagoric Features
categorical=Pipeline(
    steps=[
        ('imputer',SimpleImputer(strategy='most_frequent')),
        ('encoder',OneHotEncoder(handle_unknown='ignore'))
    ]
)

# Preprocessing tham / Combine them
preprocessor=ColumnTransformer(
    transformers=[
        ('numeiuc',numeric,numeric_features),
        ('catagoric',categorical,categorical_features)
    ]

)

# Train Test Split
X_train,X_test,y_train,y_test=train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=4)

lr = LogisticRegression(
    class_weight='balanced',
    max_iter=1000
)



result = []
pipe = Pipeline(
    steps=[
        ('preprocessor', preprocessor),
        ('model', lr)
    ]
    )

pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)

# evaluate
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='macro')
rec = recall_score(y_test, y_pred, average='macro')
f1 = f1_score(y_test, y_pred, average='macro')


result.append({
        'Model_Name': lr,
        'Accuracy': acc,
        'Precession': prec,
        'Recall': rec,
        'F1': f1
    })

result_df = pd.DataFrame(result)
print("\nFinal Test Result With Logistic Regression: \n",result_df)

with open('final_laptop_pred.pkl','wb') as file:
    pickle.dump(pipe,file)

print ('\nOKEY Almost Done')