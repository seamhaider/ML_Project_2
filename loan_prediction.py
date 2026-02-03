import numpy as np
import pandas as pd
# import seaborn as sns
# import matplotlib.pyplot as plt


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
df.head()


len(df.columns)
df.drop(columns='Loan_ID',inplace=True)
df.columns



X=df.drop(columns='Loan_Status')
y=df['Loan_Status']


numeric_features = X.select_dtypes(include = ['int64','float64']).columns
categorical_features = X.select_dtypes(include = ['object']).columns

print('Numeric',numeric_features)
print('Categorical',categorical_features)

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


X_train,X_test,y_train,y_test=train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=4)

# base larner
lr=LogisticRegression()
rf=RandomForestClassifier(n_estimators=100,random_state=42)
gb=GradientBoostingClassifier(n_estimators=100,random_state=42)


# Voting Classifier
voting_cla=VotingClassifier(
    estimators=[
        ('lr',lr),
        ('rf',rf),
        ('gb',gb)
         ]
    )



# Staking Ckassifier
staking_cla=StackingClassifier(
    estimators=[
        ('lr',lr),
        ('rf',rf),
        ('gb',gb)
         ],
    final_estimator=RidgeClassifier()
    )


# dictionary all model
train_model={
    'LogisticRegression':lr,
    'RandomForestClassifier':rf,
    'GradientBoostingClassifier':gb,
    'VotingClassifier':voting_cla,
    'StackingClassifier':staking_cla

}


result = []

for name, model in train_model.items():
    pipe = Pipeline(
        steps=[
            ('preprocessor', preprocessor),
            ('model', model)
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
        'Model_Name': name,
        'Accuracy': acc,
        'Precession': prec,
        'Recall': rec,
        'F1': f1
    })

result_df = pd.DataFrame(result).sort_values(by='F1', ascending=False)
print(result_df)