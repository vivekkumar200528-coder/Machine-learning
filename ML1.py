from statistics import correlation
from tkinter import Label
from unittest.mock import inplace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

data = pd.read_csv("insurance.csv")

print(data)
print(data.shape)
print(data.head())
print(data.info())

# EDA (Effectory data analysis)
print(data.describe())
print(data.isnull().sum())
print(data.columns)

# for data visualization
# numeric_columns=['age', 'bmi', 'children', 'charges']

# for col in numeric_columns:
#     plt.figure(figsize=(6, 4))
#     sns.histplot(data[col], kde=True, bins=20)
#     plt.title(f'Distribution of {col}')
#     plt.show()
#
# Categorical data visualization
# categorical_columns = [ 'children','sex', 'smoker', 'region']

# for col in categorical_columns:
#     plt.figure(figsize=(6, 4))
#     sns.countplot(x=col, data=data)
#     plt.title(f'Distribution of {col}')
#     plt.show()

#distribution in box plot
# for col in numeric_columns:
#     plt.figure(figsize=(6, 4))
#     sns.boxplot(x=data[col])
#     plt.title(f'Distribution of {col}')
#     plt.show()

# Correlation analysis
# plt.figure(figsize=(8, 6))
# sns.heatmap(data[numeric_columns].corr(), annot=True, cmap='coolwarm')
# plt.title('Correlation Heatmap')
# plt.show()

#data cleaned checking
df=data.copy()
print(df.shape)
print(df.drop_duplicates(inplace=True))
print(df.shape)
print(df.isnull().sum())
print(df.dtypes)


#label encoding
print(df['sex'].value_counts())
df["sex"]=df['sex'].map({"male":0,"female":1})
print(df.head())

print(df['smoker'].value_counts())
df["smoker"]=df['smoker'].map({"yes":1,"no":0})
print(df.head())

df.rename(columns={
    'sex': 'is_female',
    'smoker': 'is_smoker',
},inplace=True)
print(df.head())

#one hot encoding
print(df['region'].value_counts())

df=pd.get_dummies(df,columns=['region'],drop_first=True)
print(df.head())

df=df.astype('int')
print(df.head())

#Feature engineering and Extraction
# sns.histplot(df['bmi'])
# plt.show()

df['BMI_category'] = pd.cut(
    df['bmi'],
    bins=[0, 18.5, 25, 30, float('inf')],
    labels=['underweight', 'normal', 'overweight', 'obese'],
    right=False
)
print(df.head())

# sns.histplot(df['age'])
# plt.show()

df['age_category'] = pd.cut(
    df['age'],
    bins=[0, 18, 45, 65, float('inf')],
    labels=['children', 'youth', 'middle aged', 'senior citizen'],
    right=False
)

print(df.head())

df=pd.get_dummies(df,columns=['BMI_category'],drop_first=True,dtype=int)

print(df.head())


# Feature Scaling
print(df.columns)

from sklearn.preprocessing import StandardScaler
cols=['age','bmi','children']
scaler=StandardScaler()

df[cols]=scaler.fit_transform(df[cols])
print(df.head())

#feature extraction
from scipy.stats import pearsonr

# Encode age category (if not already encoded)
df = pd.get_dummies(
    df,
    columns=['age_category'],
    drop_first=True,
    dtype=int
)

# Select numerical and Boolean features
selected_features = df.select_dtypes(
    include=['number', 'bool']
).columns.tolist()

# Remove target variable
selected_features.remove('charges')

# Calculate Pearson correlation
correlations = {
    feature: pearsonr(
        df[feature].astype(float),
        df['charges'].astype(float)
    )[0]
    for feature in selected_features
    if df[feature].nunique() > 1
}

# Convert dictionary into DataFrame
correlations_df = pd.DataFrame(
    list(correlations.items()),
    columns=['feature', 'pearson correlation']
)

# Sort correlation values
correlations_df.sort_values(
    by='pearson correlation',
    ascending=False,
    inplace=True
)

print(correlations_df)

from scipy.stats import chi2_contingency
import pandas as pd

cat_features = [
    'is_female',
    'is_smoker',
    'region_northwest',
    'region_southeast',
    'region_southwest',
    'BMI_category_normal',
    'BMI_category_overweight',
    'BMI_category_obese'
]

alpha = 0.05

# Convert continuous charges into four categories
df['charges_bin'] = pd.qcut(
    df['charges'], q=4, labels=False
)

chi2_results = {}

for feature in cat_features:
    contingency = pd.crosstab(
        df[feature], df['charges_bin']
    )

    chi2_stat, p_value, _, _ = chi2_contingency(contingency)

    decision = (
        'Reject Null Hypothesis'
        if p_value < alpha
        else 'Fail to Reject Null Hypothesis'
    )

    chi2_results[feature] = {
        'chi2_statistic': chi2_stat,
        'p_value': p_value,
        'decision': decision
    }

# Convert results into DataFrame
chi2_df = pd.DataFrame(chi2_results).T

# Sort according to p-value
chi2_df = chi2_df.sort_values(by='p_value')

print(chi2_df)

# final df
final_df=df[['age','bmi','is_smoker','region_southeast','is_female','BMI_category_obese']]
print(final_df.head())