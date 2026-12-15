import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import warnings

from matplotlib import category
from pandas.io.stata import categorical_conversion_warning
from seaborn import categorical

warnings.filterwarnings('ignore')

data=pd.read_csv("heart.csv")

#EDA
print(data.shape)
print(data.head())
print(data.describe())
print(data.isnull())
print(data.isnull().sum())

numeric_cols=data.select_dtypes(include='number').columns.tolist()
print(numeric_cols)

categorical_cols=data.select_dtypes(include='object').columns.tolist()
print(categorical_cols)

#Data visualization
# for col in numeric_cols:
#     plt.figure(figsize = (6,4))
#     sns.boxplot(x = col, data = data)
#     plt.title(f'Distribution of{col}')
#     plt.show()

# for col in categorical_cols:
#     plt.figure(figsize = (6,4))
#     sns.boxplot(x = col, data = data)
#     plt.title(f'Distribution of {col}')
#     plt.show()

# Correlation analysis
# plt.figure(figsize = (8,6))
# sns.heatmap(data[numeric_cols].corr(), annot=True ,cmap='coolwarm')
# plt.title('Correlation Matrix')
# plt.show()

print(data.duplicated().sum())
print(data['HeartDisease'].value_counts().plot(kind='bar'))
# plt.show()

plt.figure(figsize=(15, 12))

def plotting(var, num):
    plt.subplot(3, 3, num)
    sns.histplot(data[var], kde=True)
    plt.title(f'Distribution of {var}')

# plotting('Age', 1)
# plotting('RestingBP', 2)
# plotting('Cholesterol', 3)
# plotting('FastingBS', 4)
# plotting('MaxHR', 5)
# plotting('Oldpeak', 6)
# plotting('HeartDisease', 7)
#
# plt.tight_layout()
# plt.show()

#Data cleaning
print(data['Cholesterol'].value_counts())
ch_mean=data.loc[data['Cholesterol'] != 0, 'Cholesterol'].mean()
print(ch_mean)
data['Cholesterol'] = data['Cholesterol'].replace(0,ch_mean)
data['Cholesterol'] = data['Cholesterol'].round(2)

rbp_mean=data.loc[data['RestingBP'] != 0 , 'RestingBP'].mean()
print(rbp_mean)

data['RestingBP'] = data['RestingBP'].replace(0,rbp_mean)
data['RestingBP'] = data['RestingBP'].round(2)

# def plotting(var, num):
#      plt.subplot(3, 3, num)
#      sns.histplot(data[var], kde=True)
#      plt.title(f'Distribution of {var}')
#
# plotting('Age', 1)
# plotting('RestingBP', 2)
# plotting('Cholesterol', 3)
#
# plotting('MaxHR', 4)
# plt.tight_layout()
# plt.show()

# sns.countplot(x=data['Sex'],hue=data['HeartDisease'])
# plt.show()
#
# sns.countplot(x=data['ChestPainType'],hue=data['HeartDisease'])
# plt.show()

# sns.countplot(x=data['RestingECG'])
# plt.show()
#
# sns.countplot(x=data['HeartDisease'])
# plt.show()

# sns.countplot(x=data['FastingBS'],hue=data['HeartDisease'])
# plt.show()
#
# sns.boxplot(x='HeartDisease',y='Cholesterol',data=data)
# plt.show()
#
# sns.violinplot(x='HeartDisease',y='Age',data=data)
# plt.show()
#
# sns.heatmap(data.corr(numeric_only=True) , annot=True)
# plt.show()

#Data preprocessing and Data cleaning
df=pd.get_dummies(data,drop_first=True)
print(df.astype(int))

from sklearn.preprocessing import StandardScaler
numeric_col=['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
scaler = StandardScaler()
df[numeric_col] = scaler.fit_transform(df[numeric_col])
print(df.head())