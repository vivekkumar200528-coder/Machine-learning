from statistics import linear_regression

from sklearn import preprocessing
from sklearn.model_selection import *
from sklearn.metrics import *
from sklearn.linear_model import LinearRegression


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

from sklearn.preprocessing import *

warnings.filterwarnings("ignore")

data = pd.read_csv('ford.csv')

# print(data.head())
# print(data.columns)
# print(data.shape)
# print(data.describe())
# print(data.isnull().any().any())

#EDA

# sns.histplot(data=data['price'],bins=50)
# plt.show()
#
# print(data.corr(numeric_only=True))
#
# sns.heatmap(data.corr(numeric_only=True),annot=True)
# plt.show()
#
# sns.boxplot(data=data , x='year' , y='price')
# plt.show()
#
# sns.scatterplot(data=data , x='mileage' , y='price')
# plt.show()
#
# sns.boxplot(data=data , x='engineSize' , y='price')
# plt.show()
#
# sns.boxplot(data=data , x='transmission' , y='price')
# plt.show()
#
# sns.boxplot(data=data , x='model' , y='price')
# plt.xticks(rotation=90)
# plt.tight_layout()
# plt.show()
#
# sns.boxplot(data=data , x='fuelType' , y='price')
# plt.show()
#
# sns.boxplot(data=data , x='tax' , y='price')
# plt.xticks(rotation=90)
# plt.show()
#
x=data.drop('price',axis=1)
y=data['price']

x_encoded =pd.get_dummies(x,columns=['model','transmission','fuelType'],drop_first = True)
print(x_encoded.head().astype(int))

encoder = LabelEncoder()

columns = ['model', 'transmission', 'fuelType']

Xlabel = x.copy()

for i in columns:
    Xlabel[i] = encoder.fit_transform(Xlabel[i])

print(Xlabel.head())

print(data['model'].value_counts())

numerical_cols=['year','mileage','tax','mpg','engineSize']
scaler = StandardScaler()
x_encoded[numerical_cols] = scaler.fit_transform(x_encoded[numerical_cols])

print(x_encoded.head())

Xlabel[['model', 'transmission', 'fuelType', 'year',
        'mileage', 'tax', 'mpg', 'engineSize']] = scaler.fit_transform(
    Xlabel[['model', 'transmission', 'fuelType', 'year',
            'mileage', 'tax', 'mpg', 'engineSize']]
)

print(Xlabel.head())

# Model Training

x_train, x_test, y_train, y_test = train_test_split(
    x_encoded, y, test_size=0.2, random_state=42
)

model = LinearRegression()

model.fit(x_train, y_train)

# Model Prediction

y_pred = model.predict(x_test)

# Model Evaluation

print("R2 Score:", r2_score(y_test, y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("Root Mean Squared Error:", np.sqrt(mean_squared_error(y_test, y_pred)))

x_train, x_test, y_train, y_test = train_test_split(
    Xlabel, y, test_size=0.2, random_state=42
)
model = LinearRegression()

model.fit(x_train, y_train)

# Model Prediction

y_pred = model.predict(x_test)

# Model Evaluation
print('-----------------------------------')
print("R2 Score of Xlabel:", r2_score(y_test, y_pred))
print("Mean Squared Error of Xlabel:", mean_squared_error(y_test, y_pred))
print("Mean Absolute Error of Xlabel:", mean_absolute_error(y_test, y_pred))
print("Root Mean Squared Error of Xlabel:", np.sqrt(mean_squared_error(y_test, y_pred)))