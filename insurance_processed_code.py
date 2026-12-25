from statistics import correlation
from tkinter import Label

from sklearn.model_selection import train_test_split

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")


data=pd.read_csv('insurance_processed.csv')

x =  data.drop('charges', axis=1)
y = data['charges']

x_train,x_test,y_train,y_test=train_test_split(x,y, test_size= 0.20, random_state= 42)

from sklearn.linear_model import LinearRegression
regressor = LinearRegression()
regressor.fit(x_train,y_train)

y_pred = regressor.predict(x_test)

from sklearn.metrics import *
# r2_score(y_test, y_pred)
print(r2_score(y_test, y_pred))
