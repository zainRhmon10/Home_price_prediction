import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 
import sklearn.datasets
from sklearn.model_selection import train_test_split

from xgboost import XGBRegressor 
from sklearn import metrics 
import pickle

#loading the dataset 
house_price_dataset = pd.read_csv("./boston.csv")
house_price_dataset.head()
print("loading")

#checking the numbers of rows and columns in the data 
house_price_dataset.shape

#check for missing values
if house_price_dataset.isnull().sum().sum() == 0:
    print("not exict null")
else:
    print("exict null")

#statistical measure in the dataset
house_price_dataset.describe()

#understanding the correlation between the data
correlation = house_price_dataset.corr()

#construction the heatmap to understand the correlation
plt.figure(figsize=(10 ,10))
sns.heatmap(correlation ,cbar= True  , square= True , fmt = '.1f' , annot= True , annot_kws={'size' : 8} , cmap='Blues' )

#split the data and target
x = house_price_dataset.drop(['MEDV'] , axis=1)
y = house_price_dataset['MEDV']

print(x)
print(y)

X_train , X_test , y_train , y_test = train_test_split(x ,y , test_size=0.2 , random_state=2)

print (x.shape , X_train.shape , X_test.shape)

#model training 
model = XGBRegressor()

model.fit(X_train , y_train)
training_data_prediction = model.predict(X_train)
r2_train = metrics.r2_score(y_train , training_data_prediction)
print("R squared error (train): ", r2_train)


test_data_prediction = model.predict(X_test)
r2_test = metrics.r2_score(y_test , test_data_prediction)
print("R squared error (train): ", r2_test)

plt.scatter(y_test , test_data_prediction)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Prices")
plt.show()

# save model
with open("house_price_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("Model saved!")