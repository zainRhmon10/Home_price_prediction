# 🏡 Boston House Price Prediction

This project is a **machine learning model** to predict house prices in Boston using the famous **Boston Housing Dataset**. The model uses **XGBoost** for regression and a **Streamlit** web app for easy interaction.

##  Dataset

The dataset contains information about housing in Boston, with 13 features including:

Feature  Description 
CRIM  :  Per capita crime rate by town 
ZN : Proportion of residential land zoned for lots > 25,000 sq.ft
INDUS : Proportion of non-retail business acres per town 
CHAS : Charles River dummy variable (1 if tract bounds river; 0 otherwise) 
NOX  Nitric oxide concentration (air pollution) 
RM : Average number of rooms per dwelling 
AGE : Proportion of owner-occupied units built before 1940 
DIS : Weighted distances to employment centers 
RAD : Accessibility to radial highways 
TAX : Property-tax rate per $10,000 
PTRATIO : Pupil-teacher ratio by town 
B : 1000(Bk - 0.63)^2 where Bk is proportion of blacks by town 
LSTAT : % lower status population 

The target variable is **MEDV** (Median value of owner-occupied homes in $1000s).

##  Tools & Libraries

- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- XGBoost
- Streamlit
- Pickle (for saving the trained model)

