import streamlit as st
import numpy as np
import pickle

# Load model
model = pickle.load(open("house_price_model.pkl", "rb"))

st.title(" Boston House Price Prediction")

st.write("Enter the values for each feature. Hover on the '?' icon for explanations.")

# تنظيم الحقول في 2 أعمدة
col1, col2 = st.columns(2)

with col1:
    CRIM = st.number_input("Crime Rate", min_value=0.0, max_value=100.0, value=0.3,
                           help="Per capita crime rate by town")
    ZN = st.number_input("Residential Land Zone", min_value=0.0, max_value=100.0, value=12.0,
                         help="Proportion of residential land zoned for lots > 25,000 sq.ft")
    INDUS = st.number_input("Industrial proportion", min_value=0.0, max_value=30.0, value=3.0,
                            help="Proportion of non-retail business acres per town")
    CHAS = st.number_input("Charles River (0 or 1)", min_value=0, max_value=1, value=0,
                           help="1 if tract bounds river; 0 otherwise")
    NOX = st.number_input("Nitric oxide concentration", min_value=0.0, max_value=1.0, value=0.46,
                          help="Nitric oxide concentration (pollution)")

with col2:
    RM = st.number_input("Average number of rooms", min_value=1.0, max_value=10.0, value=6.5,
                         help="Average number of rooms per dwelling")
    AGE = st.number_input("Proportion of old houses", min_value=0.0, max_value=100.0, value=30.0,
                          help="Proportion of owner-occupied units built before 1940")
    DIS = st.number_input("Distance to employment centers", min_value=0.0, max_value=20.0, value=5.3,
                          help="Weighted distances to Boston employment centers")
    RAD = st.number_input("Accessibility to highways", min_value=1, max_value=24, value=5,
                          help="Index of accessibility to radial highways")
    TAX = st.number_input("Property tax rate", min_value=100, max_value=700, value=255,
                          help="Full-value property-tax rate per $10,000")

# باقي الحقول أسفل الأعمدة
PTRATIO = st.number_input("Pupil-teacher ratio", min_value=10.0, max_value=25.0, value=15.0,
                          help="Pupil-teacher ratio by town")
B = st.number_input("B value", min_value=0.0, max_value=400.0, value=396.9,
                    help="1000(Bk - 0.63)^2 where Bk is proportion of blacks by town")
LSTAT = st.number_input("Lower status population %", min_value=0.0, max_value=40.0, value=12.0,
                        help="Percentage of lower status population")

# زر التنبؤ
if st.button("Predict Price"):
    input_data = np.array([[CRIM,ZN,INDUS,CHAS,NOX,RM,AGE,DIS,RAD,TAX,PTRATIO,B,LSTAT]])
    prediction = model.predict(input_data)
    st.success(f" Predicted House Price: ${prediction[0]:,.2f}")