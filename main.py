# importing dependencies
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn import metrics

import joblib

# load dataset
car_dataset = pd.read_csv('data/car data.csv')

# basic exploration
print(car_dataset.head())
print(car_dataset.shape)
print(car_dataset.describe())
print(car_dataset.info())

# check missing values
print(car_dataset.isnull().sum())

# categorical value distribution
print(car_dataset.Fuel_Type.value_counts())
print(car_dataset.Seller_Type.value_counts())
print(car_dataset.Transmission.value_counts())

# encoding categorical columns
car_dataset.replace({
    'Fuel_Type': {'Petrol': 0, 'Diesel': 1, 'CNG': 2},
    'Seller_Type': {'Dealer': 0, 'Individual': 1},
    'Transmission': {'Manual': 0, 'Automatic': 1}
}, inplace=True)

# feature engineering (important improvement)
car_dataset['Car_Age'] = 2024 - car_dataset['Year']
car_dataset.drop(['Year'], axis=1, inplace=True)

print(car_dataset.head())

# splitting data
X = car_dataset.drop(['Car_Name', 'Selling_Price'], axis=1)
Y = car_dataset['Selling_Price']

# train-test split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.1, random_state=2
)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# -------------------------
# Linear Regression
# -------------------------
lin_reg_model = LinearRegression()
lin_reg_model.fit(X_train, Y_train)

train_pred_lr = lin_reg_model.predict(X_train)
test_pred_lr = lin_reg_model.predict(X_test)

print("Linear Regression Train R2:", metrics.r2_score(Y_train, train_pred_lr))
print("Linear Regression Test R2:", metrics.r2_score(Y_test, test_pred_lr))

# -------------------------
# Lasso Regression
# -------------------------
lasso_model = Lasso()
lasso_model.fit(X_train, Y_train)

train_pred_lasso = lasso_model.predict(X_train)
test_pred_lasso = lasso_model.predict(X_test)

print("Lasso Train R2:", metrics.r2_score(Y_train, train_pred_lasso))
print("Lasso Test R2:", metrics.r2_score(Y_test, test_pred_lasso))

# -------------------------
# Random Forest (Improved Model)
# -------------------------
rf_model = RandomForestRegressor()
rf_model.fit(X_train, Y_train)

train_pred_rf = rf_model.predict(X_train)
test_pred_rf = rf_model.predict(X_test)

print("Random Forest Train R2:", metrics.r2_score(Y_train, train_pred_rf))
print("Random Forest Test R2:", metrics.r2_score(Y_test, test_pred_rf))

# -------------------------
# Model Comparison
# -------------------------
models = {
    "Linear Regression": test_pred_lr,
    "Lasso Regression": test_pred_lasso,
    "Random Forest": test_pred_rf
}

print("\nModel Comparison (Test R2 Scores):")
for name, preds in models.items():
    print(name, ":", metrics.r2_score(Y_test, preds))

# -------------------------
# Visualization
# -------------------------
plt.figure()
plt.scatter(Y_test, test_pred_rf)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Random Forest: Actual vs Predicted")
# plt.show()

# -------------------------
# Save model
# -------------------------
joblib.dump(rf_model, "model.pkl")


# -------------------------
# Prediction System
# -------------------------

# Example input:
# [Present_Price, Driven_kms, Fuel_Type, Seller_Type, Transmission, Owner, Car_Age]
input_data = (5.59, 27000, 0, 0, 0, 0, 10)

input_data_df = pd.DataFrame(
    [input_data],
    columns=X.columns
)

prediction = rf_model.predict(input_data_df)

print("\nPredicted Selling Price:", prediction[0])