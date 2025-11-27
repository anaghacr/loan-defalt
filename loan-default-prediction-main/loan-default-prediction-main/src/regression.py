# src/regression.py

import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import gc

def run_regression():
    data = np.load("data/processed_data.npz", allow_pickle=True)
    X_train_r, X_test_r = data["X_train_r"], data["X_test_r"]
    y_train_r, y_test_r = data["y_train_r"], data["y_test_r"]

    print("\n--- Training and Evaluating Regression Models ---")

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_train_r_scaled = scaler_X.fit_transform(X_train_r)
    X_test_r_scaled = scaler_X.transform(X_test_r)
    y_train_r_scaled = scaler_y.fit_transform(y_train_r.reshape(-1, 1)).ravel()

    joblib.dump(scaler_X, 'data/scaler_X_reg.pkl')
    joblib.dump(scaler_y, 'data/scaler_y_reg.pkl')
    print("✅ Regression scalers saved successfully.")

    print("\n--- Training Ridge Regression ---")
    ridge_reg = Ridge(alpha=1.0, random_state=42)
    ridge_reg.fit(X_train_r_scaled, y_train_r_scaled)
    y_pred_r_ridge_scaled = ridge_reg.predict(X_test_r_scaled)
    y_pred_r_ridge = scaler_y.inverse_transform(y_pred_r_ridge_scaled.reshape(-1, 1)).ravel()
    print(f"Ridge Regression MSE: {mean_squared_error(y_test_r, y_pred_r_ridge):.4f}, R²: {r2_score(y_test_r, y_pred_r_ridge):.4f}")

    print("\n--- Training ANN Regressor ---")
    ann_reg = MLPRegressor(
        hidden_layer_sizes=(32, 16), max_iter=300, random_state=42,
        early_stopping=True, n_iter_no_change=10, verbose=1
    )
    ann_reg.fit(X_train_r_scaled, y_train_r_scaled)
    y_pred_r_ann_scaled = ann_reg.predict(X_test_r_scaled)
    y_pred_r_ann = scaler_y.inverse_transform(y_pred_r_ann_scaled.reshape(-1, 1)).ravel()
    print(f"ANN MSE: {mean_squared_error(y_test_r, y_pred_r_ann):.4f}, R²: {r2_score(y_test_r, y_pred_r_ann):.4f}")

    print("\n--- Training Random Forest Regressor ---")
    rf_reg_best = RandomForestRegressor(
        n_estimators=100, max_depth=10, random_state=42, n_jobs=-1, verbose=1
    )
    rf_reg_best.fit(X_train_r_scaled, y_train_r)
    y_pred_r_rf = rf_reg_best.predict(X_test_r_scaled)
    print(f"RF MSE: {mean_squared_error(y_test_r, y_pred_r_rf):.4f}, R²: {r2_score(y_test_r, y_pred_r_rf):.4f}")

    joblib.dump(rf_reg_best, 'data/best_regressor.pkl')
    np.savez_compressed(
        'data/regression_predictions.npz',
        y_test_r=y_test_r,
        y_pred_r_ridge=y_pred_r_ridge,
        y_pred_r_ann=y_pred_r_ann,
        y_pred_r_rf=y_pred_r_rf
    )
    print("Regression checkpoint saved successfully.")
    gc.collect()