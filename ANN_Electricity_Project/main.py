# ================================
# 1. IMPORT LIBRARIES
# ================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout

# ================================
# 2. LOAD DATA
# ================================
df = pd.read_csv("Data/electricityConsumptionAndProduction.csv")

print("Data Loaded")
print(df.info())

# ================================
# 3. PREPROCESSING
# ================================
df['DateTime'] = pd.to_datetime(df['DateTime'])

df['Hour'] = df['DateTime'].dt.hour
df['Day'] = df['DateTime'].dt.dayofweek
df['Month'] = df['DateTime'].dt.month

df = df.drop(columns=['DateTime'])

df = df.ffill()

# ================================
# EXTRA GRAPH 1: ENERGY CONTRIBUTION
# ================================
energy_cols = ['Nuclear', 'Wind', 'Hydroelectric', 'Oil and Gas', 'Coal', 'Solar']

energy_sum = df[energy_cols].sum()

plt.figure(figsize=(6,6))
plt.pie(energy_sum, labels=energy_cols, autopct='%1.1f%%')
plt.title("Energy Source Contribution")
plt.savefig("energy_contribution.png")
plt.show(block=False)
plt.pause(2)
plt.close()

# ================================
# EXTRA GRAPH 2: CORRELATION HEATMAP
# ================================
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=False)
plt.title("Feature Correlation Heatmap")
plt.savefig("heatmap.png")
plt.show(block=False)
plt.pause(2)
plt.close()

# ================================
# 4. FEATURES & TARGET
# ================================
X = df.drop(columns=['Consumption'])
y = df['Consumption']

avg_consumption = y.mean()
print("Average Consumption:", avg_consumption)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ================================
# 5. TRAIN TEST SPLIT
# ================================
split = int(len(X_scaled) * 0.8)

X_train = X_scaled[:split]
X_test = X_scaled[split:]

y_train = y[:split]
y_test = y[split:]

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

# ================================
# FUNCTION FOR ACCURACY
# ================================
def calculate_accuracy(mae, avg):
    error_percent = (mae / avg) * 100
    accuracy = 100 - error_percent
    return error_percent, accuracy

# ================================
# 6. MODEL 1 - SIMPLE ANN
# ================================
model1 = Sequential([
    Dense(32, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(1)
])

model1.compile(optimizer='adam', loss='mse', metrics=['mae'])

history1 = model1.fit(X_train, y_train, epochs=30, validation_split=0.2, verbose=1)

pred1 = model1.predict(X_test)

mae1 = mean_absolute_error(y_test, pred1)
rmse1 = np.sqrt(mean_squared_error(y_test, pred1))

err1, acc1 = calculate_accuracy(mae1, avg_consumption)

# ================================
# 7. MODEL 2 - DEEP ANN
# ================================
model2 = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dense(1)
])

model2.compile(optimizer='adam', loss='mse', metrics=['mae'])

history2 = model2.fit(X_train, y_train, epochs=30, validation_split=0.2, verbose=1)

pred2 = model2.predict(X_test)

mae2 = mean_absolute_error(y_test, pred2)
rmse2 = np.sqrt(mean_squared_error(y_test, pred2))

err2, acc2 = calculate_accuracy(mae2, avg_consumption)

# ================================
# 8. MODEL 3 - LSTM
# ================================
X_train_lstm = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
X_test_lstm = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

model3 = Sequential([
    LSTM(50, activation='relu', input_shape=(1, X_train.shape[1])),
    Dense(1)
])

model3.compile(optimizer='adam', loss='mse', metrics=['mae'])

history3 = model3.fit(X_train_lstm, y_train, epochs=20, validation_split=0.2, verbose=1)

pred3 = model3.predict(X_test_lstm)

mae3 = mean_absolute_error(y_test, pred3)
rmse3 = np.sqrt(mean_squared_error(y_test, pred3))

err3, acc3 = calculate_accuracy(mae3, avg_consumption)

# ================================
# 9. FINAL COMPARISON
# ================================
print("\nFinal Comparison:")
print(f"ANN → MAE: {mae1:.2f}, RMSE: {rmse1:.2f}, Accuracy: {acc1:.2f}%")
print(f"Deep ANN → MAE: {mae2:.2f}, RMSE: {rmse2:.2f}, Accuracy: {acc2:.2f}%")
print(f"LSTM → MAE: {mae3:.2f}, RMSE: {rmse3:.2f}, Accuracy: {acc3:.2f}%")

# ================================
# 10. VISUALIZATION
# ================================
def show_and_save(name):
    plt.savefig(name)
    plt.show(block=False)
    plt.pause(2)
    plt.close()

# Actual vs Predicted
plt.figure(figsize=(12,6))
plt.plot(y_test.values[:200], label='Actual')
plt.plot(pred3[:200], label='Predicted (LSTM)')
plt.title("Actual vs Predicted Electricity Consumption")
plt.legend()
show_and_save("actual_vs_predicted.png")

# Loss Curve
plt.figure(figsize=(10,5))
plt.plot(history3.history['loss'], label='Train Loss')
plt.plot(history3.history['val_loss'], label='Validation Loss')
plt.title("Loss Curve")
plt.legend()
show_and_save("loss_curve.png")

# Model Comparison
models = ['ANN', 'Deep ANN', 'LSTM']
mae_values = [mae1, mae2, mae3]
rmse_values = [rmse1, rmse2, rmse3]

x = np.arange(len(models))

plt.figure(figsize=(10,5))
plt.bar(x - 0.2, mae_values, width=0.4, label='MAE')
plt.bar(x + 0.2, rmse_values, width=0.4, label='RMSE')
plt.xticks(x, models)
plt.title("Model Comparison")
plt.legend()
show_and_save("model_comparison.png")

# Residual Plot
residuals = y_test.values.flatten() - pred3.flatten()

plt.figure(figsize=(10,5))
plt.scatter(pred3.flatten(), residuals, alpha=0.5)
plt.axhline(y=0)
plt.title("Residual Plot")
show_and_save("residual_plot.png")

# Distribution Plot
plt.figure(figsize=(10,5))
plt.hist(y, bins=50)
plt.title("Distribution")
show_and_save("distribution_plot.png")