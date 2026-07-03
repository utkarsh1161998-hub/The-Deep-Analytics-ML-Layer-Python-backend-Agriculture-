import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# 1. Simulate Historical IoT Farm Data
# In production, pull this from PostgreSQL/TimescaleDB using pd.read_sql()
np.random.seed(42)
data_size = 5000

data = {
    'temperature': np.random.uniform(15, 45, data_size),      # °C
    'humidity': np.random.uniform(30, 90, data_size),         # % Air humidity
    'soil_moisture': np.random.uniform(10, 80, data_size),    # % Soil moisture
    'crop_age_days': np.random.randint(1, 120, data_size),    # Crop growth stage
    'water_required_liters': np.zeros(data_size)              # Target Variable
}

df = pd.DataFrame(data)

# Apply a logical target function (Lower moisture + higher temp + older crop = more water)
df['water_required_liters'] = (
    (100 - df['soil_moisture']) * 0.4 + 
    (df['temperature'] * 0.2) + 
    (df['crop_age_days'] * 0.1)
) + np.random.normal(0, 2, data_size) # adding natural variance/noise

# 2. Preprocessing & Feature Selection
X = df[['temperature', 'humidity', 'soil_moisture', 'crop_age_days']]
y = df['water_required_liters']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Deep Predictive Analytics Model
print("Training predictive analytics model...")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Evaluate Model Performance
predictions = model.predict(X_test)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print(f"Model Training Complete.")
print(f"Mean Squared Error: {mse:.4f}")
print(f"R² Analytics Accuracy Score: {r2 * 100:.2f}%")

# 5. Save the analytics model for deployment
joblib.dump(model, 'agri_irrigation_model.pkl')
print("Model saved as 'agri_irrigation_model.pkl'")
