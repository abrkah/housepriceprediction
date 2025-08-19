import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

# Step 1: Load the dataset
data = pd.read_csv('../data/house_prices.csv')

# Step 2: Handle missing values (impute with median for numerical features)
data['size'] = data['size'].fillna(data['size'].median())
data['bedrooms'] = data['bedrooms'].fillna(data['bedrooms'].median())
data['bathrooms'] = data['bathrooms'].fillna(data['bathrooms'].median())
data['year_built'] = data['year_built'].fillna(data['year_built'].median())

# Step 3: Feature engineering (excluding 'city' since it doesn't exist)
X = data[['size', 'bedrooms', 'bathrooms', 'year_built']]  # Features (No 'city')
y = data['price']  # Target variable

# Step 4: Split dataset into train and test sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Preprocessing pipeline (Only scaling numerical features)
numeric_features = ['size', 'bedrooms', 'bathrooms', 'year_built']
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())  # Standard scaling
])

# Combine preprocessing steps (since no categorical features like 'city')
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features)
    ]
)

# Step 6: Define the model pipeline with a RandomForestRegressor
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(random_state=42))  # Random Forest model
])

# Step 7: Hyperparameter tuning using GridSearchCV
param_grid = {
    'regressor__n_estimators': [50, 100, 200],  # Number of trees
    'regressor__max_depth': [None, 10, 20],  # Depth of each tree
    'regressor__min_samples_split': [2, 5, 10]  # Minimum samples required to split an internal node
}

# Initialize GridSearchCV with cross-validation
grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='neg_mean_absolute_error', n_jobs=-1)

# Fit the model using GridSearchCV
grid_search.fit(X_train, y_train)

# Step 8: Output best hyperparameters
print("Best Hyperparameters:", grid_search.best_params_)

# Step 9: Evaluate the model on the test set
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

# Step 10: Model evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)

# Step 11: Visualize the results (Optional)
# Plot actual vs predicted prices
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, color='blue', edgecolor='black', alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', linewidth=2)
plt.title('Actual vs Predicted Prices')
plt.xlabel('Actual Prices')
plt.ylabel('Predicted Prices')
plt.show()

# Step 12: Save the model for future use
import joblib
joblib.dump(best_model, 'house_price_model.pkl')

print("Model saved as 'house_price_model.pkl'")
