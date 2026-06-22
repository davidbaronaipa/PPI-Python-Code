import pandas as pd
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
import numpy as np

# Load data
data = pd.read_csv('your_data.csv')

# Preprocessing and variable selection
y = data['target']  # replace with your target column

# Set the parameters for bootstrap_variable_select function
bootstrap_sample_fraction = 0.5  # specify the bootstrap sample fraction
bootstrap_reps = 100  # specify the number of bootstrap repetitions
alpha = 0.5  # specify the alpha value for ElasticNet
weight = None  # specify the weights (if any)
penalty_vector = None  # specify the penalty vector (if any)
numb_questions = 20  # specify the number of questions to select

# Call the bootstrap_variable_select function
selected_columns = bootstrap_variable_select(data, bootstrap_sample_fraction, bootstrap_reps, y, 
                                             numb_questions, alpha, weight, penalty_vector)

X = data[selected_columns]

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Define the grid of alphas to explore
alphas = np.logspace(-4, 4, 9)

# Train Elastic Net model
model = ElasticNetCV(alphas=alphas, cv=10)
model.fit(X_train, y_train)

# Get the coefficients and the best alpha
coef = model.coef_
best_alpha = model.alpha_

# Predict on the test set
y_pred = model.predict(X_test)

# Compute the error
error = mean_squared_error(y_test, y_pred)

# Print results
print("Best alpha: ", best_alpha)
print("Coefficients: ", coef)
print("Test error: ", error)
