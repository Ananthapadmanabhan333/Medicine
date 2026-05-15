# 1. Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 2. Data Loading
try:
    df = pd.read_csv('drug_response.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: Dataset file not found. Make sure 'drug_response.csv' is in the same folder.")
    exit()

# Display initial data to understand its structure
print("\nFirst 5 rows of the dataset:")
print(df.head())

# 3. Preprocessing and Feature Engineering
# Adjust these column names to match your dataset
target_column = 'Drug_Response'  # e.g., 'Effective', 'Ineffective'
categorical_features = ['Gene', 'Mutation_Type', 'Drug']
numerical_features = ['Age'] # Assuming your dataset has an age column

# Create a preprocessor to handle different types of features
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# Define features (X) and target (y)
X = df.drop(columns=[target_column])
y = df[target_column]

# 4. Model Training and Evaluation
# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Apply preprocessing to the data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Initialize and train the XGBoost model
model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
model.fit(X_train_processed, y_train)

# Make predictions on the testing data
y_pred = model.predict(X_test_processed)

# Evaluate the model's performance
print("\n--- Model Evaluation ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Display the Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))