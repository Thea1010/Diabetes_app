import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load the dataset
data = "Diabetes_cleaned_data.csv"
df = pd.read_csv(data)

# Drop index column if present
df = df.drop(columns=["Unnamed: 0"], errors="ignore")

# Split the dataset into X and y
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Train the model
model = RandomForestClassifier()
model.fit(X, y)

# Save the model
joblib.dump(model, 'diabetes_app_n.pkl')
print("The model is saved successfully")
