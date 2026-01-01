import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import joblib

# 1. Load dataset
data = pd.read_csv("salary_data.csv")

# 2. Convert text columns to numbers
le_job = LabelEncoder()
le_location = LabelEncoder()

data["Job_Title"] = le_job.fit_transform(data["Job_Title"])
data["Location"] = le_location.fit_transform(data["Location"])

# 3. Select input (X) and output (y)
X = data[["Job_Title", "Experience", "Location"]]
y = data["Salary"]

# 4. Split data (training + testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train ML model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Test model accuracy
accuracy = model.score(X_test, y_test)
print("Model Accuracy:", accuracy)

# 7. Save model and encoders
joblib.dump(model, "salary_model.pkl")
joblib.dump(le_job, "job_encoder.pkl")
joblib.dump(le_location, "location_encoder.pkl")

print("Model trained and saved successfully!")
