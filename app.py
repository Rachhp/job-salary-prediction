from flask import Flask, request, render_template
import joblib
import pyodbc

app = Flask(__name__)

# Load model and encoders
model = joblib.load("salary_model.pkl")
le_job = joblib.load("job_encoder.pkl")
le_location = joblib.load("location_encoder.pkl")

# MSSQL info
server = "DESKTOP-NC781ST\SQLEXPRESS"
database = "Test"

def save_prediction_mssql(job_title, experience, location, predicted_salary):
    conn = pyodbc.connect(
        f"Driver={{SQL Server}};Server={server};Database={database};Trusted_Connection=yes;"
    )
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO Predictions (Job_Title, Experience, Location, Predicted_Salary)
        VALUES (?, ?, ?, ?)
    """, (job_title, experience, location, predicted_salary))
    conn.commit()
    conn.close()

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    job_title = None
    experience = None
    location = None
    if request.method == "POST":
        job_title = request.form["job_title"]
        experience = int(request.form["experience"])
        location = request.form["location"]

        job_encoded = le_job.transform([job_title])[0]
        location_encoded = le_location.transform([location])[0]

        prediction = model.predict([[job_encoded, experience, location_encoded]])[0]

        save_prediction_mssql(job_title, experience, location, prediction)

    return render_template("index.html", prediction=prediction, job_title=job_title,
                           experience=experience, location=location)

if __name__ == "__main__":
    app.run(debug=True)
