import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knn.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Text shown to the user -> number the model was trained on.
# Assumes alphabetical label encoding. Change here if your notebook differs.
CHOICES = {
    "Education": ("Education", {"Bachelors": 0, "Masters": 1, "PHD": 2}),
    "City": ("City", {"Bangalore": 0, "New Delhi": 1, "Pune": 2}),
    "PaymentTier": ("Payment tier", {"Tier 1": 1, "Tier 2": 2, "Tier 3": 3}),
    "Gender": ("Gender", {"Female": 0, "Male": 1}),
    "EverBenched": ("Ever benched", {"No": 0, "Yes": 1}),
}
# name: (label, min, max, default) taken from the training data range
NUMBERS = {
    "JoiningYear": ("Joining year", 2012, 2018, 2015),
    "Age": ("Age", 22, 41, 28),
    "ExperienceInCurrentDomain": ("Experience in current domain (years)", 0, 7, 2),
}

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Employee Retention Predictor</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Segoe UI", system-ui, sans-serif; color: #1e1b4b;
    background: linear-gradient(135deg, #312e81, #6d28d9 55%, #db2777);
    min-height: 100vh; padding: 32px 16px;
  }
  .card {
    max-width: 760px; margin: auto; background: #fff; border-radius: 20px;
    overflow: hidden; box-shadow: 0 25px 60px rgba(0,0,0,.35);
  }
  header { background: #1e1b4b; color: #fff; padding: 28px 32px; }
  header h1 { font-size: 1.7rem; }
  header p { color: #c4b5fd; margin-top: 6px; }
  form { padding: 28px 32px; display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  label { display: block; font-weight: 600; font-size: .9rem; margin-bottom: 6px; }
  select, input {
    width: 100%; padding: 12px; font-size: 1rem; color: #1e1b4b;
    border: 2px solid #e5e7eb; border-radius: 10px; background: #f9fafb;
  }
  select:focus, input:focus { outline: none; border-color: #7c3aed; background: #fff; }
  button {
    grid-column: 1 / -1; padding: 15px; border: 0; border-radius: 12px; cursor: pointer;
    font-size: 1.05rem; font-weight: 700; color: #fff;
    background: linear-gradient(90deg, #7c3aed, #db2777);
  }
  button:hover { filter: brightness(1.1); }
  .result { margin: 28px 32px 0; padding: 20px; border-radius: 14px; border-left: 6px solid; }
  .stay  { background: #ecfdf5; border-color: #10b981; color: #065f46; }
  .leave { background: #fff1f2; border-color: #f43f5e; color: #9f1239; }
  .error { background: #fffbeb; border-color: #f59e0b; color: #92400e; }
  .bar { height: 10px; background: rgba(0,0,0,.08); border-radius: 9px; margin-top: 12px; }
  .bar span { display: block; height: 100%; border-radius: 9px; background: currentColor; }
  @media (max-width: 600px) {
    form { grid-template-columns: 1fr; padding: 22px; }
    header { padding: 22px; }
    .result { margin: 22px 22px 0; }
  }
</style>
</head>
<body>
<main class="card">
  <header>
    <h1>Employee Retention Predictor</h1>
    <p>Enter employee details to predict whether they are likely to leave.</p>
  </header>

  {% if error %}
    <div class="result error">{{ error }}</div>
  {% elif result %}
    <div class="result {{ result.kind }}">
      <h2>{{ result.title }}</h2>
      <p>{{ result.votes }} of {{ result.k }} similar employees in the training data
         {{ "left" if result.kind == "leave" else "stayed" }}.</p>
      <div class="bar"><span style="width: {{ result.percent }}%"></span></div>
    </div>
  {% endif %}

  <form method="post">
    {% for name, (label, options) in choices.items() %}
      <div>
        <label for="{{ name }}">{{ label }}</label>
        <select id="{{ name }}" name="{{ name }}">
          {% for text in options %}
            <option {% if form.get(name) == text %}selected{% endif %}>{{ text }}</option>
          {% endfor %}
        </select>
      </div>
    {% endfor %}
    {% for name, (label, low, high, default) in numbers.items() %}
      <div>
        <label for="{{ name }}">{{ label }}</label>
        <input type="number" id="{{ name }}" name="{{ name }}" required
               min="{{ low }}" max="{{ high }}" value="{{ form.get(name, default) }}">
      </div>
    {% endfor %}
    <button type="submit">Predict</button>
  </form>
</main>
</body>
</html>
"""


def read_input(form):
    """Validate the form and return one row in the model's column order."""
    row = {}
    for name, (label, options) in CHOICES.items():
        value = form.get(name)
        if value not in options:
            raise ValueError(f"Please choose a valid value for {label}.")
        row[name] = options[value]
    for name, (label, low, high, _) in NUMBERS.items():
        try:
            value = int(form.get(name, ""))
        except ValueError:
            raise ValueError(f"{label} must be a whole number.")
        if not low <= value <= high:
            raise ValueError(f"{label} must be between {low} and {high}.")
        row[name] = value
    return pd.DataFrame([row], columns=model.feature_names_in_)


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            data = read_input(request.form)
            prediction = int(model.predict(data)[0])
            proba = model.predict_proba(data)[0]
            share = float(proba[list(model.classes_).index(prediction)])
            result = {
                "kind": "leave" if prediction == 1 else "stay",
                "title": "Likely to leave" if prediction == 1 else "Likely to stay",
                "votes": round(share * model.n_neighbors),
                "k": model.n_neighbors,
                "percent": round(share * 100),
            }
        except ValueError as exc:
            error = str(exc)
    return render_template_string(
        PAGE, choices=CHOICES, numbers=NUMBERS,
        form=request.form, result=result, error=error,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))