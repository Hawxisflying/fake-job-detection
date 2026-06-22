from flask import Flask, render_template, request
import joblib
import re
import webbrowser
import threading
import numpy as np

app = Flask(__name__)

# Load model
model = joblib.load('fakejob_logreg_model.joblib')
vectorizer = joblib.load('tfidf_vectorizer.joblib')
metrics = joblib.load('model_metrics.joblib')

def clean_text(s):
    s = s.lower()
    s = re.sub(r'https?://\S+|www\.\S+', ' ', s)
    s = re.sub(r'[^a-z0-9\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    text = request.form['jobdesc']

    cleaned = clean_text(text)

    X = vectorizer.transform([cleaned])

    prob = model.predict_proba(X)[0,1]

    label = "FAKE JOB POSTING ❌" if prob > 0.5 else "REAL JOB POSTING ✅"

    # Extract keywords
    feature_names = vectorizer.get_feature_names_out()

    row = X.toarray()[0]

    top_indices = np.argsort(row)[-10:][::-1]

    keywords = [feature_names[i] for i in top_indices if row[i] > 0]

    # Example metrics
    accuracy = round(metrics["accuracy"] * 100, 2)
    precision = round(metrics["precision"], 2)
    recall = round(metrics["recall"], 2)
    f1 = round(metrics["f1"], 2)

    return render_template(
        'index.html',
        prediction=label,
        prob=round(prob*100,2),
        keywords=keywords,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1
    )


def open_browser():
    webbrowser.open_new("http://127.0.0.1:5000")


if __name__ == '__main__':
    threading.Timer(1, open_browser).start()
    app.run(debug=True)