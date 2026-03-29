from flask import Flask, request, jsonify, render_template
import pdfplumber
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

nlp = spacy.load("en_core_web_sm")

# Skills database
SKILLS_DB = [
    "python","java","c++","machine learning","deep learning",
    "sql","tensorflow","keras","html","css","javascript",
    "react","node","mongodb","data analysis","pandas","numpy"
]

# Dummy ML training data
texts = [
    "python machine learning tensorflow",
    "html css javascript react",
    "sql data analysis pandas",
]
labels = ["AI/ML Engineer","Frontend Developer","Data Analyst"]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

model = LogisticRegression()
model.fit(X, labels)


def extract_text(file):
    with pdfplumber.open(file) as pdf:
        text = ""
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text.lower()


def extract_skills(text):
    doc = nlp(text)
    found_skills = []
    for token in doc:
        if token.text in SKILLS_DB:
            found_skills.append(token.text)
    return list(set(found_skills))


def predict_role(text):
    vec = vectorizer.transform([text])
    return model.predict(vec)[0]


def calculate_score(skills):
    score = len(skills) * 10
    return min(score, 100)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    file = request.files["resume"]
    text = extract_text(file)

    skills = extract_skills(text)
    role = predict_role(text)
    score = calculate_score(skills)

    return jsonify({
        "skills": skills,
        "suggested_role": role,
        "resume_score": score
    })


if __name__ == "__main__":
    app.run(debug=True)