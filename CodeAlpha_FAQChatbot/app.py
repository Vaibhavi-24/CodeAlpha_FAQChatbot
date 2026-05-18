from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

faq_questions = [
    "What is AI?",
    "What is machine learning?",
    "What is Python?",
    "Who developed Python?",
    "What is Flask?",
    "What is deep learning?",
    "What is NLP?",
    "What is data science?"
]

faq_answers = [
    "AI stands for Artificial Intelligence.",
    "Machine learning is a branch of AI where machines learn from data.",
    "Python is a popular programming language.",
    "Python was developed by Guido van Rossum.",
    "Flask is a lightweight Python web framework.",
    "Deep learning is a subset of machine learning using neural networks.",
    "NLP stands for Natural Language Processing.",
    "Data science is the study of extracting insights from data."
]

vectorizer = TfidfVectorizer()

question_vectors = vectorizer.fit_transform(faq_questions)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():

    user_message = request.json["message"]

    user_vector = vectorizer.transform([user_message])

    similarity = cosine_similarity(
        user_vector,
        question_vectors
    )

    index = similarity.argmax()

    answer = faq_answers[index]

    return jsonify({
        "response": answer
    })

if __name__ == "__main__":
    app.run(debug=True)