from flask import Flask, render_template, request, jsonify
import json
import nltk
import string

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK data
nltk.download('punkt')
nltk.download('stopwords')

app = Flask(__name__)

# Load FAQ data
with open("faq_data.json", "r") as file:
    faq_data = json.load(file)

questions = [item["question"] for item in faq_data]
answers = [item["answer"] for item in faq_data]

# Text preprocessing function
def preprocess(text):
    text = text.lower()

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Tokenize
    words = word_tokenize(text)

    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    words = [word for word in words if word not in stop_words]

    return " ".join(words)

# Preprocess FAQ questions
processed_questions = [preprocess(q) for q in questions]

# TF-IDF Vectorizer
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(processed_questions)

# Home page
@app.route('/')
def home():
    return render_template('index.html')

# Chatbot API
@app.route('/get', methods=['POST'])
def chatbot_response():
    user_message = request.form['msg']

    # Preprocess user input
    processed_input = preprocess(user_message)

    # Convert to vector
    user_vector = vectorizer.transform([processed_input])

    # Calculate similarity
    similarity = cosine_similarity(user_vector, question_vectors)

    # Get best match
    best_match_index = similarity.argmax()
    best_score = similarity[0][best_match_index]

    # Threshold for matching
    if best_score > 0.2:
        response = answers[best_match_index]
    else:
        response = "Sorry, I could not understand your question."

    return jsonify(response)

if __name__ == '__main__':
    app.run(debug=True)