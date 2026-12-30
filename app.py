from flask import Flask, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# 1. Training data (Sample HR & IT intents)
TRAINING_DATA = [
    ("how many leave days do I have", "leave_balance"),
    ("apply for sick leave tomorrow", "leave_balance"),
    ("check my remaining paid leaves", "leave_balance"),
    ("my laptop is not turning on", "it_ticket"),
    ("vpn connection failed error", "it_ticket"),
    ("reset my office email password", "it_ticket"),
]

# 2. Vectorize text with TF-IDF and train Logistic Regression
texts = [item[0] for item in TRAINING_DATA]
labels = [item[1] for item in TRAINING_DATA]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)
model = LogisticRegression()
model.fit(X, labels)

# 3. Mock HR & IT responses + fallback threshold
RESPONSES = {
    "leave_balance": "HR API: You have 12 paid leaves remaining.",
    "it_ticket": "IT API: Support ticket #402 created. Technician assigned.",
}

def get_bot_reply(user_message: str) -> dict:
    vec = vectorizer.transform([user_message.lower()])
    probs = model.predict_proba(vec)[0]
    max_prob = max(probs)
    intent = model.classes_[probs.argmax()]

    # Fallback if no known words matched OR confidence is below 0.55
    if vec.nnz == 0 or max_prob < 0.55:
        return {
            "intent": "fallback",
            "confidence": round(float(max_prob), 2),
            "reply": "I am not sure about that. Connecting you to a human agent.",
        }

    return {
        "intent": intent,
        "confidence": round(float(max_prob), 2),
        "reply": RESPONSES[intent],
    }

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    message = data.get("message", "").strip()
    if not message:
        return jsonify({"error": "Message cannot be empty"}), 400
    return jsonify(get_bot_reply(message)), 200

if __name__ == "__main__":
    app.run(debug=True)

