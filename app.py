from flask import Flask, jsonify, render_template, request

from assistant import ModelUnavailableError, generate_answer


app = Flask(__name__)


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/ask")
def ask():
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    try:
        answer = generate_answer(question)
    except ModelUnavailableError as error:
        return jsonify({"error": str(error)}), 503

    return jsonify({"answer": answer})


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    from waitress import serve

    serve(app, host="0.0.0.0", port=5000)
