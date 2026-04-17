"""Flask web application for phishing URL detection."""

from __future__ import annotations

from flask import Flask, render_template, request

from model import analyze_adversarial_attack, load_model


app = Flask(__name__)


# Train or load the model once when the app starts.
load_model()


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    adversarial_result = None
    error = None
    url_value = ""

    if request.method == "POST":
        url_value = request.form.get("url", "").strip()

        if not url_value:
            error = "Please enter a URL to analyze."
        else:
            adversarial_result = analyze_adversarial_attack(url_value)
            result = adversarial_result["original"]

    return render_template(
        "index.html",
        result=result,
        adversarial_result=adversarial_result,
        error=error,
        url_value=url_value,
    )


if __name__ == "__main__":
    app.run(debug=True)
