"""Train, save, load, and use the phishing detection model."""

from __future__ import annotations

import csv
import math
import pickle
import random
from pathlib import Path
from urllib.parse import urlparse

from feature_extractor import FEATURE_ORDER, extract_features, features_to_vector


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.csv"
MODEL_PATH = BASE_DIR / "phishing_model.pkl"


def load_dataset(dataset_path: Path = DATASET_PATH) -> list[dict]:
    """Load training rows from the CSV file."""
    rows = []
    with open(dataset_path, "r", newline="", encoding="utf-8") as dataset_file:
        reader = csv.DictReader(dataset_file)
        for row in reader:
            rows.append({"url": row["url"], "label": int(row["label"])})
    return rows


def build_training_rows(dataset_path: Path = DATASET_PATH) -> list[dict]:
    """Convert each dataset URL into numeric features plus its label."""
    dataset = load_dataset(dataset_path)
    training_rows = []
    for row in dataset:
        training_rows.append(
            {
                "features": features_to_vector(extract_features(row["url"])),
                "label": row["label"],
            }
        )
    return training_rows


def train_test_split(rows: list[dict], test_ratio: float = 0.25, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Shuffle the rows and split them into training and test sets."""
    shuffled_rows = rows[:]
    random.Random(seed).shuffle(shuffled_rows)
    split_index = max(1, int(len(shuffled_rows) * (1 - test_ratio)))
    return shuffled_rows[:split_index], shuffled_rows[split_index:]


def sigmoid(value: float) -> float:
    """Standard sigmoid function used by logistic regression."""
    if value < -700:
        return 0.0
    if value > 700:
        return 1.0
    return 1 / (1 + math.exp(-value))


def dot_product(values_a: list[float], values_b: list[float]) -> float:
    """Multiply and sum two equal-length vectors."""
    return sum(left * right for left, right in zip(values_a, values_b))


def scale_features(feature_rows: list[list[float]]) -> tuple[list[list[float]], list[float], list[float]]:
    """Scale features so gradient descent learns more reliably."""
    column_count = len(feature_rows[0])
    means = []
    stds = []

    for column_index in range(column_count):
        column_values = [row[column_index] for row in feature_rows]
        mean_value = sum(column_values) / len(column_values)
        variance = sum((value - mean_value) ** 2 for value in column_values) / len(column_values)
        std_value = math.sqrt(variance) or 1.0
        means.append(mean_value)
        stds.append(std_value)

    scaled_rows = []
    for row in feature_rows:
        scaled_rows.append(
            [(value - means[index]) / stds[index] for index, value in enumerate(row)]
        )

    return scaled_rows, means, stds


def apply_scaling(feature_row: list[float], means: list[float], stds: list[float]) -> list[float]:
    """Apply saved scaling values to a single feature vector."""
    return [
        (value - means[index]) / stds[index]
        for index, value in enumerate(feature_row)
    ]


def fit_logistic_regression(
    feature_rows: list[list[float]],
    labels: list[int],
    learning_rate: float = 0.08,
    epochs: int = 2500,
) -> dict:
    """Train logistic regression using simple gradient descent."""
    weights = [0.0] * len(feature_rows[0])
    bias = 0.0
    sample_count = len(feature_rows)

    for _ in range(epochs):
        weight_gradients = [0.0] * len(weights)
        bias_gradient = 0.0

        for row, label in zip(feature_rows, labels):
            prediction = sigmoid(dot_product(weights, row) + bias)
            error = prediction - label

            for index, value in enumerate(row):
                weight_gradients[index] += error * value
            bias_gradient += error

        for index in range(len(weights)):
            weights[index] -= learning_rate * (weight_gradients[index] / sample_count)
        bias -= learning_rate * (bias_gradient / sample_count)

    return {"weights": weights, "bias": bias}


def predict_probability(model: dict, feature_row: list[float]) -> float:
    """Return the phishing probability for one scaled feature vector."""
    return sigmoid(dot_product(model["weights"], feature_row) + model["bias"])


def calculate_accuracy(model: dict, test_rows: list[dict], means: list[float], stds: list[float]) -> float:
    """Measure how often the model predicts the correct class."""
    if not test_rows:
        return 0.0

    correct_predictions = 0
    for row in test_rows:
        scaled_features = apply_scaling(row["features"], means, stds)
        prediction = 1 if predict_probability(model, scaled_features) >= 0.5 else 0
        if prediction == row["label"]:
            correct_predictions += 1

    return correct_predictions / len(test_rows)


def train_model(dataset_path: Path = DATASET_PATH, model_path: Path = MODEL_PATH) -> dict:
    """Train a simple logistic regression classifier and save it to disk."""
    training_rows = build_training_rows(dataset_path)
    train_rows, test_rows = train_test_split(training_rows)

    train_features = [row["features"] for row in train_rows]
    train_labels = [row["label"] for row in train_rows]

    scaled_train_features, means, stds = scale_features(train_features)
    model = fit_logistic_regression(scaled_train_features, train_labels)
    accuracy = calculate_accuracy(model, test_rows, means, stds)

    model_bundle = {
        "model": model,
        "feature_order": FEATURE_ORDER,
        "accuracy": accuracy,
        "means": means,
        "stds": stds,
    }

    with open(model_path, "wb") as model_file:
        pickle.dump(model_bundle, model_file)

    return model_bundle


def load_model(model_path: Path = MODEL_PATH) -> dict:
    """Load the model if it exists, otherwise train a new one."""
    if not model_path.exists():
        return train_model()

    with open(model_path, "rb") as model_file:
        return pickle.load(model_file)


def classify_probability(phishing_probability: float) -> tuple[str, str]:
    """Map probability to a user-friendly label and UI color."""
    if phishing_probability < 0.35:
        return "Safe", "green"
    if phishing_probability < 0.65:
        return "Suspicious", "yellow"
    return "Phishing", "red"


def build_explanations(features: dict[str, float], phishing_probability: float) -> list[str]:
    """Turn extracted features into simple human-readable reasons."""
    reasons = []

    # Suspicious words are common in fake banking or login pages.
    if features["suspicious_word_count"] > 0:
        reasons.append(
            "URL contains suspicious keywords like login, verify, bank, secure, account, or update."
        )

    # Many phishing links still avoid HTTPS or use plain HTTP.
    if features["uses_https"] == 0:
        reasons.append("URL does not use HTTPS, which makes it less trustworthy.")

    # A large amount of digits can be a warning sign in phishing-style URLs.
    if features["digit_count"] >= 5:
        reasons.append("URL contains many numbers, which may indicate a phishing attempt.")

    # Using an IP address instead of a normal domain is suspicious.
    if features["has_ip_address"] == 1:
        reasons.append("URL uses an IP address instead of a normal domain name.")

    # Very long URLs can be used to hide misleading parts of the address.
    if features["url_length"] >= 45:
        reasons.append("URL is unusually long, which can hide suspicious sections.")

    if features["has_at_symbol"] == 1:
        reasons.append("URL contains an '@' symbol, which is often used to mislead users.")

    if features["hyphen_count"] >= 3:
        reasons.append("URL contains many hyphens, which can make fake domains look legitimate.")

    if features["dot_count"] >= 4:
        reasons.append("URL has many dots or subdomains, which may be used to imitate real websites.")

    # If few warning signs exist and the score is low, explain the safer result too.
    if not reasons and phishing_probability < 0.35:
        reasons.append("URL looks relatively normal based on the extracted features.")
        if features["uses_https"] == 1:
            reasons.append("URL uses HTTPS, which is a positive trust signal.")

    if not reasons:
        reasons.append("URL shows a mixed pattern of normal and suspicious signals.")

    return reasons


def normalize_prediction_result(url: str, phishing_probability: float, model_bundle: dict) -> dict:
    """Build the shared prediction payload used by normal and adversarial analysis."""
    features = extract_features(url)
    label, color = classify_probability(phishing_probability)
    reasons = build_explanations(features, phishing_probability)

    return {
        "url": url,
        "label": label,
        "color": color,
        "confidence": round(phishing_probability * 100, 2),
        "legitimate_probability": round((1 - phishing_probability) * 100, 2),
        "phishing_probability": round(phishing_probability * 100, 2),
        "features": features,
        "reasons": reasons,
        "training_accuracy": round(float(model_bundle.get("accuracy", 0.0)) * 100, 2),
    }


def score_url(url: str, model_bundle: dict | None = None) -> dict:
    """Run one URL through the saved model and return the full result dictionary."""
    model_bundle = model_bundle or load_model()
    model = model_bundle["model"]

    features = extract_features(url)
    vector = features_to_vector(features)
    scaled_vector = apply_scaling(vector, model_bundle["means"], model_bundle["stds"])
    phishing_probability = float(predict_probability(model, scaled_vector))

    return normalize_prediction_result(url, phishing_probability, model_bundle)


def generate_adversarial_variants(url: str) -> list[str]:
    """Create simple URL variations that mimic common evasion tricks."""
    normalized_url = url.strip()
    if not normalized_url.startswith(("http://", "https://")):
        normalized_url = f"http://{normalized_url}"

    parsed = urlparse(normalized_url)
    scheme = parsed.scheme or "http"
    netloc = parsed.netloc
    path = parsed.path or ""

    if not netloc:
        return [normalized_url]

    variants = []

    # Add digits to mimic random-looking phishing URLs.
    variants.append(f"{scheme}://{netloc}123{path}")

    # Add hyphens to make the address look more complex.
    variants.append(f"{scheme}://{netloc.replace('.', '-.', 1)}{path}")

    # Replace common phishing keywords with lookalike text.
    lookalike_url = normalized_url.replace("login", "log1n").replace("verify", "ver1fy")
    variants.append(lookalike_url)

    # Add a subdomain in front of the real-looking hostname.
    variants.append(f"{scheme}://secure.{netloc}{path}")

    # Toggle the scheme to see whether the model leans too hard on HTTPS.
    alternate_scheme = "https" if scheme == "http" else "http"
    variants.append(f"{alternate_scheme}://{netloc}{path}")

    unique_variants = []
    seen = set()
    for variant in variants:
        if variant not in seen and variant != normalized_url:
            unique_variants.append(variant)
            seen.add(variant)

    return unique_variants


def analyze_adversarial_attack(url: str) -> dict:
    """Generate URL variants, score them, and measure how often they fool the model."""
    model_bundle = load_model()
    original_result = score_url(url, model_bundle)
    variants = generate_adversarial_variants(url)

    variant_results = []
    fooled_count = 0

    for variant_url in variants:
        variant_result = score_url(variant_url, model_bundle)

        # A successful evasion means a phishing URL became less risky after modification.
        fooled = (
            original_result["label"] == "Phishing"
            and variant_result["label"] in {"Safe", "Suspicious"}
        )

        if fooled:
            fooled_count += 1

        variant_results.append(
            {
                "url": variant_url,
                "label": variant_result["label"],
                "color": variant_result["color"],
                "confidence": variant_result["confidence"],
                "fooled": fooled,
            }
        )

    attack_success_rate = 0.0
    if variant_results:
        attack_success_rate = round((fooled_count / len(variant_results)) * 100, 2)

    return {
        "original": original_result,
        "variants": variant_results,
        "attack_success_rate": attack_success_rate,
        "fooled_count": fooled_count,
        "variant_count": len(variant_results),
    }


def predict_url(url: str) -> dict:
    """Predict the phishing risk for a single URL."""
    return score_url(url)


if __name__ == "__main__":
    bundle = train_model()
    print(f"Model trained successfully. Accuracy: {bundle['accuracy'] * 100:.2f}%")
