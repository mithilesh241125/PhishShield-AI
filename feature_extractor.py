"""Utility functions for extracting URL-based phishing features."""

from __future__ import annotations

import re
from urllib.parse import urlparse


SUSPICIOUS_WORDS = ("login", "verify", "bank", "secure", "account", "update")


def normalize_url(url: str) -> str:
    """Ensure the URL has a scheme so parsing works more reliably."""
    cleaned = (url or "").strip()
    if cleaned and not cleaned.startswith(("http://", "https://")):
        cleaned = f"http://{cleaned}"
    return cleaned


def extract_features(url: str) -> dict[str, float]:
    """Return a small beginner-friendly feature set for one URL."""
    normalized_url = normalize_url(url)
    parsed = urlparse(normalized_url)
    lower_url = normalized_url.lower()
    hostname = parsed.netloc.lower()

    suspicious_word_count = sum(1 for word in SUSPICIOUS_WORDS if word in lower_url)
    digit_count = sum(character.isdigit() for character in normalized_url)
    hyphen_count = normalized_url.count("-")
    dot_count = hostname.count(".")

    # A simple regex to spot raw IP-based hostnames like 192.168.1.1
    has_ip_address = 1 if re.search(r"^\d{1,3}(\.\d{1,3}){3}$", hostname) else 0

    return {
        "url_length": len(normalized_url),
        "has_at_symbol": 1 if "@" in normalized_url else 0,
        "dot_count": dot_count,
        "uses_https": 1 if parsed.scheme == "https" else 0,
        "suspicious_word_count": suspicious_word_count,
        "digit_count": digit_count,
        "hyphen_count": hyphen_count,
        "has_ip_address": has_ip_address,
    }


FEATURE_ORDER = [
    "url_length",
    "has_at_symbol",
    "dot_count",
    "uses_https",
    "suspicious_word_count",
    "digit_count",
    "hyphen_count",
    "has_ip_address",
]


def features_to_vector(features: dict[str, float]) -> list[float]:
    """Convert a feature dictionary into the exact order expected by the model."""
    return [features[name] for name in FEATURE_ORDER]
