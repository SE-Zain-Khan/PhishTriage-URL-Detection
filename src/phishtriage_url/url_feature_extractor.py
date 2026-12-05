"""Deterministic Set 1 features computed from a raw URL string.

These explicit definitions are shared by raw-URL training and inference.
They intentionally do not fetch or open the website.
"""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlsplit

from .feature_columns import FEATURES

_PERCENT_ESCAPE = re.compile(r"%[0-9a-fA-F]{2}")


def _parse_url(url: str):
    if not isinstance(url, str):
        raise TypeError("URL must be a string.")
    value = url.strip()
    if not value:
        raise ValueError("URL cannot be empty.")

    # Accept both complete URLs and host/path values without a scheme.
    candidate = value if "://" in value else f"//{value}"
    parsed = urlsplit(candidate)
    hostname = parsed.hostname
    if not hostname:
        raise ValueError(f"Could not extract a hostname from URL: {url!r}")
    return value, parsed, hostname.lower().rstrip(".")


def extract_url_features(url: str) -> dict[str, int | float]:
    """Return the 18 Set 1 features in canonical model order.

    Feature definitions:
    - URL/domain lengths count Python Unicode characters.
    - TLD is the final hostname label; subdomain count is labels before the
      final two hostname labels (matching the project's documented rule).
    - Obfuscated characters are valid percent-encoded octets (%HH); the
      obfuscation flag also detects @ and xn-- host labels.
    - Character ratios use the full trimmed URL length as denominator.
    - Other special characters are non-alphanumeric URL characters except
      the separately counted '=', '?' and '&'.
    """
    value, parsed, hostname = _parse_url(url)
    length = len(value)
    if length == 0:
        raise ValueError("URL cannot be empty.")

    try:
        ipaddress.ip_address(hostname.strip("[]"))
        is_ip = 1
    except ValueError:
        is_ip = 0

    host_labels = hostname.split(".") if hostname else []
    tld_length = len(host_labels[-1]) if len(host_labels) >= 2 and not is_ip else 0
    subdomain_count = max(0, len(host_labels) - 2) if not is_ip else 0

    encoded_octets = _PERCENT_ESCAPE.findall(value)
    has_punycode = any(label.startswith("xn--") for label in host_labels)
    has_obfuscation = int(bool(encoded_octets) or "@" in value or has_punycode)

    letters = sum(character.isalpha() for character in value)
    digits = sum(character.isdigit() for character in value)
    equals_count = value.count("=")
    qmark_count = value.count("?")
    ampersand_count = value.count("&")
    total_special = sum(not character.isalnum() for character in value)
    other_special = sum(
        not character.isalnum() and character not in "=?&"
        for character in value
    )
    obfuscated_count = len(encoded_octets)

    features = {
        "URLLength": length,
        "DomainLength": len(hostname),
        "IsDomainIP": is_ip,
        "TLDLength": tld_length,
        "NoOfSubDomain": subdomain_count,
        "HasObfuscation": has_obfuscation,
        "NoOfObfuscatedChar": obfuscated_count,
        "ObfuscationRatio": obfuscated_count / length,
        "NoOfLettersInURL": letters,
        "LetterRatioInURL": letters / length,
        "NoOfDegitsInURL": digits,
        "DegitRatioInURL": digits / length,
        "NoOfEqualsInURL": equals_count,
        "NoOfQMarkInURL": qmark_count,
        "NoOfAmpersandInURL": ampersand_count,
        "NoOfOtherSpecialCharsInURL": other_special,
        "SpacialCharRatioInURL": total_special / length,
        "IsHTTPS": int(parsed.scheme.lower() == "https"),
    }
    if list(features) != FEATURES:
        raise AssertionError("Extractor feature order differs from model schema.")
    return features


if __name__ == "__main__":
    demo = "https://secure-login.example.com/account?id=123"
    print(extract_url_features(demo))
