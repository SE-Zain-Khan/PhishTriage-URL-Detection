"""Deterministic Set 1 features computed from a raw URL string.

The same extractor is used to build training rows and make predictions. It
does not fetch or open the URL. Public suffix parsing uses tldextract's bundled
PSL snapshot with network fetching disabled.
"""

from __future__ import annotations

import ipaddress
import re
from pathlib import Path
from urllib.parse import urlsplit

import tldextract

from .feature_columns import FEATURES

_PERCENT_ESCAPE = re.compile(r"%[0-9a-fA-F]{2}")
_PSL_CACHE = Path(__file__).resolve().parents[2] / "data" / "cache" / "tldextract"
_PSL_EXTRACT = tldextract.TLDExtract(
    suffix_list_urls=(),
    cache_dir=str(_PSL_CACHE),
    include_psl_private_domains=True,
)


def _parse_url(url: str):
    if not isinstance(url, str):
        raise TypeError("URL must be a string.")
    value = url.strip()
    if not value:
        raise ValueError("URL cannot be empty.")

    candidate = value if "://" in value else f"//{value}"
    parsed = urlsplit(candidate)
    hostname = parsed.hostname
    if not hostname:
        raise ValueError(f"Could not extract a hostname from URL: {url!r}")
    return value, parsed, hostname.lower().rstrip(".")


def extract_url_features(url: str) -> dict[str, int | float]:
    """Return 18 URL-only features in the canonical model order.

    Subdomains and public-suffix length come from the Public Suffix List.
    Private suffixes (for example, hosted tenant domains) are treated as
    suffix boundaries too. Character ratios use the trimmed URL length.
    """
    value, parsed, hostname = _parse_url(url)
    length = len(value)

    try:
        ipaddress.ip_address(hostname.strip("[]"))
        is_ip = 1
    except ValueError:
        is_ip = 0

    suffix_info = _PSL_EXTRACT(hostname) if not is_ip else None
    tld_length = len(suffix_info.suffix) if suffix_info else 0
    subdomain_count = (
        len([part for part in suffix_info.subdomain.split(".") if part])
        if suffix_info and suffix_info.subdomain
        else 0
    )

    encoded_octets = _PERCENT_ESCAPE.findall(value)
    host_labels = hostname.split(".")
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
    for example in [
        "https://google.com",
        "https://www.google.com",
        "https://www.example.co.uk",
    ]:
        print(example, extract_url_features(example))
