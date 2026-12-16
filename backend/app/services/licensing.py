"""Strict commercial-use license allow-list and normalization guard."""

from __future__ import annotations

import re
from typing import Optional

_DENY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bby[-_\s]?nc(?:[-_\s]?(?:sa|nd))?\b", re.IGNORECASE),
    re.compile(r"(?:^|[^a-z])nc(?:[^a-z]|$)", re.IGNORECASE),
    re.compile(r"non[-_\s]?commercial", re.IGNORECASE),
    re.compile(r"\bby[-_\s]?nd\b", re.IGNORECASE),
    re.compile(r"\bno[-_\s]?deriv(?:ative)?s?\b", re.IGNORECASE),
    re.compile(r"\bfair[-_\s]?use\b", re.IGNORECASE),
    re.compile(r"all\s+rights\s+reserved", re.IGNORECASE),
    re.compile(r"\bcopyright(?:ed)?\b", re.IGNORECASE),
    re.compile(r"\brestricted\b", re.IGNORECASE),
    re.compile(r"\beditorial\b", re.IGNORECASE),
    re.compile(r"\bunknown\b", re.IGNORECASE),
    re.compile(r"\bsampling\b", re.IGNORECASE),
    re.compile(r"/licenses/by-n[cd]/", re.IGNORECASE),
    re.compile(r"rightsstatements\.org/vocab/(?:inc|noc-nc|cne|und)", re.IGNORECASE),
)

_CC_BY_SA_RE = re.compile(
    r"(?:\bcc[\s_-]*by[\s_-]*sa|\bby[-_\s]*sa|/licenses/by-sa)(?:[\s/_-]*([0-9]+\.[0-9]+))?",
    re.IGNORECASE,
)
_CC_BY_RE = re.compile(
    r"(?:\bcc[\s_-]*by|\bby|/licenses/by)(?:[\s/_-]*([0-9]+\.[0-9]+))?(?!\s*[-_/]?\s*n[cd])",
    re.IGNORECASE,
)
_CC0_RE = re.compile(
    r"(?:\bcc[\s_-]*0\b|creativecommons\.org/publicdomain/zero)",
    re.IGNORECASE,
)
_PD_RE = re.compile(
    r"(?:\bpublic\s+domain\b|\bpdm\b|\bpd(?:-[a-z0-9]+)*\b|no\s+known\s+copyright\s+restrictions|creativecommons\.org/publicdomain/mark)",
    re.IGNORECASE,
)


def normalize_commercial_license(
    raw_license: Optional[str],
    *,
    license_url: Optional[str] = None,
    non_free: bool = False,
) -> Optional[str]:
    """Validate and normalize a media asset license against the strict commercial allow-list.

    Returns a canonical license string (e.g. 'CC0 1.0', 'Public Domain', 'CC-BY 4.0',
    'CC-BY-SA 4.0', 'Pexels License', 'Pixabay Content License') or None if rejected.
    """
    if non_free:
        return None

    parts = [part.strip() for part in (raw_license, license_url) if part and part.strip()]
    if not parts:
        return None

    combined = " ".join(parts)

    # Deny-first guard against NC, ND, fair use, copyright, editorial, or unknown terms.
    for pattern in _DENY_PATTERNS:
        if pattern.search(combined):
            return None

    lowered = combined.lower()
    if "coverr" in lowered:
        return "Coverr License"
    if "pexels" in lowered:
        return "Pexels License"
    if "pixabay" in lowered:
        return "Pixabay Content License"
    if "unsplash" in lowered:
        return "Unsplash License"

    if _CC0_RE.search(combined):
        return "CC0 1.0"

    if _PD_RE.search(combined):
        if "nasa" in lowered:
            return "Public Domain (NASA)"
        return "Public Domain"

    sa_match = _CC_BY_SA_RE.search(combined)
    if sa_match:
        version = sa_match.group(1)
        return f"CC-BY-SA {version}" if version else "CC-BY-SA"

    by_match = _CC_BY_RE.search(combined)
    if by_match:
        version = by_match.group(1)
        return f"CC-BY {version}" if version else "CC-BY"

    return None


def is_commercial_safe_license(
    raw_license: Optional[str],
    *,
    license_url: Optional[str] = None,
    non_free: bool = False,
) -> bool:
    """Return True only when the license passes the strict commercial-use allow-list."""
    return (
        normalize_commercial_license(
            raw_license,
            license_url=license_url,
            non_free=non_free,
        )
        is not None
    )
