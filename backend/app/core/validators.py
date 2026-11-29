"""Input validation utilities for API request sanitization."""

from __future__ import annotations

import re
import html
from typing import Optional


def sanitize_text(text: str, max_length: int = 5000) -> str:
    """
    Sanitize user-provided text input.
    - Strip leading/trailing whitespace
    - Escape HTML entities to prevent XSS
    - Truncate to max_length
    - Remove null bytes
    """
    if not text:
        return ""
    text = text.strip()
    text = text.replace("\x00", "")
    text = html.escape(text, quote=True)
    return text[:max_length]


def validate_email(email: str) -> tuple[bool, str]:
    """Validate email format. Returns (is_valid, error_message)."""
    if not email or len(email) > 320:
        return False, "Invalid email address"
    pattern = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
    if not re.match(pattern, email):
        return False, "Invalid email format"
    return True, ""


def validate_session_message(message: str) -> tuple[bool, str]:
    """
    Validate a chat message before processing.
    Returns (is_valid, error_message).
    """
    if not message or not message.strip():
        return False, "Message cannot be empty"
    if len(message) > 10000:
        return False, "Message exceeds maximum length (10,000 characters)"
    # Check for excessive repetition (spam detection)
    words = message.split()
    if len(words) > 5:
        unique_ratio = len(set(words)) / len(words)
        if unique_ratio < 0.1:
            return False, "Message appears to be spam"
    return True, ""


def validate_mood_score(score: Optional[int]) -> tuple[bool, str]:
    """Validate a mood/stress score is within valid range (0-100)."""
    if score is None:
        return True, ""
    if not isinstance(score, int) or score < 0 or score > 100:
        return False, "Score must be an integer between 0 and 100"
    return True, ""


def sanitize_filename(filename: str) -> str:
    """Sanitize a filename to prevent path traversal attacks."""
    filename = filename.replace("..", "").replace("/", "").replace("\\", "")
    filename = re.sub(r'[<>:"|?*]', "", filename)
    return filename[:255] if filename else "unnamed"
