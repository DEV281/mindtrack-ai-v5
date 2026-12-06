"""Unit tests for input validation and sanitization."""

from __future__ import annotations

import pytest
from app.core.validators import (
    sanitize_text,
    validate_email,
    validate_session_message,
    validate_mood_score,
    sanitize_filename,
)


class TestSanitizeText:
    """Test text sanitization."""

    def test_strips_whitespace(self):
        assert sanitize_text("  hello  ") == "hello"

    def test_escapes_html(self):
        result = sanitize_text("<script>alert('xss')</script>")
        assert "<script>" not in result
        assert "&lt;script&gt;" in result

    def test_removes_null_bytes(self):
        assert "\x00" not in sanitize_text("hello\x00world")

    def test_truncates_long_text(self):
        long_text = "a" * 10000
        result = sanitize_text(long_text, max_length=100)
        assert len(result) == 100

    def test_empty_string(self):
        assert sanitize_text("") == ""


class TestValidateEmail:
    """Test email validation."""

    def test_valid_email(self):
        valid, _ = validate_email("user@example.com")
        assert valid is True

    def test_invalid_email_no_at(self):
        valid, _ = validate_email("userexample.com")
        assert valid is False

    def test_invalid_email_no_domain(self):
        valid, _ = validate_email("user@")
        assert valid is False

    def test_empty_email(self):
        valid, _ = validate_email("")
        assert valid is False

    def test_too_long_email(self):
        valid, _ = validate_email("a" * 321 + "@b.com")
        assert valid is False


class TestValidateSessionMessage:
    """Test chat message validation."""

    def test_valid_message(self):
        valid, _ = validate_session_message("I'm feeling stressed today")
        assert valid is True

    def test_empty_message(self):
        valid, _ = validate_session_message("")
        assert valid is False

    def test_whitespace_only(self):
        valid, _ = validate_session_message("   ")
        assert valid is False

    def test_too_long_message(self):
        valid, _ = validate_session_message("x" * 10001)
        assert valid is False

    def test_spam_detection(self):
        spam = " ".join(["spam"] * 100)
        valid, _ = validate_session_message(spam)
        assert valid is False


class TestValidateMoodScore:
    """Test mood score validation."""

    def test_valid_score(self):
        valid, _ = validate_mood_score(50)
        assert valid is True

    def test_zero_is_valid(self):
        valid, _ = validate_mood_score(0)
        assert valid is True

    def test_hundred_is_valid(self):
        valid, _ = validate_mood_score(100)
        assert valid is True

    def test_none_is_valid(self):
        valid, _ = validate_mood_score(None)
        assert valid is True

    def test_negative_invalid(self):
        valid, _ = validate_mood_score(-1)
        assert valid is False

    def test_over_hundred_invalid(self):
        valid, _ = validate_mood_score(101)
        assert valid is False


class TestSanitizeFilename:
    """Test filename sanitization."""

    def test_removes_path_traversal(self):
        result = sanitize_filename("../../etc/passwd")
        assert ".." not in result
        assert "/" not in result

    def test_removes_special_chars(self):
        result = sanitize_filename('file<>:"|?*.txt')
        assert "<" not in result
        assert ">" not in result

    def test_truncates_long_name(self):
        result = sanitize_filename("a" * 300)
        assert len(result) <= 255

    def test_empty_becomes_unnamed(self):
        result = sanitize_filename("")
        assert result == "unnamed"
