"""Integration tests for the authentication flow."""

from __future__ import annotations

import pytest
from unittest.mock import patch, AsyncMock, MagicMock
from app.core.security import (
    hash_password,
    verify_password,
    create_access_token,
    create_refresh_token,
    decode_token,
    generate_otp,
    validate_password_strength,
)


class TestPasswordHashing:
    """Test bcrypt password hashing and verification."""

    def test_hash_password_produces_hash(self):
        hashed = hash_password("MyP@ssword1")
        assert hashed != "MyP@ssword1"
        assert hashed.startswith("$2b$")

    def test_verify_correct_password(self):
        hashed = hash_password("TestPass123")
        assert verify_password("TestPass123", hashed) is True

    def test_verify_wrong_password(self):
        hashed = hash_password("TestPass123")
        assert verify_password("WrongPass123", hashed) is False

    def test_different_passwords_produce_different_hashes(self):
        h1 = hash_password("Password1")
        h2 = hash_password("Password2")
        assert h1 != h2


class TestJWTTokens:
    """Test JWT token creation and decoding."""

    def test_create_access_token(self):
        token = create_access_token({"sub": "user@test.com"})
        assert isinstance(token, str)
        assert len(token) > 50

    def test_decode_valid_access_token(self):
        token = create_access_token({"sub": "user@test.com"})
        payload = decode_token(token)
        assert payload is not None
        assert payload["sub"] == "user@test.com"
        assert payload["type"] == "access"

    def test_create_refresh_token(self):
        token = create_refresh_token({"sub": "user@test.com"})
        payload = decode_token(token)
        assert payload is not None
        assert payload["type"] == "refresh"

    def test_decode_invalid_token_returns_none(self):
        result = decode_token("invalid.token.here")
        assert result is None

    def test_token_contains_expiry(self):
        token = create_access_token({"sub": "test"})
        payload = decode_token(token)
        assert "exp" in payload


class TestOTP:
    """Test OTP generation."""

    def test_otp_default_length(self):
        otp = generate_otp()
        assert len(otp) == 6
        assert otp.isdigit()

    def test_otp_custom_length(self):
        otp = generate_otp(length=8)
        assert len(otp) == 8
        assert otp.isdigit()

    def test_otp_uniqueness(self):
        otps = {generate_otp() for _ in range(100)}
        # Very unlikely to get all the same
        assert len(otps) > 1


class TestPasswordValidation:
    """Test password strength validation."""

    def test_valid_password(self):
        is_valid, issues = validate_password_strength("MyPass123")
        assert is_valid is True
        assert len(issues) == 0

    def test_short_password(self):
        is_valid, issues = validate_password_strength("Ab1")
        assert is_valid is False
        assert any("8 characters" in i for i in issues)

    def test_no_uppercase(self):
        is_valid, issues = validate_password_strength("lowercase123")
        assert is_valid is False
        assert any("uppercase" in i for i in issues)

    def test_no_digit(self):
        is_valid, issues = validate_password_strength("NoDigitsHere")
        assert is_valid is False
        assert any("digit" in i for i in issues)

    def test_multiple_issues(self):
        is_valid, issues = validate_password_strength("ab")
        assert is_valid is False
        assert len(issues) >= 2
