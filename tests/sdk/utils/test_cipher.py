"""Tests for the Cipher utility class."""

import hashlib
from base64 import b64encode, urlsafe_b64encode

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from openhands.sdk.utils.cipher import Cipher


@pytest.mark.parametrize(
    ("secret_key", "legacy_token"),
    [
        pytest.param(
            "legacy-secret-0",
            "gAAAAABrEATN5SKA60Lw-NiW0VqwZpYdXIp-PwFwBiXNBscHfEdc3buI_WEH5GQ0HVI"
            "us126ymUQeaMLc6tbdX1-ylBB_0KtYcP1AbhfE3jJTST51mgUklE=",
            id="derived-key-with-plus-and-slash",
        ),
        pytest.param(
            "abc+/not-url-safe",
            "gAAAAABrEATNwGjKDqEQIenJxfANs1yPJGrozgWOiUgz4VKuIiVT2PgDmkaS3oFNR1MW"
            "GRYg_Qyq5SlwqP5aedg_U3X71zILJgJNcJF1BQHDmBhDZtBgroU=",
            id="non-urlsafe-secret",
        ),
        pytest.param(
            "urlsafe_secret-unchanged",
            "gAAAAABrEATNupmiDG8RFuXhiVNxw4wbKWSft3b4Nol0NP843n_eBaX_YSMP18R8cD_M"
            "PppQOTj2-LurtS__aOkvS_vdKdqUV3EmzcTiWjk7UnWCq2QJw30=",
            id="urlsafe-secret-with-non-urlsafe-derived-key",
        ),
        pytest.param(
            "legacy-secret-2",
            "gAAAAABrEATNG_-pJ1aRzsCqL2BMZadrBcXzr6SHL-mo0BxXxxsUkLKkw8YO_GE7XjZp5"
            "zAoYnqZZcUlygS6o9ICMCROoU5qCIVCElwxYDowse1WTDA-gSY=",
            id="already-urlsafe-derived-key",
        ),
    ],
)
def test_cipher_reads_and_rotates_legacy_standard_base64_tokens(
    secret_key: str, legacy_token: str
):
    """Tokens from cryptography 50.0.2's standard-Base64 derivation stay readable."""
    secret = SecretStr("legacy-llm-api-key")
    cipher = Cipher(secret_key)
    assert cipher.decrypt(legacy_token) == secret
    assert cipher.is_current(legacy_token)
    assert cipher.rotate(legacy_token) == legacy_token

    fresh_token = cipher.encrypt(secret)
    assert fresh_token is not None
    assert Cipher(secret_key).decrypt(fresh_token) == secret

    rotated_cipher = Cipher("replacement-key", previous_keys=[secret_key])
    assert rotated_cipher.decrypt(legacy_token) == secret
    assert not rotated_cipher.is_current(legacy_token)
    rotated_token = rotated_cipher.rotate(legacy_token)
    assert rotated_token is not None
    assert Cipher("replacement-key").decrypt(rotated_token) == secret
    assert not cipher.is_current(rotated_token)


def test_cipher_encrypt_decrypt():
    """Test basic encryption and decryption functionality."""
    # Generate a proper Fernet key
    key = urlsafe_b64encode(b"a" * 32).decode("ascii")
    cipher = Cipher(key)

    secret = SecretStr("my-secret-api-key")

    # Test encryption
    encrypted = cipher.encrypt(secret)
    assert encrypted is not None
    assert encrypted != secret.get_secret_value()
    assert isinstance(encrypted, str)

    # Test decryption
    decrypted = cipher.decrypt(encrypted)
    assert decrypted is not None
    assert decrypted.get_secret_value() == secret.get_secret_value()


def test_cipher_accepts_secret_keys_with_standard_base64_derived_chars():
    key = "a" * 64
    derived = b64encode(hashlib.sha256(key.encode()).digest()).decode("ascii")
    assert "+" in derived or "/" in derived

    cipher = Cipher(key)
    encrypted = cipher.encrypt(SecretStr("profile-api-key"))

    assert encrypted is not None
    decrypted = cipher.decrypt(encrypted)
    assert decrypted is not None
    assert decrypted.get_secret_value() == "profile-api-key"


def test_cipher_decrypts_tokens_created_with_legacy_standard_base64_derivation():
    key = "a" * 64
    digest = hashlib.sha256(key.encode()).digest()
    legacy_text_key = b64encode(digest).decode("ascii")
    assert "+" in legacy_text_key or "/" in legacy_text_key

    # Older cryptography accepted the SDK's standard-base64 Fernet key text.
    # Fernet uses the decoded 32 bytes; URL-safe text for those same bytes must
    # continue decrypting already persisted profile/settings secrets.
    legacy_token = Fernet(urlsafe_b64encode(digest)).encrypt(b"profile-api-key")

    decrypted = Cipher(key).decrypt(legacy_token.decode("ascii"))

    assert decrypted is not None
    assert decrypted.get_secret_value() == "profile-api-key"


def test_cipher_rotation_accepts_previous_key_with_standard_base64_chars():
    old_key = "a" * 64
    token = Cipher(old_key).encrypt(SecretStr("profile-api-key"))
    assert token is not None

    rotated = Cipher("new-key", previous_keys=[old_key])

    assert rotated.try_decrypt_str(token) == "profile-api-key"
    new_token = rotated.rotate(token)
    assert new_token is not None and new_token != token
    assert Cipher("new-key").try_decrypt_str(new_token) == "profile-api-key"


def test_cipher_encrypt_none():
    """Test that encrypting None returns None."""
    key = urlsafe_b64encode(b"a" * 32).decode("ascii")
    cipher = Cipher(key)

    result = cipher.encrypt(None)
    assert result is None


def test_cipher_decrypt_none():
    """Test that decrypting None returns None."""
    key = urlsafe_b64encode(b"a" * 32).decode("ascii")
    cipher = Cipher(key)

    result = cipher.decrypt(None)
    assert result is None


def test_cipher_decrypt_invalid_data():
    """Test that decrypting invalid data returns None and logs warning."""
    key = urlsafe_b64encode(b"a" * 32).decode("ascii")
    cipher = Cipher(key)

    # Test with completely invalid data
    result = cipher.decrypt("invalid-encrypted-data")
    assert result is None

    # Test with malformed base64
    result = cipher.decrypt("not-base64!")
    assert result is None


def test_cipher_decrypt_wrong_key():
    """Test that decrypting with wrong key returns None and logs warning."""
    # Create two different keys
    key1 = urlsafe_b64encode(b"a" * 32).decode("ascii")
    key2 = urlsafe_b64encode(b"b" * 32).decode("ascii")

    cipher1 = Cipher(key1)
    cipher2 = Cipher(key2)

    secret = SecretStr("test-secret")

    # Encrypt with first cipher
    encrypted = cipher1.encrypt(secret)
    assert encrypted is not None

    # Try to decrypt with second cipher (wrong key)
    result = cipher2.decrypt(encrypted)
    assert result is None


def test_cipher_fernet_caching():
    """Test that Fernet instance is cached properly."""
    key = urlsafe_b64encode(b"a" * 32).decode("ascii")
    cipher = Cipher(key)

    # Get Fernet instance twice
    fernet1 = cipher._get_fernet()
    fernet2 = cipher._get_fernet()

    # Should be the same instance (cached)
    assert fernet1 is fernet2
    assert isinstance(fernet1, Fernet)


def test_cipher_with_real_fernet_key():
    """Test cipher with a real Fernet-generated key."""
    # Generate a proper Fernet key
    fernet_key = Fernet.generate_key()
    key = fernet_key.decode("ascii")

    cipher = Cipher(key)
    secret = SecretStr("test-api-key-12345")

    # Test round-trip encryption/decryption
    encrypted = cipher.encrypt(secret)
    decrypted = cipher.decrypt(encrypted)

    assert decrypted is not None
    assert decrypted.get_secret_value() == secret.get_secret_value()


def test_cipher_multiple_encryptions_different():
    """Test that multiple encryptions of the same value produce different results."""
    key = urlsafe_b64encode(b"a" * 32).decode("ascii")
    cipher = Cipher(key)

    secret = SecretStr("same-secret")

    # Encrypt the same secret multiple times
    encrypted1 = cipher.encrypt(secret)
    encrypted2 = cipher.encrypt(secret)

    # Results should be different (due to Fernet's built-in randomness)
    assert encrypted1 != encrypted2

    # But both should decrypt to the same value
    decrypted1 = cipher.decrypt(encrypted1)
    decrypted2 = cipher.decrypt(encrypted2)

    assert decrypted1 is not None
    assert decrypted2 is not None

    assert decrypted1.get_secret_value() == secret.get_secret_value()
    assert decrypted2.get_secret_value() == secret.get_secret_value()


def test_cipher_empty_string():
    """Test encryption/decryption of empty string."""
    key = urlsafe_b64encode(b"a" * 32).decode("ascii")
    cipher = Cipher(key)

    secret = SecretStr("")

    encrypted = cipher.encrypt(secret)
    assert encrypted is not None
    assert encrypted != ""

    decrypted = cipher.decrypt(encrypted)
    assert decrypted is not None
    assert decrypted.get_secret_value() == ""


def test_cipher_unicode_content():
    """Test encryption/decryption of unicode content."""
    key = urlsafe_b64encode(b"a" * 32).decode("ascii")
    cipher = Cipher(key)

    secret = SecretStr("🔐 Secret with émojis and ñoñ-ASCII chars! 中文")

    encrypted = cipher.encrypt(secret)
    decrypted = cipher.decrypt(encrypted)

    assert decrypted is not None
    assert decrypted.get_secret_value() == secret.get_secret_value()


def test_cipher_long_content():
    """Test encryption/decryption of long content."""
    key = urlsafe_b64encode(b"a" * 32).decode("ascii")
    cipher = Cipher(key)

    # Create a long secret (1KB)
    long_secret = "x" * 1024
    secret = SecretStr(long_secret)

    encrypted = cipher.encrypt(secret)
    decrypted = cipher.decrypt(encrypted)

    assert decrypted is not None
    assert decrypted.get_secret_value() == long_secret


def test_cipher_decrypts_with_previous_key_and_encrypts_with_current():
    old = Cipher("old-key")
    token = old.encrypt(SecretStr("value"))
    assert token is not None

    rotated = Cipher("new-key", previous_keys=["old-key"])
    decrypted = rotated.decrypt(token)
    assert decrypted is not None
    assert decrypted.get_secret_value() == "value"
    assert rotated.try_decrypt_str(token) == "value"
    assert not rotated.is_current(token)

    fresh = rotated.encrypt(SecretStr("value"))
    assert fresh is not None
    assert rotated.is_current(fresh)
    # A new token is under the new key only: the old key cannot read it.
    assert old.decrypt(fresh) is None
    assert Cipher("new-key").try_decrypt_str(fresh) == "value"


def test_cipher_rotate():
    token = Cipher("old-key").encrypt(SecretStr("value"))
    assert token is not None
    rotated = Cipher("new-key", previous_keys=["older-key", "old-key"])

    new_token = rotated.rotate(token)
    assert new_token is not None and new_token != token
    assert rotated.is_current(new_token)
    # After rotation the previous key is no longer needed.
    assert Cipher("new-key").try_decrypt_str(new_token) == "value"
    # A token already under the current key is returned unchanged.
    assert rotated.rotate(new_token) == new_token
    # No configured key can decrypt it: nothing to rotate to.
    assert Cipher("new-key", previous_keys=["other"]).rotate(token) is None


def test_cipher_without_the_old_key_cannot_decrypt():
    token = Cipher("old-key").encrypt(SecretStr("value"))
    assert token is not None
    cipher = Cipher("new-key", previous_keys=["unrelated"])
    assert cipher.decrypt(token) is None
    assert cipher.try_decrypt_str(token) is None


def test_cipher_previous_keys_drop_blanks_and_the_current_key():
    cipher = Cipher("k", previous_keys=["", "  ", "k", "a", "a", "b"])
    assert cipher.previous_keys == ("a", "b")
