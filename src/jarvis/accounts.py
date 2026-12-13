"""User accounts: sign-up and sign-in with argon2 password hashes and login lockout."""

from __future__ import annotations

import re
from dataclasses import dataclass

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from jarvis.db import Database, UsernameTaken

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD_LENGTH = 10
MAX_PASSWORD_LENGTH = 256
MAX_FAILURES = 5
LOCKOUT_SECONDS = 15 * 60


class AccountError(ValueError):
    """A sign-up or sign-in problem that is safe to show to the user."""


@dataclass(frozen=True)
class User:
    id: int
    username: str


class AccountService:
    def __init__(self, db: Database, hasher: PasswordHasher | None = None) -> None:
        self.db = db
        self.hasher = hasher or PasswordHasher()
        # Verifying against a real hash when the user does not exist keeps the response time
        # the same, so timing does not reveal which usernames are registered.
        self._dummy_hash = self.hasher.hash("not-a-real-password")

    def sign_up(self, username: str, password: str) -> User:
        username = username.strip()
        if not USERNAME_RE.match(username):
            raise AccountError(
                "Username must be 3-32 characters: letters, digits, '.', '_' or '-'."
            )
        if not MIN_PASSWORD_LENGTH <= len(password) <= MAX_PASSWORD_LENGTH:
            raise AccountError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
        if password.lower() == username.lower():
            raise AccountError("Password must not be the same as the username.")
        try:
            user_id = self.db.create_user(username, self.hasher.hash(password))
        except UsernameTaken:
            raise AccountError("That username is taken.") from None
        return User(user_id, username)

    def sign_in(self, username: str, password: str) -> User:
        username = username.strip()
        if self.db.recent_login_failures(username, LOCKOUT_SECONDS) >= MAX_FAILURES:
            raise AccountError("Too many failed attempts. Try again in 15 minutes.")
        row = self.db.get_user(username)
        try:
            self.hasher.verify(row.password_hash if row else self._dummy_hash, password)
            ok = row is not None
        except (VerificationError, InvalidHashError):
            ok = False
        self.db.record_login(username, ok)
        if not ok or row is None:
            # Same message for unknown user and wrong password: no account enumeration.
            raise AccountError("Invalid username or password.")
        return User(row.id, row.username)
