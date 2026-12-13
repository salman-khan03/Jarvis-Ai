import uuid

import pytest
from argon2 import PasswordHasher

from jarvis.accounts import MAX_FAILURES, AccountError, AccountService
from jarvis.db import Database

PASSWORD = "correct horse battery"


@pytest.fixture
def accounts(db: Database, fast_hasher: PasswordHasher) -> AccountService:
    return AccountService(db, fast_hasher)


def name() -> str:
    return f"pepper_{uuid.uuid4().hex[:8]}"


def test_sign_up_then_sign_in(accounts: AccountService, db: Database) -> None:
    username = name()
    user = accounts.sign_up(f"  {username} ", PASSWORD)
    assert user.username == username
    stored = db.get_user(username)
    assert stored is not None
    assert PASSWORD not in stored.password_hash  # only the argon2 hash is stored
    assert stored.password_hash.startswith("$argon2")
    assert accounts.sign_in(username, PASSWORD) == user


@pytest.mark.parametrize(
    ("username", "password", "message"),
    [
        ("ab", PASSWORD, "3-32 characters"),
        ("bad name!", PASSWORD, "3-32 characters"),
        ("valid_name", "short", "at least 10"),
        ("valid_name", "x" * 300, "at least 10"),
        ("same_as_pw", "SAME_AS_PW", "same as the username"),
    ],
)
def test_sign_up_validation(
    accounts: AccountService, username: str, password: str, message: str
) -> None:
    with pytest.raises(AccountError, match=message):
        accounts.sign_up(username, password)


def test_duplicate_username(accounts: AccountService) -> None:
    username = name()
    accounts.sign_up(username, PASSWORD)
    with pytest.raises(AccountError, match="taken"):
        accounts.sign_up(username, PASSWORD)


def test_wrong_password_and_unknown_user_look_the_same(accounts: AccountService) -> None:
    username = name()
    accounts.sign_up(username, PASSWORD)
    with pytest.raises(AccountError) as wrong:
        accounts.sign_in(username, "not the password")
    with pytest.raises(AccountError) as unknown:
        accounts.sign_in(name(), PASSWORD)
    assert str(wrong.value) == str(unknown.value) == "Invalid username or password."


def test_lockout_after_repeated_failures(accounts: AccountService) -> None:
    username = name()
    accounts.sign_up(username, PASSWORD)
    for _ in range(MAX_FAILURES):
        with pytest.raises(AccountError, match="Invalid"):
            accounts.sign_in(username, "wrong password!")
    with pytest.raises(AccountError, match="Too many failed attempts"):
        accounts.sign_in(username, PASSWORD)  # even the right password is refused now


def test_corrupt_stored_hash_fails_closed(accounts: AccountService, db: Database) -> None:
    username = name()
    db.create_user(username, "not-an-argon2-hash")
    with pytest.raises(AccountError, match="Invalid"):
        accounts.sign_in(username, PASSWORD)
