"""Password accounts for the evaluation panel.

The whole point of the panel is that an admin can hand an evaluator a
username and password and they can start judging, with no outside identity
provider in the way. So the panel owns its accounts outright -- its own
tables, its own cookie, its own lifetime.

Passwords are scrypt-hashed with a per-user salt; sessions are stored by
SHA-256 of the token, same discipline as the arena's. There is deliberately
no self-registration: evaluators are provisioned by an admin, which is also
what scopes this table to people we invited.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

PANEL_COOKIE = "panel_session"
#: 账号由管理员逐个开通，面板里只有对战结果，这里偏向可用性；
#: 部署到公网时应提高最短长度，并加登录频率限制。
MIN_PASSWORD = 4
SESSION_DAYS = 30

_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2**14, 8, 1


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt,
                          n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P)


def _session_hash(token: str) -> str:
    return hashlib.sha256(token.encode("ascii")).hexdigest()


@dataclass(frozen=True)
class PanelUser:
    user_id: str
    username: str
    display_name: str = ""
    role: str = "evaluator"
    active: bool = True
    created_at: str = ""
    last_login_at: str | None = None

    def to_json(self) -> dict:
        return {
            "user_id": self.user_id,
            "username": self.username,
            "display_name": self.display_name,
            "role": self.role,
            "active": self.active,
            "created_at": self.created_at,
            "last_login_at": self.last_login_at,
        }


class PanelAuth:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS panel_users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE,
                    display_name TEXT NOT NULL DEFAULT '',
                    password_salt BLOB NOT NULL,
                    password_hash BLOB NOT NULL,
                    role TEXT NOT NULL DEFAULT 'evaluator',
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    last_login_at TEXT
                );
                CREATE TABLE IF NOT EXISTS panel_sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    revoked_at TEXT
                );
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    # -- provisioning --------------------------------------------------------

    def enabled(self) -> bool:
        """Auth is enforced once anyone exists to log in as.

        An empty table is a dev checkout or a test rig; locking those out
        would just make every fixture create an account first.
        """
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM panel_users LIMIT 1").fetchone()
        return row is not None

    def create_user(self, *, username: str, password: str, display_name: str = "",
                    role: str = "evaluator", user_id: str | None = None) -> PanelUser:
        username = username.strip().lower()
        if not username or any(c.isspace() for c in username):
            raise ValueError("用户名不能为空或含空白")
        if len(password) < MIN_PASSWORD:
            raise ValueError(f"密码至少 {MIN_PASSWORD} 位")
        if role not in ("evaluator", "admin"):
            raise ValueError(f"未知角色 {role!r}")
        salt = os.urandom(16)
        user = PanelUser(
            user_id=user_id or uuid.uuid4().hex,
            username=username, display_name=display_name or username,
            role=role, active=True, created_at=_now(),
        )
        with self._connect() as conn:
            try:
                conn.execute(
                    "INSERT INTO panel_users(user_id, username, display_name,"
                    " password_salt, password_hash, role, active, created_at)"
                    " VALUES (?,?,?,?,?,?,1,?)",
                    (user.user_id, user.username, user.display_name, salt,
                     _hash_password(password, salt), user.role, user.created_at),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"用户名 {username!r} 已存在") from exc
        return user

    def set_password(self, user_id: str, password: str) -> bool:
        if len(password) < MIN_PASSWORD:
            raise ValueError(f"密码至少 {MIN_PASSWORD} 位")
        salt = os.urandom(16)
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE panel_users SET password_salt=?, password_hash=? WHERE user_id=?",
                (salt, _hash_password(password, salt), user_id),
            )
            # A reset also logs the account out everywhere: the reset exists
            # because the old credential can no longer be trusted.
            conn.execute(
                "UPDATE panel_sessions SET revoked_at=? WHERE user_id=?",
                (_now(), user_id),
            )
        return cur.rowcount > 0

    def set_active(self, user_id: str, active: bool) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE panel_users SET active=? WHERE user_id=?",
                (1 if active else 0, user_id),
            )
            if not active:
                conn.execute(
                    "UPDATE panel_sessions SET revoked_at=? WHERE user_id=?",
                    (_now(), user_id),
                )
        return cur.rowcount > 0

    def list_users(self) -> list[PanelUser]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM panel_users ORDER BY created_at"
            ).fetchall()
        return [self._user(row) for row in rows]

    def set_role(self, user_id: str, role: str) -> bool:
        """Promote or demote. Roles are a closed set on purpose: anything the
        caller invents would silently fail the ``role != "admin"`` checks and
        look like a working account with no powers."""
        if role not in ("admin", "evaluator"):
            raise ValueError("role 只能是 admin 或 evaluator")
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE panel_users SET role=? WHERE user_id=?", (role, user_id))
        return cur.rowcount > 0

    # -- login ---------------------------------------------------------------

    def login(self, username: str, password: str) -> tuple[PanelUser, str] | None:
        """Verify and mint a session; None means wrong username OR password.

        One answer for both failure modes on purpose: distinguishing them
        turns the login form into a username oracle.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM panel_users WHERE username=?",
                (username.strip().lower(),),
            ).fetchone()
        if row is None:
            # Burn comparable time so absent users are not measurably faster.
            _hash_password(password, b"\x00" * 16)
            return None
        expected = row["password_hash"]
        got = _hash_password(password, row["password_salt"])
        if not hmac.compare_digest(expected, got) or not row["active"]:
            return None
        token = secrets.token_urlsafe(32)
        expires = (datetime.now(timezone.utc)
                   + timedelta(days=SESSION_DAYS)).isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO panel_sessions(token_hash, user_id, expires_at,"
                " created_at) VALUES (?,?,?,?)",
                (_session_hash(token), row["user_id"], expires, _now()),
            )
            conn.execute(
                "UPDATE panel_users SET last_login_at=? WHERE user_id=?",
                (_now(), row["user_id"]),
            )
        return self._user(row), token

    def authenticate(self, token: str | None) -> PanelUser | None:
        if not token:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """SELECT u.* FROM panel_sessions s JOIN panel_users u
                       ON u.user_id = s.user_id
                    WHERE s.token_hash=? AND s.revoked_at IS NULL
                      AND s.expires_at > ? AND u.active=1""",
                (_session_hash(token), _now()),
            ).fetchone()
        return self._user(row) if row else None

    def logout(self, token: str | None) -> None:
        if not token:
            return
        with self._connect() as conn:
            conn.execute(
                "UPDATE panel_sessions SET revoked_at=? WHERE token_hash=?",
                (_now(), _session_hash(token)),
            )

    @staticmethod
    def _user(row: sqlite3.Row) -> PanelUser:
        return PanelUser(
            user_id=row["user_id"], username=row["username"],
            display_name=row["display_name"], role=row["role"],
            active=bool(row["active"]), created_at=row["created_at"],
            last_login_at=row["last_login_at"],
        )
