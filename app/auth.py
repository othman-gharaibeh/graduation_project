"""User authentication, role-based access control, and approval audit logging.

Uses stdlib hashlib.scrypt with random per-user salts so plain passwords are
never stored. Session tokens are stored as SHA-256 hashes only.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Optional


VALID_ROLES = frozenset({"operator", "viewer"})
SCRYPT_N = 16384
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_password(password: str) -> str:
    if not isinstance(password, str) or len(password) < 8:
        raise ValueError("Password must be at least 8 characters long")
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
    )
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    if not isinstance(password, str) or not isinstance(stored_hash, str):
        return False
    parts = stored_hash.split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n = int(parts[1])
        r = int(parts[2])
        p = int(parts[3])
        salt = bytes.fromhex(parts[4])
        expected = bytes.fromhex(parts[5])
    except ValueError:
        return False
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=n,
        r=r,
        p=p,
        dklen=len(expected),
    )
    return hmac.compare_digest(derived, expected)


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class AuthStore:
    def __init__(self, database_path: Path):
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._lock, closing(self._connect()) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('operator', 'viewer')),
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    role TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    FOREIGN KEY (username) REFERENCES users(username)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    incident_id TEXT,
                    action TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    role TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    detail TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.commit()

    def create_user(self, username: str, password: str, role: str) -> dict[str, Any]:
        normalized = username.strip()
        if not normalized:
            raise ValueError("Username must not be empty")
        if role not in VALID_ROLES:
            raise ValueError(f"Invalid role '{role}'; expected one of {sorted(VALID_ROLES)}")
        password_hash = hash_password(password)
        created_at = utc_now()
        with self._lock, closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT INTO users (username, password_hash, role, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (normalized, password_hash, role, created_at),
            )
            connection.commit()
        return {"username": normalized, "role": role, "created_at": created_at}

    def authenticate_user(
        self,
        username: str,
        password: str,
        session_ttl_hours: int = 8,
    ) -> Optional[dict[str, Any]]:
        normalized = username.strip()
        with self._lock, closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT username, password_hash, role FROM users WHERE username = ?",
                (normalized,),
            ).fetchone()
            if row is None or not verify_password(password, row["password_hash"]):
                return None
            raw_token = secrets.token_urlsafe(32)
            created_at = datetime.now(timezone.utc)
            expires_at = created_at + timedelta(hours=session_ttl_hours)
            connection.execute(
                """
                INSERT INTO sessions (token_hash, username, role, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    _hash_token(raw_token),
                    row["username"],
                    row["role"],
                    created_at.isoformat(),
                    expires_at.isoformat(),
                ),
            )
            connection.commit()
        return {
            "access_token": raw_token,
            "token_type": "bearer",
            "username": row["username"],
            "role": row["role"],
            "expires_at": expires_at.isoformat(),
        }

    def verify_session(self, raw_token: str) -> Optional[dict[str, Any]]:
        if not raw_token:
            return None
        token_hash = _hash_token(raw_token)
        with self._lock, closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT username, role, expires_at
                FROM sessions
                WHERE token_hash = ?
                """,
                (token_hash,),
            ).fetchone()
            if row is None:
                return None
            expires_at = datetime.fromisoformat(row["expires_at"])
            if expires_at <= datetime.now(timezone.utc):
                connection.execute(
                    "DELETE FROM sessions WHERE token_hash = ?",
                    (token_hash,),
                )
                connection.commit()
                return None
        return {"username": row["username"], "role": row["role"]}

    def record_audit_event(
        self,
        *,
        action: str,
        actor: str,
        role: str,
        outcome: str,
        incident_id: Optional[str] = None,
        detail: Optional[str] = None,
    ) -> dict[str, Any]:
        created_at = utc_now()
        with self._lock, closing(self._connect()) as connection:
            cursor = connection.execute(
                """
                INSERT INTO audit_logs (
                    incident_id, action, actor, role, outcome, detail, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (incident_id, action, actor, role, outcome, detail, created_at),
            )
            connection.commit()
            event_id = cursor.lastrowid
        return {
            "id": event_id,
            "incident_id": incident_id,
            "action": action,
            "actor": actor,
            "role": role,
            "outcome": outcome,
            "detail": detail,
            "created_at": created_at,
        }

    def list_audit_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock, closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT id, incident_id, action, actor, role, outcome, detail, created_at
                FROM audit_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
