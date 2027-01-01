"""Create a user account (operator or viewer) with a salted scrypt password hash.

Never passes plaintext passwords on the command line: prompts interactively
via getpass or reads from the environment variable named by --password-env.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys

from app.auth import AuthStore, VALID_ROLES
from app.config import AUTH_DATABASE


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create a named operator or viewer account in auth.db."
    )
    parser.add_argument("--username", required=True)
    parser.add_argument(
        "--role",
        choices=sorted(VALID_ROLES),
        required=True,
    )
    parser.add_argument(
        "--password-env",
        default=None,
        help="Optional environment variable holding the password (avoids CLI leaks).",
    )
    args = parser.parse_args()

    if args.password_env:
        password = os.getenv(args.password_env, "")
        if not password:
            raise SystemExit(
                f"Environment variable '{args.password_env}' is empty or unset."
            )
    else:
        password = getpass.getpass(f"Password for {args.username}: ")
        confirm = getpass.getpass("Confirm password: ")
        if password != confirm:
            raise SystemExit("Passwords do not match.")

    store = AuthStore(AUTH_DATABASE)
    user = store.create_user(args.username, password, args.role)
    print(json.dumps(user, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
