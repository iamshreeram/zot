"""
CLI utility for managing ZBot users.

Usage:
    python -m app.cli create-admin
    python -m app.cli create-user <username> --password <pw> [--admin]
    python -m app.cli list-users
"""

import asyncio
import sys
from getpass import getpass

from sqlalchemy import select

from app.auth import hash_password
from app.database import SessionLocal, init_db
from app.models import User, UserRole


async def create_user(username: str, password: str, is_admin: bool = False):
    """Create a new user."""
    await init_db()
    async with SessionLocal() as db:
        # Check if user exists
        result = await db.execute(select(User).where(User.username == username))
        if result.scalar_one_or_none():
            print(f"Error: User '{username}' already exists.")
            return False

        user = User(
            username=username,
            password_hash=hash_password(password),
            role=UserRole.ADMIN if is_admin else UserRole.USER,
            is_active=True,
        )
        db.add(user)
        await db.commit()
        print(f"Created {'admin' if is_admin else 'user'}: {username}")
        return True


async def list_users():
    """List all users."""
    await init_db()
    async with SessionLocal() as db:
        result = await db.execute(select(User).order_by(User.created_at))
        users = result.scalars().all()
        if not users:
            print("No users found.")
            return

        print(f"{'ID':<5} {'Username':<20} {'Role':<10} {'Active':<8} {'Created'}")
        print("-" * 70)
        for u in users:
            print(
                f"{u.id:<5} {u.username:<20} {u.role.value:<10} "
                f"{'Yes' if u.is_active else 'No':<8} "
                f"{u.created_at.strftime('%Y-%m-%d %H:%M')}"
            )


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    command = sys.argv[1]

    if command == "create-admin":
        username = input("Admin username: ")
        password = getpass("Password: ")
        confirm = getpass("Confirm password: ")
        if password != confirm:
            print("Error: Passwords don't match.")
            sys.exit(1)
        asyncio.run(create_user(username, password, is_admin=True))

    elif command == "create-user":
        if len(sys.argv) < 3:
            print("Usage: python -m app.cli create-user <username> --password <pw> [--admin]")
            sys.exit(1)
        username = sys.argv[2]
        try:
            pw_idx = sys.argv.index("--password")
            password = sys.argv[pw_idx + 1]
        except (ValueError, IndexError):
            print("Error: --password flag required.")
            sys.exit(1)
        is_admin = "--admin" in sys.argv
        asyncio.run(create_user(username, password, is_admin))

    elif command == "list-users":
        asyncio.run(list_users())

    else:
        print(f"Unknown command: {command}")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
