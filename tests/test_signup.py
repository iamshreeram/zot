"""
Tests for U1: Signup & onboarding flow.

Covers:
- User registration (POST /auth/signup)
- Signup page rendering (GET /auth/signup)
- Onboarding page rendering (GET /auth/onboarding)
- Validation: password mismatch, short password, bad username, duplicate
"""
import pytest
import pytest_asyncio
from sqlalchemy import select

from app.models import User


class TestSignupPage:
    """Tests for GET /auth/signup."""

    @pytest.mark.asyncio
    async def test_renders_signup_page(self, client):
        r = await client.get("/auth/signup")
        assert r.status_code == 200
        assert "Create your account" in r.text

    @pytest.mark.asyncio
    async def test_signup_page_has_form_fields(self, client):
        r = await client.get("/auth/signup")
        body = r.text
        assert 'name="username"' in body
        assert 'name="password"' in body
        assert 'name="password_confirm"' in body

    @pytest.mark.asyncio
    async def test_signup_page_links_to_login(self, client):
        r = await client.get("/auth/signup")
        assert "/auth/login-page" in r.text


class TestSignupFlow:
    """Tests for POST /auth/signup."""

    @pytest.mark.asyncio
    async def test_successful_signup_redirects_to_onboarding(
        self, client, db_session
    ):
        r = await client.post(
            "/auth/signup",
            data={
                "username": "newuser",
                "password": "securepass123",
                "password_confirm": "securepass123",
            },
        )
        assert r.status_code == 303
        assert r.headers["location"] == "/auth/onboarding"

    @pytest.mark.asyncio
    async def test_creates_user_in_database(self, client, db_session):
        await client.post(
            "/auth/signup",
            data={
                "username": "dbuser",
                "password": "password1234",
                "password_confirm": "password1234",
            },
        )
        result = await db_session.execute(
            select(User).where(User.username == "dbuser")
        )
        user = result.scalar_one_or_none()
        assert user is not None
        assert user.role.value == "user"

    @pytest.mark.asyncio
    async def test_password_mismatch_returns_error(self, client):
        r = await client.post(
            "/auth/signup",
            data={
                "username": "testuser",
                "password": "password123",
                "password_confirm": "different456",
            },
        )
        assert r.status_code == 422
        assert "do not match" in r.text

    @pytest.mark.asyncio
    async def test_short_password_s_error(self, client):
        r = await client.post(
            "/auth/signup",
            data={
                "username": "testuser",
                "password": "short",
                "password_confirm": "short",
            },
        )
        assert r.status_code == 422
        assert "at least 8" in r.text

    @pytest.mark.asyncio
    async def test_invalid_username_returns_error(self, client):
        r = await client.post(
            "/auth/signup",
            data={
                "username": "ab",  # too short
                "password": "password123",
                "password_confirm": "password123",
            },
        )
        assert r.status_code == 422

    @pytest.mark.asyncio
    async def test_username_with_spaces_returns_error(self, client):
        r = await client.post(
            "/auth/signup",
            data={
                "username": "user name",
                "password": "password123",
                "password_confirm": "password123",
            },
        )
        assert r.status_code == 422

    @pytest.mark.asyncio
    async def test_duplicate_username_returns_error(self, client, db_session):
        from app.auth import hash_password

        user = User(
            username="existing",
            password_hash=hash_password("password123"),
        )
        db_session.add(user)
        await db_session.commit()

        r = await client.post(
            "/auth/signup",
            data={
                "username": "existing",
                "password": "password456",
                "password_confirm": "password456",
            },
        )
        assert r.status_code == 409
        assert "already taken" in r.text


class TestOnboardingPage:
    """Tests for GET /auth/onboarding."""

    @pytest.mark.asyncio
    async def test_renders_onboarding_page(self, client):
        r = await client.get("/auth/onboarding")
        assert r.status_code == 200
        assert "Getting Started" in r.text or "Welcome" in r.text

    @pytest.mark.asyncio
    async def test_onboarding_has_steps(self, client):
        r = await client.get("/auth/onboarding")
        body = r.text
        assert "Join Your First Meeting" in body
        assert "Live Transcript" in body or "Watch" in body
        assert "AI Summary" in body or "Summarize" in body

    @pytest.mark.asyncio
    async def test_onboarding_links_to_home(self, client):
        r = await client.get("/auth/onboarding")
        assert 'href="/"' in r.text


class TestLoginPageLink:
    """Verify login page links to signup."""

    @pytest.mark.asyncio
    async def test_login_page_links_to_signup(self, client):
        r = await client.get("/auth/login-page")
        assert r.status_code == 200
        assert "/auth/signup" in r.text

    @pytest.mark.asyncio
    async def test_login_returns_error_on_bad_creds(self, client):
        r = await client.post(
            "/auth/login",
            data={"username": "nobody", "password": "wrongpass"},
        )
        assert r.status_code == 401
        assert "Invalid" in r.text
