import enum
from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, Enum, ForeignKey, Integer, String, Text, func, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class BotStatus(str, enum.Enum):
    JOINING = "joining"
    ACTIVE = "active"
    LEFT = "left"
    FAILED = "failed"


class UserRole(str, enum.Enum):
    """User roles for RBAC."""
    ADMIN = "admin"
    USER = "user"


class User(Base):
    """User model for authentication and authorization."""
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[UserRole] = mapped_column(Enum(UserRole), default=UserRole.USER, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    last_login: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class Meeting(Base):
    __tablename__ = "meetings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    meeting_id: Mapped[str] = mapped_column(String(64), nullable=False)
    passcode: Mapped[str] = mapped_column(String(64), nullable=True)
    host_key: Mapped[str | None] = mapped_column(String(16), nullable=True)
    bot_name: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[BotStatus] = mapped_column(
        Enum(BotStatus), default=BotStatus.JOINING
    )
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    action_items: Mapped[list | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )
    ended_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    # Meeting platform: "zoom" (default) or "teams"
    platform: Mapped[str] = mapped_column(String(16), nullable=False, server_default="zoom")
    # v4: local agent support
    # mode: "server" (default) or "local" (agent runs on user's machine)
    mode: Mapped[str] = mapped_column(String(16), nullable=False, server_default="server")
    # one-time token the local agent uses to authenticate with the server
    agent_token: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # listen-only / shadow mode: bot joins muted, transcribes, never speaks.
    listen_only: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("0"), default=False
    )

    transcripts: Mapped[list["Transcript"]] = relationship(
        back_populates="meeting", order_by="Transcript.created_at"
    )


class ScheduledMeeting(Base):
    """A recurring meeting the bot should join automatically on a schedule."""
    __tablename__ = "scheduled_meetings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    # Human-readable label, e.g. "Daily Standup"
    label: Mapped[str] = mapped_column(String(128), nullable=False)
    meeting_id: Mapped[str] = mapped_column(String(64), nullable=False)
    passcode: Mapped[str | None] = mapped_column(String(64), nullable=True)
    host_key: Mapped[str | None] = mapped_column(String(16), nullable=True)
    bot_name: Mapped[str] = mapped_column(String(64), nullable=False, server_default="ZBot")
    platform: Mapped[str] = mapped_column(String(16), nullable=False, server_default="zoom")
    # TTS voice to use when bot joins (e.g. "alba", "custom:sample")
    voice: Mapped[str] = mapped_column(String(64), nullable=False, server_default="alba")

    # Recurrence — stored as comma-separated day abbreviations or "daily"
    # Examples: "Mon,Wed,Fri"  "daily"  "Tue,Thu"
    days: Mapped[str] = mapped_column(String(64), nullable=False, default="daily")

    # Time to join in HH:MM (24-hour, local server time)
    join_time: Mapped[str] = mapped_column(String(5), nullable=False)  # e.g. "09:30"

    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    # Timestamp of the last time this schedule triggered a bot join
    last_triggered_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class Transcript(Base):
    __tablename__ = "transcripts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    meeting_id: Mapped[int] = mapped_column(ForeignKey("meetings.id"), nullable=False)
    speaker: Mapped[str | None] = mapped_column(String(128), nullable=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    # #82: links a bot reply (and the question that triggered it) to the Kafka
    # request that produced it, so the UI can thread answers to their questions.
    correlation_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )

    meeting: Mapped["Meeting"] = relationship(back_populates="transcripts")
