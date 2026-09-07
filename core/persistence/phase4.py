from datetime import UTC, datetime

from sqlalchemy import DateTime, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class Base(DeclarativeBase):
    pass


class Phase4Record(Base):
    __tablename__ = "phase4_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    category: Mapped[str] = mapped_column(String(48), index=True)
    record_id: Mapped[str] = mapped_column(String(96), index=True)
    payload_json: Mapped[str] = mapped_column(Text)
    actor: Mapped[str] = mapped_column(String(96), default="operator")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))


class Phase4Repository:
    """URL-configured persistence for Phase 4 state; schema is created automatically."""

    def __init__(self, database_url: str) -> None:
        if database_url.startswith(("mongodb://", "mongodb+srv://")):
            raise ValueError("MongoDB persistence adapter is not implemented; use a PostgreSQL or SQLite URL")
        self.engine = create_engine(database_url)

    def initialize(self) -> None:
        Base.metadata.create_all(self.engine)

    def append(self, category: str, record_id: str, payload_json: str, actor: str = "operator") -> None:
        with Session(self.engine) as session:
            session.add(Phase4Record(category=category, record_id=record_id, payload_json=payload_json, actor=actor))
            session.commit()

    def latest(self, category: str, record_id: str) -> str | None:
        with Session(self.engine) as session:
            statement = (
                select(Phase4Record.payload_json)
                .where(Phase4Record.category == category, Phase4Record.record_id == record_id)
                .order_by(Phase4Record.id.desc())
                .limit(1)
            )
            return session.scalar(statement)

    def get_by_id(self, category: str, record_id: int) -> Phase4Record | None:
        with Session(self.engine) as session:
            statement = select(Phase4Record).where(
                Phase4Record.category == category,
                Phase4Record.id == record_id,
            )
            return session.scalar(statement)

    def list_latest(self, category: str, limit: int = 100) -> list[Phase4Record]:
        with Session(self.engine) as session:
            rows = session.scalars(
                select(Phase4Record)
                .where(Phase4Record.category == category)
                .order_by(Phase4Record.id.desc())
                .limit(limit)
            ).all()
            return list(rows)
