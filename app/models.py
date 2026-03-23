from datetime import datetime, timezone

from sqlalchemy import Column, JSON, Text, UniqueConstraint
from sqlmodel import Field, Relationship, SQLModel


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Book(SQLModel, table=True):
    __tablename__ = "books"
    __table_args__ = (UniqueConstraint("title", "author", name="uq_books_title_author"),)

    id: int | None = Field(default=None, primary_key=True)
    title: str = Field(index=True, max_length=512)
    author: str | None = Field(default=None, index=True, max_length=255)
    source: str | None = Field(default=None, max_length=1024)
    imported_at: datetime = Field(default_factory=utcnow, nullable=False)

    highlights: list["Highlight"] = Relationship(back_populates="book")


class Highlight(SQLModel, table=True):
    __tablename__ = "highlights"
    __table_args__ = (
        UniqueConstraint("book_id", "text", "location", name="uq_highlights_book_text_location"),
    )

    id: int | None = Field(default=None, primary_key=True)
    book_id: int = Field(foreign_key="books.id", index=True)
    text: str = Field(sa_column=Column(Text, nullable=False))
    note: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    chapter: str | None = Field(default=None, max_length=255)
    page: int | None = Field(default=None, index=True)
    location: str | None = Field(default=None, index=True, max_length=255)
    source_created_at: str | None = Field(default=None, max_length=64)
    embedding: list[float] | None = Field(
        default=None,
        sa_column=Column(JSON, nullable=True),
    )

    book: Book | None = Relationship(back_populates="highlights")
