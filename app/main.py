from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import heapq
from pathlib import Path
import re
from typing import Any, Iterator

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import func
from sqlmodel import Session, SQLModel, create_engine, select

from app.models import Book, Highlight
from app.search_engine import SearchEngine

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(DATA_DIR / 'atelier.db').as_posix()}")
SEARCH_BATCH_SIZE = 256
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8011

DATA_DIR.mkdir(parents=True, exist_ok=True)

engine = create_engine(
    DATABASE_URL,
    echo=False,
    connect_args={"check_same_thread": False},
)
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent / "templates"))


@dataclass(slots=True)
class ParsedHighlight:
    text: str
    note: str | None = None
    chapter: str | None = None
    page: int | None = None
    location: str | None = None
    source_created_at: str | None = None


@dataclass(slots=True)
class ParsedBook:
    title: str
    author: str | None = None
    source: str | None = None
    highlights: list[ParsedHighlight] = field(default_factory=list)


def create_db_and_tables() -> None:
    SQLModel.metadata.create_all(engine)


def get_session() -> Iterator[Session]:
    with Session(engine) as session:
        yield session


@asynccontextmanager
async def lifespan(app: FastAPI):
    create_db_and_tables()
    app.state.search_engine = SearchEngine()
    yield
    app.state.search_engine = None


app = FastAPI(title="Atelier", lifespan=lifespan)


@app.get("/")
async def dashboard(request: Request, session: Session = Depends(get_session)):
    search_engine: SearchEngine = request.app.state.search_engine
    context = {
        "request": request,
        "query": "",
        "results": [],
        "stats": _stats(session),
        "import_result": None,
        "search_backend": search_engine.backend_name,
    }
    return templates.TemplateResponse(request, "index.html", context)


@app.get("/library")
async def library(request: Request, session: Session = Depends(get_session)):
    books = _library_books(session)
    response_payload = {
        "count": len(books),
        "books": books,
    }

    accepts_html = "text/html" in request.headers.get("accept", "")
    if accepts_html:
        context = {
            "request": request,
            "books": books,
            "stats": _stats(session),
        }
        return templates.TemplateResponse(request, "library.html", context)

    return JSONResponse(response_payload)


@app.get("/library/{book_id}")
async def book_detail(book_id: int, request: Request, session: Session = Depends(get_session)):
    details = _book_detail(session, book_id)
    if details is None:
        raise HTTPException(status_code=404, detail="Book not found.")

    response_payload = {
        "book": details["book"],
        "count": len(details["highlights"]),
        "highlights": details["highlights"],
    }

    accepts_html = "text/html" in request.headers.get("accept", "")
    if accepts_html:
        context = {
            "request": request,
            "book": details["book"],
            "highlights": details["highlights"],
            "stats": _stats(session),
        }
        return templates.TemplateResponse(request, "book_detail.html", context)

    return JSONResponse(response_payload)


@app.post("/import")
async def import_koreader(
    request: Request,
    file: UploadFile = File(...),
    session: Session = Depends(get_session),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Upload a KOReader JSON export.")

    payload = await _load_json_payload(file)
    books = parse_koreader_payload(payload)
    search_engine: SearchEngine = request.app.state.search_engine

    imported_highlights = 0
    skipped_duplicates = 0

    for parsed_book in books:
        book = _get_or_create_book(session, parsed_book)
        session.flush()

        existing_pairs = {
            (text, location)
            for text, location in session.exec(
                select(Highlight.text, Highlight.location).where(Highlight.book_id == book.id)
            ).all()
        }

        pending_highlights: list[ParsedHighlight] = []
        pending_documents: list[str] = []

        for parsed_highlight in parsed_book.highlights:
            key = (parsed_highlight.text, parsed_highlight.location)
            if key in existing_pairs:
                skipped_duplicates += 1
                continue

            existing_pairs.add(key)
            pending_highlights.append(parsed_highlight)
            pending_documents.append(_document_text(parsed_highlight.text, parsed_highlight.note))

        embeddings = search_engine.embed_documents(pending_documents)
        for parsed_highlight, embedding in zip(pending_highlights, embeddings):
            session.add(
                Highlight(
                    book_id=book.id,
                    text=parsed_highlight.text,
                    note=parsed_highlight.note,
                    chapter=parsed_highlight.chapter,
                    page=parsed_highlight.page,
                    location=parsed_highlight.location,
                    source_created_at=parsed_highlight.source_created_at,
                    embedding=embedding,
                )
            )
            imported_highlights += 1

    session.commit()
    return JSONResponse(
        {
            "books_processed": len(books),
            "highlights_imported": imported_highlights,
            "duplicates_skipped": skipped_duplicates,
        }
    )


@app.get("/search")
async def search(
    request: Request,
    query: str = Query(..., min_length=1),
    limit: int = Query(default=8, ge=1, le=50),
    session: Session = Depends(get_session),
):
    search_engine: SearchEngine = request.app.state.search_engine
    query_embedding = search_engine.embed_query(query)
    matches = _search_highlights(session, query_embedding, limit=limit)

    response_payload = {
        "query": query,
        "count": len(matches),
        "results": matches,
    }

    accepts_html = "text/html" in request.headers.get("accept", "")
    if accepts_html:
        context = {
            "request": request,
            "query": query,
            "results": matches,
            "stats": _stats(session),
            "import_result": None,
            "search_backend": search_engine.backend_name,
        }
        return templates.TemplateResponse(request, "index.html", context)

    return JSONResponse(response_payload)


def parse_koreader_payload(payload: Any) -> list[ParsedBook]:
    if isinstance(payload, dict):
        if isinstance(payload.get("books"), list):
            raw_items = payload["books"]
        elif isinstance(payload.get("documents"), list):
            raw_items = payload["documents"]
        elif isinstance(payload.get("items"), list):
            raw_items = payload["items"]
        else:
            raw_items = [payload]
    elif isinstance(payload, list):
        raw_items = payload
    else:
        raise HTTPException(status_code=400, detail="KOReader import expects a JSON object or list.")

    grouped_highlights: dict[tuple[str, str | None, str | None], ParsedBook] = {}
    parsed_books: list[ParsedBook] = []

    for raw_item in raw_items:
        if not isinstance(raw_item, dict):
            continue

        if _looks_like_highlight(raw_item):
            title = _first_string(
                raw_item.get("title"),
                raw_item.get("book_title"),
                raw_item.get("document_title"),
            ) or "Imported notes"
            author = _first_string(raw_item.get("author"), raw_item.get("authors"))
            source = _first_string(raw_item.get("source"), raw_item.get("path"), raw_item.get("filepath"))
            key = (title, author, source)
            parsed_book = grouped_highlights.setdefault(
                key,
                ParsedBook(title=title, author=author, source=source),
            )
            highlight = _parse_highlight(raw_item)
            if highlight is not None:
                parsed_book.highlights.append(highlight)
            continue

        parsed_books.extend(_parse_book_items(raw_item))

    parsed_books.extend(book for book in grouped_highlights.values() if book.highlights)
    parsed_books = [book for book in parsed_books if book.highlights]

    if not parsed_books:
        raise HTTPException(status_code=400, detail="No highlights were found in the KOReader JSON payload.")

    return parsed_books


def _parse_book_items(item: dict[str, Any]) -> list[ParsedBook]:
    nested_collection = item.get("books") or item.get("documents") or item.get("items")
    if isinstance(nested_collection, list) and nested_collection and not _looks_like_highlight(nested_collection[0]):
        books: list[ParsedBook] = []
        for nested_item in nested_collection:
            if isinstance(nested_item, dict):
                books.extend(_parse_book_items(nested_item))
        return books

    title = _first_string(
        item.get("title"),
        item.get("book_title"),
        item.get("document_title"),
        item.get("name"),
    ) or "Imported notes"
    author = _first_string(item.get("author"), item.get("authors"), item.get("creator"))
    source = _first_string(item.get("source"), item.get("path"), item.get("filepath"), item.get("filename"))
    raw_highlights = _first_list(
        item.get("highlights"),
        item.get("annotations"),
        item.get("entries"),
        item.get("notes"),
        item.get("bookmarks"),
    )

    if raw_highlights is None:
        return []

    parsed_book = ParsedBook(title=title, author=author, source=source)
    for raw_highlight in raw_highlights:
        if isinstance(raw_highlight, dict):
            highlight = _parse_highlight(raw_highlight)
        elif isinstance(raw_highlight, str):
            highlight = ParsedHighlight(text=_normalize_text(raw_highlight))
        else:
            highlight = None

        if highlight is not None and highlight.text:
            parsed_book.highlights.append(highlight)

    return [parsed_book] if parsed_book.highlights else []


def _parse_highlight(item: dict[str, Any]) -> ParsedHighlight | None:
    text = _normalize_text(
        _first_string(
            item.get("text"),
            item.get("highlight"),
            item.get("content"),
            item.get("quote"),
            item.get("excerpt"),
        )
    )
    if not text:
        return None

    return ParsedHighlight(
        text=text,
        note=_normalize_text(
            _first_string(item.get("note"), item.get("comment"), item.get("annotation"))
        )
        or None,
        chapter=_normalize_text(
            _first_string(item.get("chapter"), item.get("chapter_title"), item.get("section"))
        )
        or None,
        page=_parse_int(item.get("page"), item.get("page_number"), item.get("pageno")),
        location=_normalize_text(
            _first_string(
                item.get("location"),
                item.get("position"),
                item.get("pos"),
                item.get("page_label"),
            )
        )
        or None,
        source_created_at=_normalize_text(
            _first_string(
                item.get("created_at"),
                item.get("datetime"),
                item.get("timestamp"),
                item.get("date"),
            )
        )
        or None,
    )


def _get_or_create_book(session: Session, parsed_book: ParsedBook) -> Book:
    if parsed_book.source:
        book = session.exec(select(Book).where(Book.source == parsed_book.source)).first()
        if book is not None:
            return book

    query = select(Book).where(Book.title == parsed_book.title)
    if parsed_book.author is None:
        query = query.where(Book.author.is_(None))
    else:
        query = query.where(Book.author == parsed_book.author)

    book = session.exec(query).first()
    if book is not None:
        if parsed_book.source and not book.source:
            book.source = parsed_book.source
        return book

    book = Book(
        title=parsed_book.title,
        author=parsed_book.author,
        source=parsed_book.source,
    )
    session.add(book)
    return book


def _search_highlights(
    session: Session,
    query_embedding: list[float],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    best_matches: list[tuple[float, int, Highlight]] = []
    last_id = 0

    # Scan the table in batches so search stays predictable on a 1 GB Raspberry Pi.
    while True:
        batch = session.exec(
            select(Highlight)
            .where(Highlight.id > last_id)
            .where(Highlight.embedding.is_not(None))
            .order_by(Highlight.id)
            .limit(SEARCH_BATCH_SIZE)
        ).all()
        if not batch:
            break

        for highlight in batch:
            if not highlight.embedding:
                continue

            score = SearchEngine.cosine_similarity(query_embedding, highlight.embedding)
            candidate = (score, highlight.id or 0, highlight)
            if len(best_matches) < limit:
                heapq.heappush(best_matches, candidate)
            else:
                heapq.heappushpop(best_matches, candidate)

        last_id = batch[-1].id or last_id

    top_matches = sorted(best_matches, key=lambda item: item[0], reverse=True)

    book_ids = {highlight.book_id for _, _, highlight in top_matches}
    books = {
        book.id: book
        for book in session.exec(select(Book).where(Book.id.in_(book_ids))).all()
    } if book_ids else {}

    return [
        {
            "score": round(score, 4),
            "book_title": books.get(highlight.book_id).title if books.get(highlight.book_id) else "Unknown book",
            "author": books.get(highlight.book_id).author if books.get(highlight.book_id) else None,
            "text": highlight.text,
            "note": highlight.note,
            "chapter": highlight.chapter,
            "page": highlight.page,
            "location": highlight.location,
        }
        for score, _, highlight in top_matches
    ]


def _stats(session: Session) -> dict[str, int]:
    book_count = session.exec(select(func.count()).select_from(Book)).one()
    highlight_count = session.exec(select(func.count()).select_from(Highlight)).one()
    return {"books": int(book_count or 0), "highlights": int(highlight_count or 0)}


def _library_books(session: Session) -> list[dict[str, Any]]:
    rows = session.exec(
        select(Book, func.count(Highlight.id).label("highlight_count"))
        .outerjoin(Highlight, Highlight.book_id == Book.id)
        .group_by(Book.id, Book.title, Book.author, Book.source, Book.imported_at)
        .order_by(
            func.lower(Book.title),
            func.lower(func.coalesce(Book.author, "")),
        )
    ).all()

    return [
        {
            "id": book.id,
            "title": book.title,
            "author": book.author,
            "highlight_count": int(highlight_count or 0),
        }
        for book, highlight_count in rows
    ]


def _book_detail(session: Session, book_id: int) -> dict[str, Any] | None:
    book = session.exec(select(Book).where(Book.id == book_id)).first()
    if book is None:
        return None

    highlights = session.exec(
        select(Highlight)
        .where(Highlight.book_id == book.id)
        .order_by(Highlight.id)
    ).all()

    ordered_highlights = sorted(highlights, key=_highlight_chronology_key)
    return {
        "book": {
            "id": book.id,
            "title": book.title,
            "author": book.author,
            "highlight_count": len(highlights),
        },
        "highlights": [
            {
                "id": highlight.id,
                "text": highlight.text,
                "note": highlight.note,
                "chapter": highlight.chapter,
                "page": highlight.page,
                "location": highlight.location,
                "source_created_at": highlight.source_created_at,
            }
            for highlight in ordered_highlights
        ],
    }


def _highlight_chronology_key(highlight: Highlight) -> tuple[Any, ...]:
    parsed_created_at = _parse_source_created_at(highlight.source_created_at)
    location_order = _parse_int(highlight.location)
    return (
        parsed_created_at is None,
        parsed_created_at or datetime.max.replace(tzinfo=timezone.utc),
        highlight.page is None,
        highlight.page or 0,
        location_order is None,
        location_order or 0,
        highlight.id or 0,
    )


def _parse_source_created_at(value: str | None) -> datetime | None:
    cleaned = _normalize_text(value)
    if not cleaned:
        return None

    normalized = cleaned.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None

    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _document_text(text: str, note: str | None) -> str:
    note_text = _normalize_text(note)
    return text if not note_text else f"{text}\nNote: {note_text}"


async def _load_json_payload(file: UploadFile) -> Any:
    raw_bytes = await file.read()
    try:
        return json.loads(raw_bytes.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail="Invalid KOReader JSON file.") from exc


def _looks_like_highlight(item: dict[str, Any]) -> bool:
    return any(
        key in item
        for key in ("text", "highlight", "content", "quote", "excerpt")
    )


def _first_list(*values: Any) -> list[Any] | None:
    for value in values:
        if isinstance(value, list):
            return value
    return None


def _first_string(*values: Any) -> str | None:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, list):
            parts = [part.strip() for part in value if isinstance(part, str) and part.strip()]
            if parts:
                return ", ".join(parts)
    return None


def _normalize_text(value: str | None) -> str:
    return " ".join((value or "").split())


def _parse_int(*values: Any) -> int | None:
    for value in values:
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            match = re.search(r"\d+", value)
            if match:
                return int(match.group())
    return None


def configured_host() -> str:
    return os.getenv("ATELIER_HOST", DEFAULT_HOST).strip() or DEFAULT_HOST


def configured_port() -> int:
    raw_port = os.getenv("ATELIER_PORT", "").strip() or str(DEFAULT_PORT)
    try:
        port = int(raw_port)
    except ValueError as exc:
        raise RuntimeError("ATELIER_PORT must be an integer.") from exc

    if not 1 <= port <= 65535:
        raise RuntimeError("ATELIER_PORT must be between 1 and 65535.")

    return port


def configured_reload() -> bool:
    return os.getenv("ATELIER_RELOAD", "").strip().lower() in {"1", "true", "yes", "on"}


def run() -> None:
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=configured_host(),
        port=configured_port(),
        reload=configured_reload(),
    )


if __name__ == "__main__":
    run()
