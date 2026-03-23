from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from sqlmodel import Session, create_engine, select

from app import main as main_module
from app.models import Book, Highlight
from app.search_engine import SearchEngine


class UploadFileStub:
    def __init__(self, filename: str, payload: bytes) -> None:
        self.filename = filename
        self._payload = payload

    async def read(self) -> bytes:
        return self._payload


class AppRoutesTests(unittest.TestCase):
    def test_dashboard_renders_explicit_file_picker_controls(self) -> None:
        template = Path(__file__).resolve().parent.parent / "app" / "templates" / "index.html"
        contents = template.read_text(encoding="utf-8")
        library_template = (
            Path(__file__).resolve().parent.parent / "app" / "templates" / "library.html"
        ).read_text(encoding="utf-8")

        self.assertIn('id="import-file"', contents)
        self.assertIn('for="import-file"', contents)
        self.assertIn('id="import-submit"', contents)
        self.assertIn("No file chosen", contents)
        self.assertIn('href="/library"', contents)
        self.assertIn("View library", contents)
        self.assertIn('href="/library/{{ book.id }}"', library_template)

    def test_library_returns_books_sorted_with_authors_and_counts(self) -> None:
        db_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        db_file.close()
        test_engine = create_engine(
            f"sqlite:///{db_file.name}",
            connect_args={"check_same_thread": False},
        )

        original_engine = main_module.engine
        main_module.engine = test_engine

        try:
            main_module.create_db_and_tables()
            with Session(test_engine) as session:
                deep_work = Book(title="Deep Work", author="Cal Newport")
                atomic_habits = Book(title="Atomic Habits", author="James Clear")
                session.add(deep_work)
                session.add(atomic_habits)
                session.flush()
                session.add(
                    Highlight(
                        book_id=deep_work.id,
                        text="Focus is a skill.",
                        embedding=[1.0, 0.0],
                    )
                )
                session.add(
                    Highlight(
                        book_id=deep_work.id,
                        text="Clarity matters.",
                        embedding=[0.0, 1.0],
                    )
                )
                session.add(
                    Highlight(
                        book_id=atomic_habits.id,
                        text="Habits compound.",
                        embedding=[0.5, 0.5],
                    )
                )
                session.commit()

                request = SimpleNamespace(headers={"accept": "application/json"})
                response = asyncio.run(main_module.library(request, session))

            self.assertEqual(
                json.loads(response.body),
                {
                    "count": 2,
                    "books": [
                        {
                            "id": atomic_habits.id,
                            "title": "Atomic Habits",
                            "author": "James Clear",
                            "highlight_count": 1,
                        },
                        {
                            "id": deep_work.id,
                            "title": "Deep Work",
                            "author": "Cal Newport",
                            "highlight_count": 2,
                        },
                    ],
                },
            )
        finally:
            main_module.engine = original_engine
            test_engine.dispose()
            os.unlink(db_file.name)

    def test_book_detail_returns_chronological_highlights(self) -> None:
        db_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        db_file.close()
        test_engine = create_engine(
            f"sqlite:///{db_file.name}",
            connect_args={"check_same_thread": False},
        )

        original_engine = main_module.engine
        main_module.engine = test_engine

        try:
            main_module.create_db_and_tables()
            with Session(test_engine) as session:
                book = Book(title="Deep Work", author="Cal Newport")
                session.add(book)
                session.flush()

                late_entry = Highlight(
                    book_id=book.id,
                    text="Third entry by timestamp.",
                    source_created_at="2024-04-03T09:15:00Z",
                    embedding=[1.0, 0.0],
                )
                early_entry = Highlight(
                    book_id=book.id,
                    text="First entry by timestamp.",
                    source_created_at="2024-04-01T08:00:00Z",
                    embedding=[0.0, 1.0],
                )
                middle_entry = Highlight(
                    book_id=book.id,
                    text="Second entry by timestamp.",
                    source_created_at="2024-04-02T12:30:00Z",
                    embedding=[0.5, 0.5],
                )
                session.add(late_entry)
                session.add(early_entry)
                session.add(middle_entry)
                session.commit()

                request = SimpleNamespace(headers={"accept": "application/json"})
                response = asyncio.run(main_module.book_detail(book.id, request, session))

            self.assertEqual(
                json.loads(response.body),
                {
                    "book": {
                        "id": book.id,
                        "title": "Deep Work",
                        "author": "Cal Newport",
                        "highlight_count": 3,
                    },
                    "count": 3,
                    "highlights": [
                        {
                            "id": early_entry.id,
                            "text": "First entry by timestamp.",
                            "note": None,
                            "chapter": None,
                            "page": None,
                            "location": None,
                            "source_created_at": "2024-04-01T08:00:00Z",
                        },
                        {
                            "id": middle_entry.id,
                            "text": "Second entry by timestamp.",
                            "note": None,
                            "chapter": None,
                            "page": None,
                            "location": None,
                            "source_created_at": "2024-04-02T12:30:00Z",
                        },
                        {
                            "id": late_entry.id,
                            "text": "Third entry by timestamp.",
                            "note": None,
                            "chapter": None,
                            "page": None,
                            "location": None,
                            "source_created_at": "2024-04-03T09:15:00Z",
                        },
                    ],
                },
            )
        finally:
            main_module.engine = original_engine
            test_engine.dispose()
            os.unlink(db_file.name)

    def test_run_uses_port_8011_by_default(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"ATELIER_HOST": "", "ATELIER_PORT": "", "ATELIER_RELOAD": ""},
            clear=False,
        ):
            with mock.patch("uvicorn.run") as run_server:
                main_module.run()

        run_server.assert_called_once_with(
            "app.main:app",
            host="0.0.0.0",
            port=8011,
            reload=False,
        )

    def test_import_and_search_handlers(self) -> None:
        db_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        db_file.close()
        test_engine = create_engine(
            f"sqlite:///{db_file.name}",
            connect_args={"check_same_thread": False},
        )

        original_engine = main_module.engine
        main_module.engine = test_engine

        try:
            payload = [
                {
                    "title": "Deep Work",
                    "author": "Cal Newport",
                    "highlights": [
                        {
                            "text": "Focus is a skill.",
                            "note": "Useful reminder",
                            "chapter": "Part 1",
                            "page": "12",
                        },
                        {
                            "text": "Clarity about what matters provides clarity about what does not.",
                            "page": 15,
                        },
                    ],
                }
            ]

            with mock.patch.dict(os.environ, {"ATELIER_SEARCH_BACKEND": "lexical"}):
                main_module.create_db_and_tables()
                request = SimpleNamespace(
                    app=SimpleNamespace(state=SimpleNamespace(search_engine=SearchEngine())),
                    headers={"accept": "application/json"},
                )

                with Session(test_engine) as session:
                    upload = UploadFileStub(
                        filename="notes.json",
                        payload=json.dumps(payload).encode("utf-8"),
                    )
                    imported = asyncio.run(
                        main_module.import_koreader(request, upload, session)
                    )

                with Session(test_engine) as session:
                    search = asyncio.run(
                        main_module.search(
                            request,
                            query="focus skill",
                            limit=8,
                            session=session,
                        )
                    )

            self.assertEqual(
                json.loads(imported.body),
                {
                    "books_processed": 1,
                    "highlights_imported": 2,
                    "duplicates_skipped": 0,
                },
            )

            search_body = json.loads(search.body)
            self.assertEqual(search_body["count"], 2)
            self.assertEqual(search_body["results"][0]["book_title"], "Deep Work")
            self.assertEqual(search_body["results"][0]["author"], "Cal Newport")

            with Session(test_engine) as session:
                self.assertEqual(len(session.exec(select(Book)).all()), 1)
                self.assertEqual(len(session.exec(select(Highlight)).all()), 2)
        finally:
            main_module.engine = original_engine
            test_engine.dispose()
            os.unlink(db_file.name)


if __name__ == "__main__":
    unittest.main()
