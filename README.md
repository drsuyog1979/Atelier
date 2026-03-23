# Atelier

Semantic search for KOReader highlights, built with FastAPI, SQLite, and a single local search backend.

## Run

Create or reuse a virtualenv, then install the base app dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Start the app:

```bash
python3 -m app
```

This uses `0.0.0.0:8011` by default. Open it at `http://localhost:8011` from the same machine, or use your forwarded port URL if this workspace is remote. Override the bind settings with `ATELIER_HOST` and `ATELIER_PORT`, and enable auto-reload when needed with `ATELIER_RELOAD=1`:

```bash
ATELIER_RELOAD=1 python3 -m app
```

By default, Atelier will try to use a local `sentence-transformers` backend when it is available and safe to import. If that backend is missing or crashes during probing, the app falls back to a deterministic lexical search backend automatically.

## Optional semantic backend

Install the transformer stack only if you want local embedding search:

```bash
python3 -m pip install -r requirements-semantic.txt
```

If you want to force the lightweight fallback backend, set:

```bash
ATELIER_SEARCH_BACKEND=lexical
```

## Tests

Run the current test suite with:

```bash
ATELIER_SEARCH_BACKEND=lexical python3 -m unittest discover -s tests -v
```
