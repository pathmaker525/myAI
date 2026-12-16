"""Research a public topic, learn a local ranking model and show cited excerpts."""
import argparse
import json
import sqlite3
import sys
import time
from contextlib import closing
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError

from relevance import INITIAL, improve, rank, terms
from sources import Document, PROVIDERS


def connect(path):
    """Keep local evidence and a history of accepted parameter sets together."""
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS documents(
            url TEXT PRIMARY KEY, title TEXT NOT NULL, provider TEXT NOT NULL,
            body TEXT NOT NULL, title_key TEXT UNIQUE, updated TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS models(
            version INTEGER PRIMARY KEY, weights TEXT NOT NULL,
            created TEXT NOT NULL, evaluation TEXT NOT NULL);
    """)
    return db


def current(db):
    """The first study starts from hand-set weights. Later runs resume locally."""
    row = db.execute("SELECT version, weights FROM models ORDER BY version DESC LIMIT 1").fetchone()
    return (row[0], tuple(json.loads(row[1]))) if row else (0, INITIAL)


def library(db):
    rows = db.execute("SELECT provider, url, title, body FROM documents ORDER BY url")
    return [Document(*row) for row in rows]


def ingest(db, documents):
    """Save new or changed passages, then train once for the whole batch.

    URL identifies updates. A normalized title also catches the same paper
    returned by different indexes. The first provider keeps attribution.
    A repeated identical search must not train again on unchanged evidence.
    """
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    changed = 0
    with db:
        for doc in documents:
            title_key = " ".join(terms(doc.title))
            if not title_key or len(doc.body) < 80:
                continue
            duplicate = db.execute("SELECT url FROM documents WHERE title_key=?",
                                   (title_key,)).fetchone()
            if duplicate and duplicate[0] != doc.url:
                continue
            # Bind every external value as data. The WHERE clause avoids
            # updating timestamps or replaying training on unchanged records.
            result = db.execute("""
                INSERT INTO documents(url,title,provider,body,title_key,updated)
                VALUES(?,?,?,?,?,?)
                ON CONFLICT(url) DO UPDATE SET title=excluded.title,
                  body=excluded.body, title_key=excluded.title_key, updated=excluded.updated
                WHERE documents.body != excluded.body OR documents.title != excluded.title
            """, (doc.url, doc.title, doc.provider, doc.body, title_key, now))
            changed += result.rowcount
        if not changed:
            return 0, "Library unchanged. Skipped training."
        version, weights = current(db)
        candidate, metrics = improve(weights, library(db))
        if candidate != weights:
            db.execute("INSERT INTO models VALUES(?,?,?,?)",
                       (version + 1, json.dumps(candidate), now, metrics))
            metrics += f" Accepted version {version + 1}."
        else:
            metrics += f" Retained version {version}."
    return changed, metrics


def collect(query, providers):
    """Contact each source once. A failed provider cannot erase local evidence."""
    documents, notices = [], []
    for name, provider in providers.items():
        try:
            batch = list(provider(query))
            documents.extend(batch)
            notices.append(f"{name} returned {len(batch)} records.")
        except HTTPError as exc:
            notices.append(f"{name} unavailable (HTTP {exc.code}).")
        except (OSError, HTTPException, ValueError, TypeError, KeyError, AttributeError) as exc:
            # Never include raw response bodies or search URLs in errors.
            notices.append(f"{name} unavailable ({type(exc).__name__}).")
    return documents, notices


def study(db, task, *, query=None, offline=False, limit=4, providers=None):
    """Run one research cycle. Offline queries never contact a provider."""
    search = query or " ".join(terms(task)[:12])
    if not terms(search):
        raise ValueError("Provide a topic with searchable words.")
    if not offline:
        print(f"Searching for {search!r}", flush=True)
        documents, notices = collect(search, PROVIDERS if providers is None else providers)
        for notice in notices:
            print(notice)
        changed, metrics = ingest(db, documents)
        print(f"{changed} new or changed documents. {metrics}")
    version, weights = current(db)
    records = library(db)
    # A shorter public query can broaden the search while the original
    # question still guides local ranking. Fall back to the public keywords
    # if the task description has no matches in the library.
    results = rank(task, records, weights, limit)
    if not results and query:
        results = rank(query, records, weights, limit)
    print(f"Local library: {len(records)} documents. Relevance model v{version}.")
    if not results:
        print("No matching evidence. Try a more specific --query or retry later.")
    for i, (_, doc, excerpt) in enumerate(results, start=1):
        date = db.execute("SELECT updated FROM documents WHERE url=?", (doc.url,)).fetchone()[0]
        print(f"\n[{i}] {doc.title} ({doc.provider}, stored {date[:10]})")
        print(f'    "{excerpt}"\n    {doc.url}')
    return results


def run(db, args):
    """Repeat in the foreground only when the user explicitly sets an interval."""
    completed = 0
    while True:
        hits = study(db, args.task, query=args.query, offline=args.offline, limit=args.limit)
        completed += 1
        if not args.every or (args.cycles and completed >= args.cycles):
            return 0 if hits else 1
        print(f"Next refresh in {args.every} minutes. Ctrl+C to stop.", flush=True)
        time.sleep(args.every * 60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", help="Public research question or topic")
    parser.add_argument("--query", help="Override the search terms sent to the three public APIs")
    parser.add_argument("--db", type=Path, default=Path(".study/library.sqlite3"))
    parser.add_argument("--limit", type=int, default=4, help="Number of excerpts (1-10)")
    parser.add_argument("--offline", action="store_true", help="Only search saved documents")
    parser.add_argument("--every", type=int, metavar="MINUTES", help="Repeat every 15+ minutes")
    parser.add_argument("--cycles", type=int, help="Stop after this many cycles with --every")
    args = parser.parse_args()
    if not 1 <= args.limit <= 10:
        parser.error("--limit must be between 1 and 10")
    if args.every is not None and (args.offline or args.every < 15):
        parser.error("--every requires online mode and an interval of at least 15 minutes")
    if args.cycles is not None and (not args.every or args.cycles < 1):
        parser.error("--cycles requires --every and a positive count")
    if args.query is not None and not terms(args.query):
        parser.error("--query requires searchable words")
    if not terms(args.query or args.task):
        parser.error("Provide a topic with searchable words")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        with closing(connect(args.db)) as db:
            return run(db, args)
    except KeyboardInterrupt:
        print("\nStudy stopped.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
