"""Developer-only idempotent corpus loading; no write credentials in the API."""
from __future__ import annotations

import os
from collections import Counter

from .store import PostgresStore, load_corpus


def main() -> None:
    dsn = os.getenv('KB_SEED_DATABASE_URL')
    if not dsn:
        raise SystemExit('Set KB_SEED_DATABASE_URL to a PostgreSQL corpus writer DSN.')
    corpus = load_corpus()
    count = Counter(doc.get('tenant', 'demo') for doc in corpus)
    store = PostgresStore(dsn)
    try:
        if not store.ping():
            raise SystemExit('Apply db/001_schema.sql before seeding.')
        for tenant, size in sorted(count.items()):
            store.replace_tenant([doc for doc in corpus if doc.get('tenant', 'demo') == tenant], tenant)
            print(f'Seeded {size} documents for scope {tenant}.')
    finally:
        store.close()


if __name__ == '__main__':
    main()
