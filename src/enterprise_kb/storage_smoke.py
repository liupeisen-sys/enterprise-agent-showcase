"""Fail-closed end-to-end smoke for live Postgres/pgvector and Redis."""
from __future__ import annotations

import json
import os
import uuid

from .store import MODES, MemoryStore, PostgresStore, RedisState, load_corpus


def main() -> None:
    dsn = os.environ['KB_DATABASE_URL']
    redis = RedisState(os.environ['KB_REDIS_URL'])
    pg = PostgresStore(dsn)
    corpus = load_corpus()
    memory = MemoryStore(corpus)
    doc = next(item for item in corpus if item.get('tenant', 'demo') == 'demo' and 'analyst' in item.get('acl', ['viewer', 'analyst']))
    try:
        if not pg.ping() or not redis.ping():
            raise RuntimeError('PostgreSQL/pgvector or Redis is not ready')
        if pg.fingerprint() != memory.fingerprint():
            raise AssertionError('live corpus fingerprint differs from local fixture')
        with pg.pool.connection() as connection:
            versions = connection.execute("SELECT current_setting('server_version') AS postgres, extversion AS pgvector FROM pg_extension WHERE extname='vector'").fetchone()
            write_granted = connection.execute("SELECT has_table_privilege(current_user, 'kb_docs','INSERT') AS writable").fetchone()['writable']
            if write_granted:
                raise AssertionError('runtime PostgreSQL role must not have INSERT on corpus')
        redis.set('storage-smoke', (key := uuid.uuid4().hex), {'ready': True}, ttl=15)
        if redis.get('storage-smoke', key) != {'ready': True}:
            raise AssertionError('Redis TTL metadata did not round trip')
        if not 1 <= redis.client.ttl(redis._key('storage-smoke', key)) <= 15:
            raise AssertionError('Redis key has wrong TTL')
        checks = []
        for question in [doc['title'], doc['id']]:
            for mode in MODES:
                for role in ('analyst', 'viewer'):
                    expected = memory.search(question, mode=mode, limit=5, role=role)
                    actual = pg.search(question, mode=mode, limit=5, role=role)
                    if [v['id'] for v in expected] != [v['id'] for v in actual]:
                        raise AssertionError(f'Postgres/local rank parity mismatch for {mode}/{role}')
                    if any(role not in hit['acl'] or hit['tenant'] != 'demo' for hit in actual):
                        raise AssertionError('scope mismatch')
                    checks.append({'mode': mode, 'role': role, 'hits': len(actual)})
        if pg.search(doc['title'], tenant='not-a-demo-tenant'):
            raise AssertionError('unexpected results for tenant without corpus')
        print(json.dumps({
            'postgres': versions, 'redis_server_version': redis.client.info('server')['redis_version'],
            'redis_ttl_round_trip': True, 'rank_checks': checks,
            'runtime_read_only': True, 'corpus_fingerprint': pg.fingerprint(),
        }, indent=2))
    finally:
        pg.close()
        redis.close()


if __name__ == '__main__':
    main()
