"""ACL-filtered ranked retrieval with PostgreSQL/pgvector and a local parity adapter."""
from __future__ import annotations

import json
import hashlib
import math
import os
import re
import unicodedata
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np


MODES = ('bm25', 'symbol', 'vector', 'rrf')
CHANNELS = MODES[:3]
VECTOR_DIM = 32
LSA_COMPONENTS = 16
RRF_K = 20
_SYMBOL = re.compile(r'[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*')


def tokenize(value: str) -> list[str]:
    value = unicodedata.normalize('NFKC', value).casefold()
    terms = re.findall(r'[a-z0-9_]+', value)
    for run in re.findall(r'[\u3400-\u9fff]+', value):
        terms.extend(run)
        terms.extend(run[i:i + 2] for i in range(len(run) - 1))
    return terms


def symbols(value: str) -> set[str]:
    # Include full schema-qualified names and their components, never substrings.
    names = _SYMBOL.findall(unicodedata.normalize('NFKC', value).lower())
    return {item for name in names for item in (name, *name.split('.'))}


def load_corpus(path: str | Path | None = None) -> list[dict[str, Any]]:
    default = Path(__file__).resolve().parents[2] / 'data' / 'corpus.json'
    actual = Path(path or os.getenv('KB_CORPUS_PATH') or default)
    entries = json.loads(actual.read_text(encoding='utf-8'))
    if not isinstance(entries, list) or not entries:
        raise ValueError('corpus must be a nonempty JSON array')
    return entries


class DenseLSA:
    """16 components learned on documents only; padded to the 32-wide storage type."""

    def __init__(self, vocabulary: list[str], idf: np.ndarray, components: np.ndarray):
        self.vocabulary = vocabulary
        self.positions = {term: i for i, term in enumerate(vocabulary)}
        self.idf = idf
        self.components = components

    @classmethod
    def fit(cls, documents: list[list[str]]) -> DenseLSA:
        vocab = sorted({term for doc in documents for term in doc})
        positions = {term: i for i, term in enumerate(vocab)}
        frequency = Counter(term for document in documents for term in set(document))
        idf = np.array([math.log((1 + len(documents)) / (1 + frequency[t])) + 1 for t in vocab])
        matrix = np.zeros((len(documents), len(vocab)), dtype=np.float64)
        for i, doc in enumerate(documents):
            for term, tf in Counter(doc).items():
                matrix[i, positions[term]] = 1 + math.log(tf)
        matrix *= idf
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        components = np.zeros((len(vocab), VECTOR_DIM), dtype=np.float64)
        if matrix.size:
            _, singular, vt = np.linalg.svd(matrix, full_matrices=False)
            rank = min(LSA_COMPONENTS, int(np.count_nonzero(singular > singular[0] * 1e-10)))
            components[:, :rank] = vt[:rank].T
        return cls(vocab, idf, components)

    def encode(self, terms: list[str]) -> list[float] | None:
        counts = Counter(term for term in terms if term in self.positions)
        if not counts:
            return None
        indices = [self.positions[term] for term in counts]
        values = np.array([1 + math.log(tf) for tf in counts.values()]) * self.idf[indices]
        vector = values @ self.components[indices]
        norm = float(np.linalg.norm(vector))
        return (vector / norm).astype('float32').tolist() if norm > 1e-12 else None

    def snapshot(self) -> dict[str, Any]:
        return {'vocabulary': self.vocabulary, 'idf': self.idf.tolist(), 'components': self.components.tolist()}

    @classmethod
    def restore(cls, raw: dict[str, Any]) -> DenseLSA:
        return cls(raw['vocabulary'], np.array(raw['idf']), np.array(raw['components']).reshape(-1, VECTOR_DIM))


def _prepare(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    documents = []
    for entry in entries:
        doc = dict(entry)
        if any(not isinstance(doc.get(field), str) or not doc[field].strip() for field in ('id', 'title', 'text')):
            raise ValueError('each document requires nonempty id, title and text')
        doc.setdefault('tenant', 'demo')
        doc.setdefault('tables', [])
        doc.setdefault('kind', 'reference')
        doc.setdefault('acl', ['analyst', 'viewer'])
        doc.setdefault('symbols', [])
        if not isinstance(doc['tenant'], str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', doc['tenant']):
            raise ValueError('invalid tenant')
        for field in ('acl', 'tables', 'symbols'):
            if not isinstance(doc[field], list) or any(not isinstance(value, str) for value in doc[field]):
                raise ValueError(f'invalid {field}')
        if set(doc['acl']) - {'analyst', 'viewer'}:
            raise ValueError('invalid ACL role')
        key = (doc['tenant'], doc['id'])
        if key in seen:
            raise ValueError('duplicate tenant/document id')
        seen.add(key)
        documents.append(doc)
    return sorted(documents, key=lambda item: (item['tenant'], item['id']))


def _text_terms(doc: dict[str, Any]) -> list[str]:
    return tokenize(doc['title'] + '\n' + doc['text'])


def corpus_fingerprint(documents: list[dict[str, Any]], tenant: str = 'demo') -> str:
    entries = [doc for doc in _prepare(documents) if doc['tenant'] == tenant]
    content = json.dumps(entries, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def _doc_symbols(doc: dict[str, Any]) -> set[str]:
    return symbols(' '.join([doc['id'], *doc['tables'], *doc['symbols']]))


def _fuse(rankings: dict[str, list[tuple[str, float]]], limit: int) -> list[tuple[str, float, list[str]]]:
    scores: dict[str, float] = defaultdict(float)
    channels: dict[str, list[str]] = defaultdict(list)
    for channel, ranking in rankings.items():
        for rank, (identifier, _) in enumerate(ranking, start=1):
            scores[identifier] += 1.0 / (RRF_K + rank)
            channels[identifier].append(channel)
    return [(key, scores[key], channels[key]) for key in sorted(scores, key=lambda i: (-scores[i], i))[:limit]]


def _mode(mode: str, limit: int) -> tuple[tuple[str, ...], int]:
    if mode not in MODES or not 1 <= limit <= 100:
        raise ValueError('invalid mode or limit (1-100)')
    return (CHANNELS if mode == 'rrf' else (mode,)), max(20, limit * 4)


def _bounded(question: str) -> str:
    if not isinstance(question, str) or len(question) > 2000:
        raise ValueError('query must be text of at most 2000 characters')
    return question


def _hits(docs: dict[str, dict[str, Any]], rankings: dict[str, list[tuple[str, float]]], mode: str, limit: int) -> list[dict[str, Any]]:
    results = _fuse(rankings, limit) if mode == 'rrf' else [(i, score, [mode]) for i, score in rankings[mode][:limit]]
    return [{**deepcopy(docs[i]), 'score': score, 'channels': channels} for i, score, channels in results]


class _Scope:
    def __init__(self, docs: list[dict[str, Any]]):
        self.docs = {doc['id']: doc for doc in docs}
        matrix = [_text_terms(doc) for doc in docs]
        self.dense = DenseLSA.fit(matrix)
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        self.sym_index: dict[str, set[str]] = defaultdict(set)
        self.lengths = {}
        self.vectors = {}
        for doc, tokens in zip(docs, matrix, strict=True):
            key = doc['id']
            self.lengths[key] = len(tokens)
            vector = self.dense.encode(tokens)
            if vector is not None:
                self.vectors[key] = np.asarray(vector, dtype=np.float32)
            for term, tf in Counter(tokens).items():
                self.postings[term][key] = tf
            for symbol in _doc_symbols(doc):
                self.sym_index[symbol].add(key)
        self.avgdl = (sum(self.lengths.values()) / len(docs) if docs else 1.0) or 1.0

    def rank(self, channel: str, question: str, cap: int) -> list[tuple[str, float]]:
        scores: dict[str, float] = defaultdict(float)
        if channel == 'bm25':
            for token in sorted(set(tokenize(question))):
                posting = self.postings.get(token, {})
                df = len(posting)
                idf = math.log(1 + (len(self.docs) - df + 0.5) / (df + 0.5))
                for key, tf in posting.items():
                    scores[key] += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * self.lengths[key] / self.avgdl))
        elif channel == 'symbol':
            for term in symbols(question):
                for key in self.sym_index.get(term, ()):
                    scores[key] += 1.0
        else:
            qv = self.dense.encode(tokenize(question))
            if qv is not None:
                query = np.asarray(qv, dtype=np.float32)
                for key, vector in self.vectors.items():
                    score = float(np.dot(query, vector) / (np.linalg.norm(query) * np.linalg.norm(vector)))
                    if score > 1e-6:
                        scores[key] = round(score, 6)
        return sorted(((i, round(s, 6)) for i, s in scores.items()), key=lambda item: (-item[1], item[0]))[:cap]


class MemoryStore:
    backend = 'in-memory-parity'

    def __init__(self, documents: list[dict[str, Any]] | None = None):
        documents = _prepare(load_corpus() if documents is None else documents)
        self.documents = documents
        self.scopes: dict[tuple[str, str], _Scope] = {}
        for tenant in sorted({doc['tenant'] for doc in documents}):
            for role in ('analyst', 'viewer'):
                subset = [doc for doc in documents if doc['tenant'] == tenant and role in doc['acl']]
                self.scopes[tenant, role] = _Scope(subset)

    def search(self, question: str, mode: str = 'rrf', limit: int = 8, tenant: str = 'demo', role: str = 'analyst') -> list[dict[str, Any]]:
        channels, cap = _mode(mode, limit)
        question = _bounded(question)
        scope = self.scopes.get((tenant, role))
        if scope is None:
            return []
        return _hits(scope.docs, {ch: scope.rank(ch, question, cap) for ch in channels}, mode, limit)

    def ping(self) -> bool:
        return True

    def fingerprint(self, tenant: str = 'demo') -> str:
        return corpus_fingerprint(self.documents, tenant)


_BM25_SQL = '''
WITH visible AS MATERIALIZED (
    SELECT id, token_count FROM kb_docs WHERE tenant = %(tenant)s AND %(role)s = ANY(acl)
), params AS (
    SELECT COUNT(*)::float8 AS n, COALESCE(NULLIF(AVG(token_count)::float8, 0), 1) AS avgdl FROM visible
), matched AS (
    SELECT p.term, p.doc_id, p.tf, v.token_count,
           COUNT(*) OVER (PARTITION BY p.term)::float8 AS df
    FROM kb_postings p JOIN visible v ON p.doc_id = v.id
    WHERE p.tenant = %(tenant)s AND p.term = ANY(%(terms)s::text[])
)
SELECT doc_id AS id, ROUND(SUM(LN(1 + (n - df + 0.5) / (df + 0.5)) * tf * 2.5 /
    (tf + 1.5 * (0.25 + 0.75 * token_count / avgdl)) ORDER BY term COLLATE "C")::numeric, 6)::float8 AS score
FROM matched CROSS JOIN params GROUP BY doc_id ORDER BY score DESC, doc_id COLLATE "C" LIMIT %(cap)s
'''
_SYMBOL_SQL = '''
SELECT s.doc_id AS id, COUNT(*)::float8 AS score
FROM kb_symbols s JOIN kb_docs d ON s.tenant = d.tenant AND s.doc_id = d.id
WHERE s.tenant = %(tenant)s AND %(role)s = ANY(d.acl) AND s.symbol = ANY(%(terms)s::text[])
GROUP BY s.doc_id ORDER BY score DESC, s.doc_id COLLATE "C" LIMIT %(cap)s
'''
_VECTOR_SQL = '''
WITH similarities AS (
    SELECT e.doc_id AS id, 1 - (e.embedding <=> %(vec)s::vector) AS similarity
    FROM kb_embeddings e JOIN kb_docs d ON e.tenant = d.tenant AND e.doc_id = d.id
    WHERE e.tenant = %(tenant)s AND e.role = %(role)s AND %(role)s = ANY(d.acl)
)
SELECT id, ROUND(similarity::numeric, 6)::float8 AS score
FROM similarities WHERE similarity > 0.000001 ORDER BY score DESC, id COLLATE "C" LIMIT %(cap)s
'''


class PostgresStore:
    backend = 'postgresql-pgvector'

    def __init__(self, dsn: str):
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        self.pool = ConnectionPool(
            dsn, min_size=0, max_size=8, timeout=5, open=True,
            kwargs={'row_factory': dict_row, 'connect_timeout': 4},
        )

    def close(self) -> None:
        self.pool.close()

    def ping(self) -> bool:
        with self.pool.connection() as connection:
            return connection.execute("SELECT to_regclass('public.kb_docs') IS NOT NULL AND EXISTS (SELECT 1 FROM pg_extension WHERE extname='vector') AS ready").fetchone()['ready']

    def fingerprint(self, tenant: str = 'demo') -> str:
        with self.pool.connection() as connection:
            docs = [row['payload'] for row in connection.execute('SELECT payload FROM kb_docs WHERE tenant = %s', (tenant,))]
        return corpus_fingerprint(docs, tenant)

    def replace_tenant(self, entries: list[dict[str, Any]], tenant: str = 'demo') -> None:
        """Seed one tenant atomically; corpus and projection share one transaction."""
        from psycopg.types.json import Jsonb

        docs = _prepare(entries)
        if not docs or any(doc['tenant'] != tenant for doc in docs):
            raise ValueError('seed entries must belong to the target tenant')
        scopes = MemoryStore(docs).scopes
        with self.pool.connection() as connection, connection.transaction(), connection.cursor() as cur:
            cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s))', ('enterprise_kb_seed:' + tenant,))
            cur.execute('DELETE FROM kb_projection WHERE tenant = %s', (tenant,))
            cur.execute('DELETE FROM kb_docs WHERE tenant = %s', (tenant,))
            cur.executemany('INSERT INTO kb_docs (tenant,id,acl,token_count,payload) VALUES (%s,%s,%s,%s,%s)', [(tenant, d['id'], d['acl'], len(_text_terms(d)), Jsonb(d)) for d in docs])
            cur.executemany('INSERT INTO kb_postings VALUES (%s,%s,%s,%s)', [(tenant, d['id'], term, count) for d in docs for term, count in Counter(_text_terms(d)).items()])
            cur.executemany('INSERT INTO kb_symbols VALUES (%s,%s,%s)', [(tenant, d['id'], name) for d in docs for name in _doc_symbols(d)])
            for (_, role), scope in scopes.items():
                cur.execute('INSERT INTO kb_projection VALUES (%s,%s,%s)', (tenant, role, Jsonb(scope.dense.snapshot())))
                cur.executemany('INSERT INTO kb_embeddings VALUES (%s,%s,%s,%s::vector)', [(tenant, role, i, json.dumps(vector.tolist())) for i, vector in scope.vectors.items()])

    def search(self, question: str, mode: str = 'rrf', limit: int = 8, tenant: str = 'demo', role: str = 'analyst') -> list[dict[str, Any]]:
        channels, cap = _mode(mode, limit)
        question = _bounded(question)
        params = {'tenant': tenant, 'role': role, 'cap': cap}
        rankings: dict[str, list[tuple[str, float]]] = {channel: [] for channel in channels}
        with self.pool.connection() as connection, connection.transaction():
            # Keep rankings and hydration on one MVCC snapshot during reseeding.
            connection.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
            connection.execute("SET LOCAL statement_timeout = '3s'")
            for channel in channels:
                if channel == 'bm25':
                    args = {**params, 'terms': sorted(set(tokenize(question)))}
                    rows = connection.execute(_BM25_SQL, args) if args['terms'] else []
                elif channel == 'symbol':
                    args = {**params, 'terms': sorted(symbols(question))}
                    rows = connection.execute(_SYMBOL_SQL, args) if args['terms'] else []
                else:
                    projection = connection.execute('SELECT model FROM kb_projection WHERE tenant = %(tenant)s AND role = %(role)s', params).fetchone()
                    vec = DenseLSA.restore(projection['model']).encode(tokenize(question)) if projection else None
                    rows = connection.execute(_VECTOR_SQL, {**params, 'vec': json.dumps(vec)}) if vec is not None else []
                rankings[channel] = [(row['id'], float(row['score'])) for row in rows]
            ids = sorted({i for ranking in rankings.values() for i, _ in ranking})
            docs = {row['id']: row['payload'] for row in connection.execute(
                'SELECT id,payload FROM kb_docs WHERE tenant=%(tenant)s AND %(role)s=ANY(acl) AND id=ANY(%(ids)s::text[])',
                {**params, 'ids': ids},
            )} if ids else {}
            return _hits(docs, rankings, mode, limit)


class RedisState:
    """TTL cache for bounded, non-secret workflow metadata; not the source of truth."""
    def __init__(self, url: str):
        import redis

        self.client = redis.Redis.from_url(url, decode_responses=True, socket_connect_timeout=2, socket_timeout=2)

    @classmethod
    def from_env(cls) -> RedisState | None:
        url = os.getenv('KB_REDIS_URL')
        return cls(url) if url else None

    @staticmethod
    def _key(namespace: str, key: str) -> str:
        if any(not re.fullmatch(r'[a-zA-Z0-9_.-]{1,200}', part) for part in (namespace, key)):
            raise ValueError('invalid cache key')
        return f'kb:v3:{namespace}:{key}'

    def set(self, namespace: str, key: str, payload: Any, ttl: int = 900) -> None:
        content = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
        if not 1 <= ttl <= 86400 or len(content.encode()) > 16384:
            raise ValueError('invalid cache TTL or payload size')
        self.client.set(self._key(namespace, key), content, ex=ttl)

    def get(self, namespace: str, key: str) -> Any | None:
        content = self.client.get(self._key(namespace, key))
        return json.loads(content) if content is not None else None

    def ping(self) -> bool:
        return bool(self.client.ping())

    def close(self) -> None:
        self.client.close()


LocalStore = MemoryStore
PgStore = PostgresStore


def build_store(corpus_path: str | Path | None = None) -> MemoryStore | PostgresStore:
    dsn = os.getenv('KB_DATABASE_URL')
    return PostgresStore(dsn) if dsn else MemoryStore(load_corpus(corpus_path))
