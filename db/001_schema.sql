BEGIN;
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS kb_docs (
  tenant text NOT NULL,
  id text NOT NULL,
  acl text[] NOT NULL CHECK (acl <@ ARRAY['viewer','analyst']::text[]),
  token_count integer NOT NULL CHECK (token_count >= 0),
  payload jsonb NOT NULL,
  PRIMARY KEY (tenant, id)
);

CREATE TABLE IF NOT EXISTS kb_postings (
  tenant text NOT NULL,
  doc_id text NOT NULL,
  term text NOT NULL,
  tf integer NOT NULL CHECK (tf > 0),
  PRIMARY KEY (tenant, term, doc_id),
  FOREIGN KEY (tenant, doc_id) REFERENCES kb_docs(tenant, id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS kb_postings_doc ON kb_postings(tenant, doc_id);

CREATE TABLE IF NOT EXISTS kb_symbols (
  tenant text NOT NULL,
  doc_id text NOT NULL,
  symbol text NOT NULL,
  PRIMARY KEY (tenant, symbol, doc_id),
  FOREIGN KEY (tenant, doc_id) REFERENCES kb_docs(tenant, id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS kb_symbols_doc ON kb_symbols(tenant, doc_id);

CREATE TABLE IF NOT EXISTS kb_projection (
  tenant text NOT NULL,
  role text NOT NULL CHECK (role IN ('analyst','viewer')),
  model jsonb NOT NULL,
  PRIMARY KEY (tenant, role)
);

CREATE TABLE IF NOT EXISTS kb_embeddings (
  tenant text NOT NULL,
  role text NOT NULL,
  doc_id text NOT NULL,
  embedding vector(32) NOT NULL,
  PRIMARY KEY (tenant, role, doc_id),
  FOREIGN KEY (tenant, doc_id) REFERENCES kb_docs(tenant, id) ON DELETE CASCADE,
  FOREIGN KEY (tenant, role) REFERENCES kb_projection(tenant, role) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS kb_embeddings_doc ON kb_embeddings(tenant, doc_id);
COMMIT;
