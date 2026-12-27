#!/bin/sh
# Sourced by the official Postgres image at first initialization. Do not enable xtrace.
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
    --set=reader_password="$KB_POSTGRES_READER_PASSWORD" \
    --set=writer_password="$KB_POSTGRES_WRITER_PASSWORD" <<'SQL'
BEGIN;
CREATE ROLE kb_reader LOGIN PASSWORD :'reader_password';
CREATE ROLE kb_writer LOGIN PASSWORD :'writer_password';
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO kb_reader, kb_writer;
GRANT SELECT ON kb_docs, kb_postings, kb_symbols, kb_projection, kb_embeddings TO kb_reader, kb_writer;
GRANT INSERT, DELETE ON kb_docs, kb_postings, kb_symbols, kb_projection, kb_embeddings TO kb_writer;
COMMIT;
SQL
