#!/bin/bash
# Runs once, on the first start with an empty data volume (docker-entrypoint-initdb.d).
# Creates every database the stack uses and the two restricted roles of the chat service.
set -euo pipefail

: "${AGENT_PG_PASSWORD:?AGENT_PG_PASSWORD must be set}"
: "${CHAT_CHECKPOINTER_PASSWORD:?CHAT_CHECKPOINTER_PASSWORD must be set}"

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres \
     -v agent_pw="$AGENT_PG_PASSWORD" -v chat_pw="$CHAT_CHECKPOINTER_PASSWORD" <<'SQL'
-- nyc_crime            complaints, arrests, lookups, analytics views, predictions (backend)
-- nyc_crime_analytics  per-crime-type forecasts (airflow gold_ml/studio.py)
-- nyc_crime_chat       LangGraph checkpoints of the chat service
-- iceberg_catalog      Iceberg JDBC catalog (the lakehouse's table metadata)
-- mlflow, airflow      the services' own metadata
CREATE DATABASE nyc_crime;
CREATE DATABASE nyc_crime_analytics;
CREATE DATABASE iceberg_catalog;
CREATE DATABASE mlflow;
CREATE DATABASE airflow;

-- The chat service's SQL agent runs LLM-written queries as this role: SELECT only, and a
-- statement timeout so a bad query cannot hog the server.
CREATE ROLE ai_agent LOGIN PASSWORD :'agent_pw';
ALTER ROLE ai_agent SET statement_timeout = '15s';
ALTER ROLE ai_agent SET default_transaction_read_only = on;

-- The chat service's memory (LangGraph AsyncPostgresSaver creates its own tables).
CREATE ROLE chat_checkpointer LOGIN PASSWORD :'chat_pw';
CREATE DATABASE nyc_crime_chat OWNER chat_checkpointer;
SQL

for db in nyc_crime nyc_crime_analytics; do
  psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$db" <<SQL
CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS vector;
GRANT CONNECT ON DATABASE $db TO ai_agent;
GRANT USAGE ON SCHEMA public TO ai_agent;
-- Tables are created later by the pipeline and the backend, all as $POSTGRES_USER:
-- default privileges make each new table, view and materialized view readable by ai_agent.
ALTER DEFAULT PRIVILEGES FOR ROLE "$POSTGRES_USER" IN SCHEMA public
  GRANT SELECT ON TABLES TO ai_agent;
SQL
done
