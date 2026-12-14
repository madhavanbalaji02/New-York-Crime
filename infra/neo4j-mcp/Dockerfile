# Neo4j Cypher MCP server, the chat service's only way into Neo4j. Started with --read-only:
# the write tool is not registered, and every query is EXPLAINed first and refused if it
# would write, then run with READ routing.
FROM python:3.12-slim

RUN pip install --no-cache-dir mcp-neo4j-cypher==0.6.0 \
    && useradd --system --uid 10001 mcp
USER mcp
EXPOSE 8000
CMD ["mcp-neo4j-cypher", "--transport", "http", "--server-host", "0.0.0.0", \
     "--server-port", "8000", "--server-path", "/mcp/", "--read-only", \
     "--allowed-hosts", "neo4j-mcp,localhost,127.0.0.1", "--read-timeout", "30"]
