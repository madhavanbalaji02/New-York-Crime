"""Dev SSE client for the chat API. Runs inside the rag container (no extra deps):

    sudo docker exec -i nyc_crime_rag python - <thread_id> "question" ["follow-up" ...] < rag/scripts/ask.py
"""
import json
import sys
import time
import urllib.request

thread = sys.argv[1]
for q in sys.argv[2:]:
    t0 = time.time()
    req = urllib.request.Request("http://localhost:8000/rag-api/chat", method="POST",
        data=json.dumps({"message": q, "thread_id": thread, "user_id": "devtest-user-01"}).encode(),
        headers={"Content-Type": "application/json"})
    print(f"\n=== Q: {q}")
    answer, event, first_token = "", None, None
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            line = raw.decode().rstrip("\n")
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if event == "token":
                    first_token = first_token or time.time() - t0
                    answer += data
                elif event == "status":
                    print(f"  [{time.time()-t0:5.1f}s] status {data['step']}")
                elif event == "table":
                    print(f"  table: {len(data['rows'])} rows, cols {data['columns']}, first {str(data['rows'][:2])[:150]}")
                elif event == "chart":
                    e = data["encoding"]; print(f"  chart: {data['mark']['type']} x={e.get('x',{}).get('field')} y={e.get('y',{}).get('field')} title={data.get('title')!r}")
                elif event == "query":
                    print(f"  query ({data['language']}): " + data["text"].replace("\n", " ")[:400])
                else:
                    print(f"  {event}: {data}")
    print(f"  ANSWER (first token {first_token or 0:.1f}s, total {time.time()-t0:.1f}s):\n    " + answer.strip().replace("\n", "\n    "))
