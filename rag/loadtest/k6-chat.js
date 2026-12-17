// k6 version of the health + concurrent-questions scenarios, for anyone with k6 installed.
// NOT run in this repository's measurements (k6 was not available); loadtest/run.py was.
//
//   k6 run -e BASE=http://127.0.0.1:8765 rag/loadtest/k6-chat.js
//
// Point it only at the local harness (loadtest/harness.py) or a private staging instance:
// against a real deployment every question spends model quota.
import http from 'k6/http'
import { check } from 'k6'
import { Trend, Rate } from 'k6/metrics'

const BASE = __ENV.BASE || 'http://127.0.0.1:8765'
if (!/^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?$/.test(BASE) && !__ENV.ALLOW_REMOTE) {
  throw new Error(`refusing non-local target ${BASE}; set ALLOW_REMOTE=1 for a private staging host`)
}

const answered = new Rate('answered')
const refusedWithRetryAfter = new Rate('refused_with_retry_after')
const askMs = new Trend('ask_ms', true)

export const options = {
  scenarios: {
    health: { executor: 'constant-vus', vus: 10, duration: '20s', exec: 'health' },
    questions: {
      executor: 'ramping-vus', startVUs: 1, exec: 'ask', startTime: '20s',
      stages: [{ duration: '20s', target: 8 }, { duration: '30s', target: 8 }, { duration: '10s', target: 0 }],
    },
  },
  thresholds: {
    'http_req_duration{scenario:health}': ['p(95)<250'], // target, not a result
    refused_with_retry_after: ['rate==1'],
  },
}

export function health() {
  const r = http.get(`${BASE}/rag-api/health/live`)
  check(r, { 'live 200': (x) => x.status === 200 })
}

export function ask() {
  const thread = `loadtest-k6${__VU}x${__ITER}`.padEnd(16, '0')
  const r = http.post(`${BASE}/rag-api/chat`,
    JSON.stringify({ message: `How many robberies in 2024? vu ${__VU}`, thread_id: thread }),
    { headers: { 'Content-Type': 'application/json' }, timeout: '90s' })
  askMs.add(r.timings.duration)
  if (r.status === 200) {
    answered.add(r.body.includes('"outcome": "answered"'))
  } else if (r.status === 429 || r.status === 503) {
    refusedWithRetryAfter.add(Boolean(r.headers['Retry-After']))
  }
}
