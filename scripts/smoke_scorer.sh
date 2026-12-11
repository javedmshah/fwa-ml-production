#!/usr/bin/env bash
# Smoke test for the Docker scorer: health, ranked top 20, single provider, latency p95.
# Usage: bash scripts/smoke_scorer.sh http://localhost:8080
set -euo pipefail
URL=${1:-http://localhost:8080}

for i in $(seq 1 30); do
  if curl -fsS "$URL/health" > /dev/null 2>&1; then break; fi
  sleep 1
done
echo "== /health"; curl -fsS "$URL/health"; echo

echo "== /recommendations?limit=20 (first 3 rows)"
BODY=$(curl -fsS "$URL/recommendations?limit=20")
python3 - "$BODY" <<'PY'
import json, sys
b = json.loads(sys.argv[1])
recs = b["recommendations"]
assert len(recs) == 20, "expected 20 recommendations"
scores = [r["risk_score"] for r in recs]
assert scores == sorted(scores, reverse=True), "not sorted by score"
assert all(r["model_version"] and r["score_semantics"] for r in recs), "missing trace fields"
print(json.dumps(recs[:3], indent=1))
print("request_id", b["request_id"], "providers_scored", b["providers_scored"])
open("/tmp/first_provider", "w").write(recs[0]["provider_id"])
PY

echo "== /recommend/{provider_id}"
curl -fsS "$URL/recommend/$(cat /tmp/first_provider)"; echo

echo "== latency over 100 requests"
for i in $(seq 1 100); do curl -fsS -o /dev/null -w "%{time_total}\n" "$URL/recommendations?limit=20"; done \
  | sort -n | awk '{a[NR]=$1} END {printf "p50 %.1f ms, p95 %.1f ms (limit 800 ms)\n", a[int(NR*0.5)]*1000, a[int(NR*0.95)]*1000;
                                   if (a[int(NR*0.95)] > 0.8) exit 1}'
echo "SMOKE TEST PASSED"
