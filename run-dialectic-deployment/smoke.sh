#!/usr/bin/env bash
# Smoke driver for the *classic* Hegelian Dialectic DSPy pipeline.
#
# NOTE (Phase 1): The active engine is now in ../Last Mile (Opus native emit_dialectic).
# This script and the classic pipeline live in the archive.
#
# To use:
#   cd ../archive/27-Dialectic_Deployment
#   ../Last Mile/run-dialectic-deployment/smoke.sh "your question"
#
# Or copy this smoke.sh next to the archived run_deployment.py if needed.
# It makes real API calls (OpenAI + Tavily). Keys come from the .env in the engine dir.

set -uo pipefail

# Resolve folder 27 root (two levels up from this script's .claude/skills/<name>/ dir).
SKILL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "$SKILL_DIR/../../.." && pwd)"
cd "$APP_DIR" || { echo "❌ cannot cd to app dir: $APP_DIR"; exit 2; }

QUESTION="${1:-Is remote work better than office work?}"

# 1. Preflight: keys must be present in .env (the script loads them itself).
if [ ! -f .env ]; then
  echo "❌ .env not found in $APP_DIR — need OPENAI_API_KEY and TAVILY_API_KEY"
  exit 2
fi
grep -q '^OPENAI_API_KEY=.' .env || { echo "❌ OPENAI_API_KEY missing/empty in .env"; exit 2; }
grep -q '^TAVILY_API_KEY=.' .env || { echo "⚠️  TAVILY_API_KEY missing in .env — antithesis web search will degrade"; }

echo "▶ Driving: python3 run_deployment.py --question \"$QUESTION\""
echo "  (real API calls; ~60-120s)"

OUT="$(timeout 240 python3 run_deployment.py --question "$QUESTION" 2>&1)"
RC=$?
echo "$OUT"

if [ $RC -ne 0 ]; then
  echo "❌ run_deployment.py exited with code $RC"
  exit 1
fi

# 2. Assert each Hegelian stage rendered.
fail=0
for marker in "[THESIS]" "[ANTITHESIS]" "AUFHEBUNG / SYNTHESIS" "[FINAL ANSWER]"; do
  if grep -qF "$marker" <<<"$OUT"; then
    echo "  ✓ stage present: $marker"
  else
    echo "  ✗ MISSING stage: $marker"
    fail=1
  fi
done

# 3. The error display path prints this banner — treat it as failure even on rc 0.
if grep -qF "❌ ERROR" <<<"$OUT"; then
  echo "❌ pipeline reported an internal error"
  fail=1
fi

if [ $fail -ne 0 ]; then
  echo "❌ SMOKE FAILED"
  exit 1
fi

echo "✅ SMOKE PASSED — full thesis→antithesis→aufhebung→answer chain rendered"
