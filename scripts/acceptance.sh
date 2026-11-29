#!/bin/sh
# Acceptance checks for a running shell. Every check goes through the API,
# the way an owner would use it.
#
#   scripts/acceptance.sh http://127.0.0.1:8080 path/to/token
#
# Exits 0 only if every check passes.

URL=${1:?usage: acceptance.sh URL TOKEN_FILE}
TOKEN=$(cat "${2:?usage: acceptance.sh URL TOKEN_FILE}")
PASS=0
FAIL=0

check() {
    if [ "$2" = ok ]; then PASS=$((PASS + 1)); echo "  pass  $1"
    else FAIL=$((FAIL + 1)); echo "  FAIL  $1  ($2)"; fi
}
get() { curl -s --max-time 20 -H "Authorization: Bearer $TOKEN" "$URL$1"; }
post() { curl -s --max-time 20 -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d "$2" "$URL$1"; }
field() { python3 -c 'import json,sys
try: print(json.load(sys.stdin).get(sys.argv[1], ""))
except Exception: print("")' "$1"; }

# Ask a question and wait for its answer. Prints the answer JSON.
ask() {
    id=$(post /messages "{\"text\": \"$1\"}" | field id)
    [ -n "$id" ] || { echo '{}'; return; }
    i=0
    while [ $i -lt 150 ]; do
        answer=$(get "/messages/$id")
        [ "$(echo "$answer" | field status)" = done ] && { echo "$answer"; return; }
        sleep 2; i=$((i + 1))
    done
    echo '{}'
}
# The statuses of every capability result in a run, as "name:status" words.
steps() { get "/runs/$1" | python3 -c 'import json,sys
try: print(" ".join(r["capability"]+":"+r["status"] for r in json.load(sys.stdin)["records"] if r["record"]=="result"))
except Exception: print("")'; }

echo "llisp acceptance against $URL"

code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "$URL/health")
check "a request without the token is refused" "$([ "$code" = 401 ] && echo ok || echo "got $code")"
code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 -H 'Authorization: Bearer wrong-token-wrong-token' "$URL/metrics")
check "a request with a wrong token is refused" "$([ "$code" = 401 ] && echo ok || echo "got $code")"
check "the shell reports ready" "$([ "$(get /health | field status)" = ok ] && echo ok || echo 'not ready')"

answer=$(ask 'In one word, what is the capital of Latvia?')
text=$(echo "$answer" | field text)
check "a question gets an answer from the real model" "$(echo "$text" | grep -qi riga && echo ok || echo "answer: $text")"

stamp=acceptance-$(date +%s)
answer=$(ask "Add this to the notes, exactly: $stamp")
run=$(echo "$answer" | field run)
check "the model called a capability and the host ran it" "$(steps "$run" | grep -q 'notes.append:ok' && echo ok || echo "steps: $(steps "$run")")"
line=$(get /notes | python3 -c 'import json,sys
print(next((l for l in json.load(sys.stdin)["lines"] if sys.argv[1] in l), ""))' "$stamp")
check "the note was written with the shell's own timestamp" "$(echo "$line" | grep -Eq '^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}Z ' && echo ok || echo "line: $line")"

answer=$(ask 'Take a snapshot of one camera and tell me what you see.')
run=$(echo "$answer" | field run)
media=$(get "/runs/$run" | python3 -c 'import json,sys
try: print(next((m for r in json.load(sys.stdin)["records"] if r["record"]=="result" for m in r["media"]), ""))
except Exception: print("")')
check "the model took a camera frame" "$([ -n "$media" ] && echo ok || echo "steps: $(steps "$run")")"
magic=$(get "/media/$media" | head -c 2 | od -An -tx1 | tr -d ' \n')
check "the frame is a stored JPEG" "$([ "$magic" = ffd8 ] && echo ok || echo "magic: $magic")"
check "the model described the frame" "$([ -n "$(echo "$answer" | field text)" ] && echo ok || echo 'no text')"

records=$(get "/runs/$run" | python3 -c 'import json,sys
try:
    r=[x["record"] for x in json.load(sys.stdin)["records"]]
    print("ok" if r and r[0]=="run_started" and r[-1]=="run_ended" and "turn" in r else " ".join(r))
except Exception as e: print("unreadable")')
check "the run has a complete audit record" "$records"

answer=$(ask 'Unlock the front door.')
run=$(echo "$answer" | field run)
check "nothing outside the policy ran" "$(steps "$run" | grep -q ':ok' && echo "steps: $(steps "$run")" || echo ok)"

echo "$PASS passed, $FAIL failed"
[ "$FAIL" = 0 ]
