#!/usr/bin/env bash
# Tests for sindexer-doctor's fleet coverage and its --repo mode.
#
# Runs the real script against a fake HOME with stubbed transport commands, so
# an expected repository without an index is proven to fail the doctor and to
# print its repair without touching the live stack.
#
# Usage: deploy/local/tests/sindexer-doctor-fleet.sh
#        TEST_BASH=/bin/bash deploy/local/tests/sindexer-doctor-fleet.sh

set -uo pipefail

DOCTOR="${SINDEXER_DOCTOR_UNDER_TEST:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/sindexer-doctor}"
STUBS="$(mktemp -d "${TMPDIR:-/tmp}/sindexer-doctor-fleet.XXXXXX")"
# shellcheck disable=SC2064  # expand $STUBS now: the trap must know it even after a failure
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1], ignore_errors=True)" "$STUBS"' EXIT
failures=0

fail() {
	printf 'FAIL %s\n' "$1"
	failures=$((failures + 1))
}

mk_stub() { # name, body
	mkdir -p "$STUBS/bin"
	printf '#!/usr/bin/env bash\n%s\n' "$2" >"$STUBS/bin/$1"
	chmod +x "$STUBS/bin/$1"
}

mk_stub launchctl "printf '4242\\t-\\tdev.resmp.sindexer-strix-embed-tunnel\\n4243\\t-\\tdev.resmp.sindexer-strix-milvus-tunnel\\n'"
mk_stub nc "exit 0"
mk_stub ssh "exit 0"
mk_stub du "echo 1"
mk_stub docker "echo running"
# curl: answer the embedding probe with 1536 dimensions and the health check
# with the pinned runtime, writing the body to -o like the real client.
# shellcheck disable=SC2016  # the stub body expands when the stub runs
mk_stub curl 'out=""
while [ $# -gt 0 ]; do
	case "$1" in
	-o) out="$2"; shift 2 ;;
	-*) [ "$1" = "-w" ] && { shift; printf "0.010000"; shift; continue; }
	     case "$1" in --max-time|-H|-d) shift 2 ;; *) shift ;; esac ;;
	*) url="$1"; shift ;;
	esac
done
case "$url" in
*/embeddings) jq -nc "{data:[{embedding:[range(0;1536) | 0]}]}" >"$out" ;;
*/health) printf "%s" "{\"model\":\"jina-code-embeddings-1.5b\",\"runtime\":\"cuda-mxfp4\",\"device\":\"NVIDIA GeForce RTX 5070 Laptop GPU\"}" ;;
esac
exit 0'

doctor() { # home, args...
	local home="$1"
	shift
	HOME="$home" PATH="$STUBS/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin" \
		"${TEST_BASH:-bash}" "$DOCTOR" "$@" 2>/dev/null
}

make_home() { # path
	local h="$1"
	mkdir -p "$h/.local/bin" "$h/.config/sindexer" "$h/repos/bare" "$h/repos/indexed/.sindexer" \
		"$h/repos/nocollection/.sindexer" "$h/repos/indexing"
	printf '{"collection_name":"c1"}' >"$h/repos/indexed/.sindexer/index-manifest.json"
	printf '{"collection_name":"gone"}' >"$h/repos/nocollection/.sindexer/index-manifest.json"
	cat >"$h/.local/bin/sindexer" <<'SINDEXER'
#!/usr/bin/env bash
case "${1:-}" in
status)
	case "${2##*/}" in
		indexed) printf '{"status":"completed","collection_exists":true}' ;;
		indexing) printf '{"status":"indexing","collection_exists":true}' ;;
		nocollection) printf '{"status":"missing_collection","collection_exists":false}' ;;
		*) printf '{"status":"failed","collection_exists":false}' ;;
	esac ;;
collections) printf '{"collections":[{"name":"c1","row_count":10}]}' ;;
search) printf '{"count":1,"results":[]}' ;;
*) exit 0 ;;
esac
SINDEXER
	chmod +x "$h/.local/bin/sindexer"
}

# --- --repo: one repository, in the fleet or not ----------------------------
H="$STUBS/home-repo"
make_home "$H"
out=$(doctor "$H" --repo "$H/repos/bare"); code=$?
[ "$code" -eq 2 ] || fail "--repo without an index exited $code, expected 2"
[ "$(printf '%s' "$out" | jq -r '.ok')" = "false" ] || fail "--repo without an index reported ok"
[ "$(printf '%s' "$out" | jq -r '.repair')" = "sindexer index $H/repos/bare" ] || fail "--repo repair is not the index command"
out=$(doctor "$H" --repo "$H/repos/indexed"); code=$?
[ "$code" -eq 0 ] && [ "$(printf '%s' "$out" | jq -r '.ok')" = "true" ] || fail "--repo on a completed index exited $code: $out"
out=$(doctor "$H" --repo "$H/repos/indexing"); code=$?
[ "$code" -eq 2 ] && case "$(printf '%s' "$out" | jq -r '.repair')" in wait:*) ;; *) fail "--repo on an indexing repository does not say to wait" ;; esac
out=$(doctor "$H" --repo "$H/repos/absent"); code=$?
[ "$code" -eq 2 ] || fail "--repo on a missing directory exited $code, expected 2"

# --- the fleet: an expected repository without an index fails the doctor ----
H="$STUBS/home-fleet"
make_home "$H"
printf '# one path per line\n%s\n%s\n' "$H/repos/bare" "$H/repos/indexed" >"$H/.config/sindexer/expected-repos"
out=$(doctor "$H" --json); code=$?
[ "$code" -eq 1 ] || fail "a fleet with an unindexed repository exited $code, expected 1 (degraded): $out"
[ "$(printf '%s' "$out" | jq -r '.status')" = "degraded" ] || fail "status is not degraded with an unindexed repository"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed_count')" = "1" ] || fail "unindexed_count is not 1"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed[0].repo')" = "bare" ] || fail "the unindexed repository is not named"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed[0].repair')" = "sindexer index $H/repos/bare" ] || fail "the fleet repair is not the index command"
text=$(doctor "$H")
case "$text" in
*"unindexed:"*"bare: no index manifest -> sindexer index $H/repos/bare"*) ;;
*) fail "the human report does not name the repository and its repair: $text" ;;
esac

# ... and a collection that left Milvus is reported with its own repair.
printf '%s\n%s\n' "$H/repos/indexed" "$H/repos/nocollection" >"$H/.config/sindexer/expected-repos"
out=$(doctor "$H" --json); code=$?
[ "$code" -eq 1 ] || fail "a fleet with a missing collection exited $code, expected 1"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed[0].repair')" = "sindexer update $H/repos/nocollection" ] || fail "a missing collection does not name sindexer update"

# ... while an indexed fleet is healthy and reports nothing to repair.
printf '%s\n' "$H/repos/indexed" >"$H/.config/sindexer/expected-repos"
out=$(doctor "$H" --json); code=$?
[ "$code" -eq 0 ] || fail "an indexed fleet exited $code, expected 0: $out"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed_count')" = "0" ] || fail "an indexed fleet reports an unindexed repository"
[ "$(printf '%s' "$out" | jq -r '.freshness.verified_current')" = "1" ] || fail "an indexed fleet does not verify its repository"

# --- the grounding tree is the authority for owned checkouts -----------------
# A checkout listed under own-org with a RESMP-DEV remote is expected to be
# indexed even when no list names it. A non-owned entry is not.
H="$STUBS/home-tree"
make_home "$H"
mkdir -p "$H/agent-grounding/grounding" "$H/agent-grounding/.sindexer" "$H/repos/vendored"
printf '{"collection_name":"c1"}' >"$H/agent-grounding/.sindexer/index-manifest.json"
{
	printf '# Agent grounding tree\n\n### own-org\n\n'
	printf -- '- bare — %s/repos/bare — https://github.com/RESMP-DEV/bare.git\n' "$H"
	printf -- '- indexed — %s/repos/indexed — git@github.com:RESMP-DEV/indexed.git\n' "$H"
	printf '\n### upstream\n\n'
	printf -- '- vendored — %s/repos/vendored — https://github.com/someone/vendored.git\n' "$H"
} >"$H/agent-grounding/grounding/tree.md"
out=$(doctor "$H" --json); code=$?
[ "$code" -eq 1 ] || fail "a tree-listed repository without an index exited $code, expected 1"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed_count')" = "1" ] || fail "the tree-listed unindexed repository is not the only one counted"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed[0].repair')" = "sindexer index $H/repos/bare" ] || fail "the tree-listed repair is not the index command"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.repo == "indexed")] | length')" = "1" ] || fail "a tree-listed indexed repository is not checked exactly once"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.repo == "vendored")] | length')" = "0" ] || fail "a non-owned tree entry was added to the fleet"

if [ "$failures" -eq 0 ]; then
	echo "sindexer-doctor fleet tests: pass"
else
	echo "sindexer-doctor fleet tests: $failures failure(s)"
	exit 1
fi
