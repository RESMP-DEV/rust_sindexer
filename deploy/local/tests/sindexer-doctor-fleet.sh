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
# shellcheck disable=SC2016  # stub body must expand when the stub runs
mk_stub ssh 'case "$*" in
*"docker compose ps"*)
	printf "%s\\n" "{\"Service\":\"etcd\",\"State\":\"running\"}" \
		"{\"Service\":\"minio\",\"State\":\"running\"${COMPOSE_MINIO_HEALTH:+,\"Health\":\"${COMPOSE_MINIO_HEALTH}\"}}"
	if [ -n "${COMPOSE_DUPLICATE_ETCD:-}" ]; then
		printf "%s\\n" "{\"Service\":\"etcd\",\"State\":\"running\"}"
	fi
	if [ -z "${COMPOSE_OMIT_STANDALONE:-}" ]; then
		if [ -n "${COMPOSE_PREFIXED_STANDALONE_NAME:-}" ]; then
			printf "%s\\n" "{\"Name\":\"sindexer-stack-standalone\",\"State\":\"running\"}"
		else
			printf "%s\\n" "{\"Service\":\"standalone\",\"State\":\"running\"}"
		fi
	fi
	;;
esac
exit 0'
mk_stub du "echo 1"
# curl: answer the embedding probe with 1536 dimensions and the health check
# curl: answer the embedding probe with 1536 dimensions and the health check
# with the pinned runtime, writing the body to -o like the real client.
CURL_LOG="$STUBS/curl.calls"
export CURL_LOG
mkdir -p "$STUBS/bin"
cat >"$STUBS/bin/curl" <<'CURL'
printf '%s\n' "$*" >>"${CURL_LOG:?}"
out=""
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
exit 0
CURL
chmod +x "$STUBS/bin/curl"

doctor() { # home, args...
	local home="$1"
	shift
	# The stubs stay ahead of the directories the doctor prepends, so an
	# installed curl cannot shadow them; the doctor's prepend hook keeps that
	# true after it rewrites PATH.
	HOME="$home" SINDEXER_DOCTOR_PATH_PREPEND="$STUBS/bin" \
		PATH="$STUBS/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin" \
		"${TEST_BASH:-bash}" "$DOCTOR" "$@" 2>"${DOCTOR_ERR:-/dev/null}"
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

make_clean_home() { # path: one indexed repository, no unindexed entries
	local h="$1"
	mkdir -p "$h/.local/bin" "$h/.config/sindexer" "$h/repos/indexed/.sindexer"
	printf '{"collection_name":"c1"}' >"$h/repos/indexed/.sindexer/index-manifest.json"
	cat >"$h/.local/bin/sindexer" <<'SINDEXER'
#!/usr/bin/env bash
case "${1:-}" in
status) printf '{"status":"completed","collection_exists":true}' ;;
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
[ "$(printf '%s' "$out" | jq -r '.repair')" = "sindexer index '$H/repos/bare'" ] || fail "--repo repair is not the index command"
out=$(doctor "$H" --repo "$H/repos/indexed"); code=$?
[ "$code" -eq 0 ] && [ "$(printf '%s' "$out" | jq -r '.ok')" = "true" ] || fail "--repo on a completed index exited $code: $out"
out=$(doctor "$H" --repo "$H/repos/indexing"); code=$?
[ "$code" -eq 2 ] || fail "--repo on an indexing repository exited $code, expected 2"
case "$(printf '%s' "$out" | jq -r '.repair')" in
wait:*) ;;
*) fail "--repo on an indexing repository does not say to wait" ;;
esac
out=$(doctor "$H" --repo "$H/repos/absent"); code=$?
[ "$code" -eq 2 ] || fail "--repo on a missing directory exited $code, expected 2"

# ... with a trailing slash the repository is still named.
out=$(doctor "$H" --repo "$H/repos/bare/"); code=$?
[ "$code" -eq 2 ] || fail "--repo with a trailing slash exited $code, expected 2"
[ "$(printf '%s' "$out" | jq -r '.repo')" = "bare" ] || fail "--repo with a trailing slash lost the repository name"

# ... and a path with a space yields a repair that is still one command.
mkdir -p "$H/repos/with space"
out=$(doctor "$H" --repo "$H/repos/with space"); code=$?
[ "$code" -eq 2 ] || fail "--repo on a path with a space exited $code, expected 2"
[ "$(printf '%s' "$out" | jq -r '.repair')" = "sindexer index '$H/repos/with space'" ] || fail "--repo does not shell-quote a path with a space"

# ... and an answer it cannot read is unknown, never "no index".
mkdir -p "$H/repos/silent"
# shellcheck disable=SC2016  # this writes the stub's source, not a value to expand
printf '#!/usr/bin/env bash\ncase "${1:-}" in status) exit 0 ;; esac\nexit 0\n' >"$H/.local/bin/sindexer"
chmod +x "$H/.local/bin/sindexer"
out=$(doctor "$H" --repo "$H/repos/silent"); code=$?
[ "$code" -eq 2 ] || fail "--repo with no status answer exited $code, expected 2"
[ "$(printf '%s' "$out" | jq -r '.status')" = "unknown" ] || fail "--repo with no status answer is not reported unknown"
[ "$(printf '%s' "$out" | jq -r '.collection_exists')" = "null" ] || fail "--repo with no status answer claims a collection state"
case "$(printf '%s' "$out" | jq -r '.repair')" in
"sindexer index"*) fail "--repo with no status answer recommends an index run" ;;
esac

# ... and a missing wrapper is unknown too.
python3 -c 'import pathlib, sys; pathlib.Path(sys.argv[1]).unlink()' "$H/.local/bin/sindexer"
out=$(doctor "$H" --repo "$H/repos/indexed"); code=$?
[ "$code" -eq 2 ] || fail "--repo without the wrapper exited $code, expected 2"
[ "$(printf '%s' "$out" | jq -r '.status')" = "unknown" ] || fail "--repo without the wrapper is not reported unknown"

# ... and a completed repository whose collection probe did not answer is not reindexed.
H="$STUBS/home-probe"
make_home "$H"
cat >"$H/.local/bin/sindexer" <<'SINDEXER'
#!/usr/bin/env bash
case "${1:-}:${2##*/}" in
status:completed) printf '{"status":"completed"}' ;;
status:nocollection) printf '{"status":"missing_collection","collection_exists":false}' ;;
status:*) printf '{"status":"indexing","collection_exists":true}' ;;
collections) printf '{"collections":[{"name":"c1","row_count":10}]}' ;;
search) printf '{"count":1,"results":[]}' ;;
esac
SINDEXER
chmod +x "$H/.local/bin/sindexer"
mkdir -p "$H/repos/completed"
out=$(doctor "$H" --repo "$H/repos/completed"); code=$?
[ "$code" -eq 2 ] || fail "--repo on a completed index with a silent probe exited $code, expected 2"
[ "$(printf '%s' "$out" | jq -r '.status')" = "completed" ] || fail "--repo lost the completed status"
[ "$(printf '%s' "$out" | jq -r '.collection_exists')" = "null" ] || fail "--repo invented a collection state for a silent probe"
case "$(printf '%s' "$out" | jq -r '.repair')" in
"sindexer index"*) fail "--repo tells a completed repository to reindex" ;;
esac
out=$(doctor "$H" --repo "$H/repos/nocollection")
[ "$(printf '%s' "$out" | jq -r '.repair')" = "sindexer update '$H/repos/nocollection'" ] || fail "--repo does not recommend sindexer update for a missing collection"

# --- the fleet: an expected repository without an index fails the doctor ----
H="$STUBS/home-fleet"
make_home "$H"
printf '# one path per line\n%s\n%s\n' "$H/repos/bare" "$H/repos/indexed" >"$H/.config/sindexer/expected-repos"
out=$(doctor "$H" --json); code=$?
[ "$code" -eq 1 ] || fail "a fleet with an unindexed repository exited $code, expected 1 (degraded): $out"
[ "$(printf '%s' "$out" | jq -r '.status')" = "degraded" ] || fail "status is not degraded with an unindexed repository"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed_count')" = "1" ] || fail "unindexed_count is not 1"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed[0].repo')" = "bare" ] || fail "the unindexed repository is not named"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed[0].repair')" = "sindexer index '$H/repos/bare'" ] || fail "the fleet repair is not the index command"
text=$(doctor "$H")
case "$text" in
*"unindexed:"*"bare: no index manifest -> sindexer index '$H/repos/bare"*) ;;
*) fail "the human report does not name the repository and its repair: $text" ;;
esac

# ... and a collection that left Milvus is reported with its own repair.
printf '%s\n%s\n' "$H/repos/indexed" "$H/repos/nocollection" >"$H/.config/sindexer/expected-repos"
out=$(doctor "$H" --json); code=$?
[ "$code" -eq 1 ] || fail "a fleet with a missing collection exited $code, expected 1"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed[0].repair')" = "sindexer update '$H/repos/nocollection'" ] || fail "a missing collection does not name sindexer update"

# --- a declared path is normalized, refused, or reported, never dropped --------
H="$STUBS/home-declared"
make_home "$H"
mkdir -p "$H/repos/gone.unused"
python3 -c 'import pathlib, sys; pathlib.Path(sys.argv[1]).unlink()' "$H/.local/bin/sindexer"
cat >"$H/.local/bin/sindexer" <<'SINDEXER'
#!/usr/bin/env bash
case "${1:-}" in
status) printf '{"status":"completed","collection_exists":true}' ;;
collections) printf '{"collections":[{"name":"c1","row_count":10}]}' ;;
search) printf '{"count":1,"results":[]}' ;;
esac
SINDEXER
chmod +x "$H/.local/bin/sindexer"
{
	printf '  %s/repos/indexed  \n' "$H"
	printf '%s/repos/indexed\r\n' "$H"
	# shellcheck disable=SC2088  # the fixture must contain a literal tilde
	printf '~/repos/indexed\n'
	printf 'relative/path\n'
	printf '%s/repos/absent\n' "$H"
} >"$H/.config/sindexer/expected-repos"
DOCTOR_ERR="$STUBS/declared.err"
out=$(doctor "$H" --json); code=$?
DOCTOR_ERR=""
[ "$code" -eq 1 ] || fail "a declared path that is not on disk exited $code, expected 1"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed_count')" = "1" ] || fail "a declared path that is not on disk is not the only unindexed entry"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed[0].repo')" = "absent" ] || fail "the declared path that is not on disk is not named"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed[0].reason')" = "declared in expected-repos but not on disk" ] || fail "a declared missing path has the wrong reason"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.repo == "indexed")] | length')" = "1" ] || fail "normalized duplicate declarations are not collapsed to one repository"
rg -q 'ignores a non-absolute path: relative/path' "$STUBS/declared.err" || fail "a relative declaration is not refused on stderr"

# ... while an indexed fleet is healthy and reports nothing to repair.
printf '%s\n' "$H/repos/indexed" >"$H/.config/sindexer/expected-repos"
out=$(doctor "$H" --json); code=$?
[ "$code" -eq 0 ] || fail "an indexed fleet exited $code, expected 0: $out"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed_count')" = "0" ] || fail "an indexed fleet reports an unindexed repository"
[ "$(printf '%s' "$out" | jq -r '.freshness.verified_current')" = "1" ] || fail "an indexed fleet does not verify its repository"

# --- the grounding tree is the authority for owned checkouts -----------------
# An owned checkout is an entry under own-org with a RESMP-DEV remote. An
# entry in another section is not expected, and an owned line that does not
# parse to an absolute path is counted instead of dropped.
H="$STUBS/home-tree"
make_home "$H"
# The same checkout arrives from two sources: the dedup must collapse it.
printf '%s\n%s\n' "$H/repos/indexed" "$H/repos/with space" >"$H/.config/sindexer/expected-repos"
mkdir -p "$H/agent-grounding/grounding" "$H/agent-grounding/.sindexer" \
	"$H/repos/vendored" "$H/repos/tilde/.sindexer" "$H/repos/tabled/.sindexer" \
	"$H/repos/api---legacy/.sindexer" "$H/repos/with space/.sindexer"
printf '{"collection_name":"c1"}' >"$H/agent-grounding/.sindexer/index-manifest.json"
printf '{"collection_name":"c1"}' >"$H/repos/tilde/.sindexer/index-manifest.json"
printf '{"collection_name":"c1"}' >"$H/repos/tabled/.sindexer/index-manifest.json"
printf '{"collection_name":"c1"}' >"$H/repos/api---legacy/.sindexer/index-manifest.json"
printf '{"collection_name":"c1"}' >"$H/repos/with space/.sindexer/index-manifest.json"
cat >"$H/.local/bin/sindexer" <<'SINDEXER'
#!/usr/bin/env bash
case "${1:-}" in
status)
	case "${2##*/}" in
		indexing) printf '{"status":"indexing","collection_exists":true}' ;;
		nocollection) printf '{"status":"missing_collection","collection_exists":false}' ;;
		*) printf '{"status":"completed","collection_exists":true}' ;;
	esac ;;
collections) printf '{"collections":[{"name":"c1","row_count":10}]}' ;;
search) printf '{"count":1,"results":[]}' ;;
*) exit 0 ;;
esac
SINDEXER
chmod +x "$H/.local/bin/sindexer"
{
	printf '# Agent grounding tree\n\n### own-org\n\n'
	printf -- '- bare — %s/repos/bare — https://github.com/RESMP-DEV/bare.git\n' "$H"
	printf -- '- indexed — %s/repos/indexed — git@github.com:RESMP-DEV/indexed.git\n' "$H"
	printf -- '- malformed - %s/repos/malformed - https://github.com/RESMP-DEV/malformed.git\n' "$H"
	printf -- '- vanished — %s/repos/vanished — https://github.com/RESMP-DEV/vanished.git\n' "$H"
	printf -- '- tilde — ~/repos/tilde — git@github.com:RESMP-DEV/tilde.git\n'
	printf '\n### other\n\n'
	printf '| repository | path | origin |\n'
	printf '| --- | --- | --- |\n'
	printf '| tabled | %s/repos/tabled | local |\n' "$H"
	printf '| api---legacy | %s/repos/api---legacy | local |\n' "$H"
	printf '| with space | %s/repos/with space | local |\n' "$H"
	printf '\n### upstream\n\n'
	printf -- '- vendored — %s/repos/vendored — https://github.com/RESMP-DEV/vendored.git\n' "$H"
} >"$H/agent-grounding/grounding/tree.md"
out=$(doctor "$H" --json); code=$?
[ "$code" -eq 1 ] || fail "a tree-listed repository without an index exited $code, expected 1"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed_count')" = "1" ] || fail "the tree-listed unindexed repository is not the only one counted"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed[0].repair')" = "sindexer index '$H/repos/bare'" ] || fail "the tree-listed repair is not the quoted index command"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.repo == "indexed")] | length')" = "1" ] || fail "a tree-listed indexed repository is not checked exactly once"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.repo == "tilde")] | length')" = "1" ] || fail "a tilde-relative tree entry is not checked"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.repo == "tabled")] | length')" = "1" ] || fail "a markdown-table tree entry is not checked"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.repo == "api---legacy")] | length')" = "1" ] || fail "a repository name containing --- is skipped as a separator row"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.repo == "with space")] | length')" = "1" ] || fail "a tree path with spaces is not checked exactly once"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.repo == "vendored")] | length')" = "0" ] || fail "an entry outside own-org was added to the fleet"
[ "$(printf '%s' "$out" | jq -r '.freshness.tree_unparsed')" = "2" ] || fail "a malformed or missing owned line is dropped without being counted"
case "$(doctor "$H")" in
*"tree:"*"2 owned line"*) ;;
*) fail "the human report does not name the unparsed tree line" ;;
esac

# --- index-targets.json is preferred when present and valid -----------------
H="$STUBS/home-targets"
make_home "$H"
mkdir -p "$H/agent-grounding/grounding" "$H/agent-grounding/.sindexer" "$H/repos/vendored"
printf '{"collection_name":"c1"}' >"$H/agent-grounding/.sindexer/index-manifest.json"
cat >"$H/agent-grounding/grounding/index-targets.json" <<EOF
{"repositories":[{"path":"$H/repos/indexed"},{"path":"$H/repos/bare"},{"path":"$H/repos/not-on-disk"}],
 "metadata":"not a path","unrelated":["/definitely/not/here"]}
EOF
{
	printf '### own-org\n\n'
	printf -- '- vendored — %s/repos/vendored — git@github.com:RESMP-DEV/vendored.git\n' "$H"
	printf -- '- indexed — %s/repos/indexed — git@github.com:RESMP-DEV/indexed.git\n' "$H"
} >"$H/agent-grounding/grounding/tree.md"
out=$(doctor "$H" --json); code=$?
[ "$code" -eq 1 ] || fail "an index-targets fleet with an unindexed repository exited $code, expected 1"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed[0].repair')" = "sindexer index '$H/repos/bare'" ] || fail "index-targets did not discover its unindexed repository"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.repo == "vendored")] | length')" = "1" ] || fail "tree.md was not merged with a valid index-targets.json"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.repo == "indexed")] | length')" = "1" ] || fail "a checkout named by both discovery sources is not deduplicated"
[ "$(printf '%s' "$out" | jq -r '.freshness.tree_unparsed')" = "1" ] || fail "a missing index-targets candidate is dropped without being counted"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.path == "'"$H"'/repos/not-on-disk")] | length')" = "0" ] || fail "a missing index-targets candidate was added to the fleet"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.path == "/definitely/not/here")] | length')" = "0" ] || fail "index-targets extraction accepted an unrelated absolute string"

# --- hard/soft exclusions leave the fleet and never become repairs ----------
H="$STUBS/home-excluded"
make_home "$H"
mkdir -p "$H/agent-grounding/grounding" "$H/agent-grounding/.sindexer" \
	"$H/repos/isolated/.sindexer" "$H/repos/frontend"
printf '{"collection_name":"c1"}' >"$H/agent-grounding/.sindexer/index-manifest.json"
printf '{"collection_name":"c1"}' >"$H/repos/isolated/.sindexer/index-manifest.json"
cat >"$H/agent-grounding/grounding/index-targets.json" <<EOF
{"active_primary":[{"name":"indexed","path":"$H/repos/indexed"},{"name":"bare","path":"$H/repos/bare"},
                   {"name":"isolated","path":"$H/repos/isolated"},{"name":"frontend","path":"$H/repos/frontend"}],
 "excluded":[{"name":"isolated","path":"$H/repos/isolated","mode":"hard","reason":"isolated lane"},
             {"name":"frontend","path":"$H/repos/frontend","mode":"soft","reason":"not a search target"}]}
EOF
out=$(doctor "$H" --json); code=$?
[ "$code" -eq 1 ] || fail "a hard-excluded index violation exited $code, expected 1 (degraded): $out"
[ "$(printf '%s' "$out" | jq -r '.freshness.excluded_count')" = "2" ] || fail "excluded_count is not 2"
[ "$(printf '%s' "$out" | jq -r '.freshness.hard_excluded_count')" = "1" ] || fail "hard_excluded_count is not 1"
[ "$(printf '%s' "$out" | jq -r '.freshness.soft_excluded_count')" = "1" ] || fail "soft_excluded_count is not 1"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed_count')" = "1" ] || fail "an excluded path was reported as unindexed"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed[0].repo')" = "bare" ] || fail "the non-excluded unindexed repository is not the only unindexed entry"
[ "$(printf '%s' "$out" | jq -r '.freshness.exclusion_violations[0].repo')" = "isolated" ] || fail "the hard-excluded index violation is not named"
[ "$(printf '%s' "$out" | jq -r '.freshness.exclusion_violations[0].repair')" = "sindexer clear '$H/repos/isolated'" ] || fail "the exclusion violation does not name sindexer clear"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.repo == "isolated")] | length')" = "0" ] || fail "a hard-excluded repository was checked by the freshness walk"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.repo == "frontend")] | length')" = "0" ] || fail "a soft-excluded repository was checked by the freshness walk"
out=$(doctor "$H" --repo "$H/repos/isolated"); code=$?
[ "$code" -eq 0 ] || fail "--repo on a hard-excluded path exited $code, expected 0: $out"
[ "$(printf '%s' "$out" | jq -r '.status')" = "excluded" ] || fail "--repo does not report hard exclusion"
[ "$(printf '%s' "$out" | jq -r '.mode')" = "hard" ] || fail "--repo does not report the hard mode"
out=$(doctor "$H" --repo "$H/repos/frontend"); code=$?
[ "$code" -eq 0 ] || fail "--repo on a soft-excluded path exited $code, expected 0: $out"
[ "$(printf '%s' "$out" | jq -r '.mode')" = "soft" ] || fail "--repo does not report the soft mode"

# --- invalid exclusion mode is a policy error, never an index repair ---------
H="$STUBS/home-invalid-mode"
make_home "$H"
mkdir -p "$H/agent-grounding/grounding" "$H/agent-grounding/.sindexer" "$H/repos/broken"
printf '{"collection_name":"c1"}' >"$H/agent-grounding/.sindexer/index-manifest.json"
cat >"$H/agent-grounding/grounding/index-targets.json" <<EOF
{"active_primary":[{"name":"broken","path":"$H/repos/broken"}],
 "excluded":[{"name":"broken","path":"$H/repos/broken","mode":"Hard","reason":"typo"}]}
EOF
out=$(doctor "$H" --json); code=$?
[ "$code" -eq 1 ] || fail "an invalid exclusion mode exited $code, expected 1 (degraded): $out"
[ "$(printf '%s' "$out" | jq -r '.freshness.invalid_excluded_count')" = "1" ] || fail "invalid_excluded_count is not 1"
[ "$(printf '%s' "$out" | jq -r '.freshness.excluded[0].mode')" = "invalid" ] || fail "the invalid exclusion is not reported with mode invalid"
[ "$(printf '%s' "$out" | jq -r '.freshness.exclusion_violations[0].reason')" = "invalid exclusion mode" ] || fail "the invalid exclusion mode is not named as a violation"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed_count')" = "0" ] || fail "an invalid-mode path was reported as unindexed"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.repo == "broken")] | length')" = "0" ] || fail "an invalid-mode path was checked by the freshness walk"

# --- a deleted excluded path still answers excluded, not broken -------------
H="$STUBS/home-deleted-excluded"
make_home "$H"
mkdir -p "$H/agent-grounding/grounding" "$H/agent-grounding/.sindexer" "$H/repos/real"
printf '{"collection_name":"c1"}' >"$H/agent-grounding/.sindexer/index-manifest.json"
ln -s "$H/repos/real" "$H/repos/alias"
cat >"$H/agent-grounding/grounding/index-targets.json" <<EOF
{"active_primary":[],"excluded":[{"name":"gone","path":"$H/repos/gone","mode":"hard","reason":"deleted"},
             {"name":"real","path":"$H/repos/real","mode":"hard","reason":"isolated"}]}
EOF
out=$(doctor "$H" --repo "$H/repos/gone"); code=$?
[ "$code" -eq 0 ] || fail "--repo on a deleted excluded path exited $code, expected 0: $out"
[ "$(printf '%s' "$out" | jq -r '.status')" = "excluded" ] || fail "--repo does not report a deleted excluded path as excluded"
out=$(doctor "$H" --repo "$H/repos/alias"); code=$?
[ "$code" -eq 0 ] || fail "--repo on a symlink alias exited $code, expected 0: $out"
[ "$(printf '%s' "$out" | jq -r '.status')" = "excluded" ] || fail "--repo does not resolve a symlink alias before the exclusion check"

# --- a backslash in a path survives the policy parser ----------------------
H="$STUBS/home-backslash"
make_home "$H"
mkdir -p "$H/agent-grounding/grounding" "$H/agent-grounding/.sindexer" "$H/repos/back\\slash"
printf '{"collection_name":"c1"}' >"$H/agent-grounding/.sindexer/index-manifest.json"
jq -n --arg path "$H/repos/back\\slash" \
	'{active_primary:[{name:"backslash",path:$path}],
	  excluded:[{name:"backslash",path:$path,mode:"hard",reason:"backslash"}]}' \
	>"$H/agent-grounding/grounding/index-targets.json"
out=$(doctor "$H" --json); code=$?
[ "$code" -eq 0 ] || fail "a hard-excluded path with a backslash exited $code, expected 0: $out"
[ "$(printf '%s' "$out" | jq -r '.freshness.excluded[0].path')" = "$H/repos/back\\slash" ] || fail "the exclusion parser corrupted a backslash in a path"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed_count')" = "0" ] || fail "a backslash path was reported as unindexed"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.repo == "backslash")] | length')" = "0" ] || fail "a backslash path was checked by the freshness walk"
out=$(doctor "$H" --repo "$H/repos/back\\slash"); code=$?
[ "$code" -eq 0 ] || fail "--repo on a backslash path exited $code, expected 0: $out"
[ "$(printf '%s' "$out" | jq -r '.status')" = "excluded" ] || fail "--repo does not report a backslash path as excluded"

# --- a parent exclusion covers repositories inside it ---------------------
H="$STUBS/home-parent-excluded"
make_home "$H"
mkdir -p "$H/agent-grounding/grounding" "$H/agent-grounding/.sindexer" "$H/repos/mono/frontend"
printf '{"collection_name":"c1"}' >"$H/agent-grounding/.sindexer/index-manifest.json"
jq -n --arg mono "$H/repos/mono" --arg frontend "$H/repos/mono/frontend" \
	'{active_primary:[{name:"frontend",path:$frontend}],
	  excluded:[{name:"mono",path:$mono,mode:"hard",reason:"parent lane"}]}' \
	>"$H/agent-grounding/grounding/index-targets.json"
out=$(doctor "$H" --json); code=$?
[ "$code" -eq 0 ] || fail "a parent-excluded repository exited $code, expected 0: $out"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed_count')" = "0" ] || fail "a repository inside a parent exclusion was reported as unindexed"
[ "$(printf '%s' "$out" | jq -r '.freshness.excluded[0].repo')" = "mono" ] || fail "the parent exclusion is not reported"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.repo == "frontend")] | length')" = "0" ] || fail "a repository inside a parent exclusion was checked by the freshness walk"
out=$(doctor "$H" --repo "$H/repos/mono/frontend"); code=$?
[ "$code" -eq 0 ] || fail "--repo inside a parent exclusion exited $code, expected 0: $out"
[ "$(printf '%s' "$out" | jq -r '.status')" = "excluded" ] || fail "--repo inside a parent exclusion is not reported as excluded"

# ... and malformed JSON warns and falls back to tree.md.
H="$STUBS/home-bad-targets"
make_home "$H"
mkdir -p "$H/agent-grounding/grounding" "$H/agent-grounding/.sindexer" "$H/repos/vendored"
printf '{"collection_name":"c1"}' >"$H/agent-grounding/.sindexer/index-manifest.json"
printf '{not json' >"$H/agent-grounding/grounding/index-targets.json"
{
	printf '### own-org\n\n'
	printf -- '- bare — %s/repos/bare — git@github.com:RESMP-DEV/bare.git\n' "$H"
} >"$H/agent-grounding/grounding/tree.md"
DOCTOR_ERR="$STUBS/bad-targets.err"
out=$(doctor "$H" --json); code=$?
DOCTOR_ERR=""
[ "$code" -eq 1 ] || fail "a malformed index-targets.json did not degrade the doctor: exit $code"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed[0].repair')" = "sindexer index '$H/repos/bare'" ] || fail "malformed index-targets.json did not fall back to tree.md"
grep -q 'invalid index-targets.json; falling back to tree.md' "$STUBS/bad-targets.err" || fail "malformed index-targets.json is not reported on stderr"

# ... and a valid manifest with no targets still uses tree.md.
H="$STUBS/home-empty-targets"
make_home "$H"
mkdir -p "$H/agent-grounding/grounding" "$H/agent-grounding/.sindexer"
printf '{"collection_name":"c1"}' >"$H/agent-grounding/.sindexer/index-manifest.json"
printf '{"repositories":[]}' >"$H/agent-grounding/grounding/index-targets.json"
printf '### own-org\n\n- bare — %s/repos/bare — git@github.com:RESMP-DEV/bare.git\n' "$H" \
	>"$H/agent-grounding/grounding/tree.md"
DOCTOR_ERR="$STUBS/empty-targets.err"
out=$(doctor "$H" --json); code=$?
DOCTOR_ERR=""
[ "$code" -eq 1 ] || fail "an empty index-targets.json did not fall back to tree.md: exit $code"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed[0].repair')" = "sindexer index '$H/repos/bare'" ] || fail "an empty index-targets.json did not discover its tree repository"
grep -q 'listed no targets; using tree.md' "$STUBS/empty-targets.err" || fail "an empty index-targets.json is not reported on stderr"

# ... and a valid-but-empty manifest is invalid discovery even when the rest
# of the fleet is healthy, so it cannot silently shrink the fleet.
H="$STUBS/home-empty-targets-clean"
make_clean_home "$H"
mkdir -p "$H/agent-grounding/grounding"
printf '{}' >"$H/agent-grounding/grounding/index-targets.json"
DOCTOR_ERR="$STUBS/empty-targets-clean.err"
out=$(doctor "$H" --json); code=$?
DOCTOR_ERR=""
[ "$code" -eq 1 ] || fail "a valid-but-empty index-targets.json did not degrade the doctor: exit $code"
[ "$(printf '%s' "$out" | jq -r '.status')" = "degraded" ] || fail "a valid-but-empty index-targets.json is not reported degraded"
grep -q 'listed no targets' "$STUBS/empty-targets-clean.err" || fail "a valid-but-empty index-targets.json is not reported on stderr"

# ... and malformed entries make the whole manifest invalid instead of being
# silently dropped while valid entries keep the doctor green.
H="$STUBS/home-malformed-targets"
make_clean_home "$H"
mkdir -p "$H/agent-grounding/grounding"
cat >"$H/agent-grounding/grounding/index-targets.json" <<EOF
{"repositories":[{"path":"$H/repos/indexed"},{"path":null},{"path":false},{},{"name":"x"},"plain"],
 "targets":[123]}
EOF
DOCTOR_ERR="$STUBS/malformed-targets.err"
out=$(doctor "$H" --json); code=$?
DOCTOR_ERR=""
[ "$code" -eq 1 ] || fail "malformed index-targets.json entries did not degrade the doctor: exit $code"
grep -q 'invalid index-targets.json; falling back to tree.md' "$STUBS/malformed-targets.err" || fail "malformed index-targets.json entries are not reported on stderr"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.path == "'"$H"'/repos/indexed")] | length')" = "0" ] || fail "a partially malformed index-targets.json was still used"

# --- the real collect_index_targets.py schema is discovered -----------------
# The canonical generator writes one array per target group. Every group is
# part of the expected fleet; a legacy repositories/targets manifest remains
# accepted so older producers do not silently lose their entries.
H="$STUBS/home-real-targets"
make_clean_home "$H"
mkdir -p "$H/agent-grounding/grounding" "$H/agent-grounding/.sindexer" "$H/repos/bare" \
	"$H/repos/upstream/.sindexer" "$H/repos/memory/.sindexer"
printf '{"collection_name":"c1"}' >"$H/agent-grounding/.sindexer/index-manifest.json"
printf '{"collection_name":"c1"}' >"$H/repos/upstream/.sindexer/index-manifest.json"
printf '{"collection_name":"c1"}' >"$H/repos/memory/.sindexer/index-manifest.json"
cat >"$H/agent-grounding/grounding/index-targets.json" <<EOF
{
	"generated_at": "2026-12-16T00:00:00+00:00",
	"home": "$H",
	"active_primary": [
		{"name": "indexed", "path": "$H/repos/indexed", "category": "own-org", "scope": "active"}
	],
	"archive_projects": [
		{"name": "bare", "path": "$H/repos/bare", "category": "own-org", "scope": "archive-projects"}
	],
	"archive_retired": [],
	"reference_upstream": [
		{"name": "upstream", "path": "$H/repos/upstream", "category": "external", "scope": "archive-upstream"}
	],
	"non_git_roots": [
		{"name": "memory", "path": "$H/repos/memory", "kind": "non-git-root", "collection_hint": "sindexer"}
	]
}
EOF
out=$(doctor "$H" --json); code=$?
[ "$code" -eq 1 ] || fail "a real-schema manifest with an unindexed archive project exited $code, expected 1"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed[0].repair')" = "sindexer index '$H/repos/bare'" ] || fail "the real-schema archive_projects group was not discovered"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.path == "'"$H"'/repos/indexed")] | length')" = "1" ] || fail "the real-schema active_primary group was not discovered"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.path == "'"$H"'/repos/upstream")] | length')" = "1" ] || fail "the real-schema reference_upstream group was not discovered"
[ "$(printf '%s' "$out" | jq -r '[.freshness.repos[] | select(.path == "'"$H"'/repos/memory")] | length')" = "1" ] || fail "the real-schema non_git_roots group was not discovered"
[ "$(printf '%s' "$out" | jq -r '.freshness.tree_unparsed')" = "0" ] || fail "a valid real-schema manifest was counted as unparsed"

# ... and empty or whitespace-only paths invalidate the whole manifest instead
# of being dropped while the doctor stays green.
H="$STUBS/home-empty-path-targets"
make_clean_home "$H"
mkdir -p "$H/agent-grounding/grounding"
printf '{"active_primary":[{"path":""},{"path":"   "}]}' \
	>"$H/agent-grounding/grounding/index-targets.json"
DOCTOR_ERR="$STUBS/empty-path-targets.err"
out=$(doctor "$H" --json); code=$?
DOCTOR_ERR=""
[ "$code" -eq 1 ] || fail "empty manifest paths did not degrade the doctor: exit $code"
[ "$(printf '%s' "$out" | jq -r '.status')" = "degraded" ] || fail "empty manifest paths are not reported degraded"
grep -q 'invalid index-targets.json; falling back to tree.md' "$STUBS/empty-path-targets.err" || fail "empty manifest paths are not reported on stderr"

# ... and the same holds for a legacy manifest shape.
H="$STUBS/home-whitespace-legacy-targets"
make_clean_home "$H"
mkdir -p "$H/agent-grounding/grounding"
printf '{"repositories":[{"path":"\t"}]}' >"$H/agent-grounding/grounding/index-targets.json"
DOCTOR_ERR="$STUBS/whitespace-legacy-targets.err"
out=$(doctor "$H" --json); code=$?
DOCTOR_ERR=""
[ "$code" -eq 1 ] || fail "a whitespace-only legacy manifest path did not degrade the doctor: exit $code"
grep -q 'invalid index-targets.json; falling back to tree.md' "$STUBS/whitespace-legacy-targets.err" || fail "a whitespace-only legacy manifest path is not reported on stderr"

# --- Compose health: the three pinned services, reported honestly ------------
H="$STUBS/home-compose"
make_clean_home "$H"
out=$(doctor "$H" --json); code=$?
[ "$code" -eq 0 ] || fail "a healthy Compose stack did not exit 0: exit $code"
[ "$(printf '%s' "$out" | jq -r '.milvus_container.state')" = "compose-healthy" ] || fail "a healthy Compose stack is not reported compose-healthy"

# An explicitly unhealthy MinIO is not counted as healthy, but the doctor's
# status stays green because the Milvus port probe already proved search is up.
out=$(COMPOSE_MINIO_HEALTH=unhealthy doctor "$H" --json); code=$?
[ "$code" -eq 0 ] || fail "an unhealthy MinIO promoted a live Milvus to degraded: exit $code"
[ "$(printf '%s' "$out" | jq -r '.milvus_container.state')" = "compose-degraded" ] || fail "an unhealthy MinIO is still reported compose-healthy"

# A missing pinned service is reported degraded for the same reason: the
# Compose verdict is informational once the port probe has succeeded.
out=$(COMPOSE_OMIT_STANDALONE=1 doctor "$H" --json); code=$?
[ "$code" -eq 0 ] || fail "a missing Compose service promoted a live Milvus to degraded: exit $code"
[ "$(printf '%s' "$out" | jq -r '.milvus_container.state')" = "compose-degraded" ] || fail "a missing Compose service is still reported compose-healthy"

# Duplicate service objects must not stand in for a missing pinned service:
# etcd twice plus minio is still only two distinct services.
out=$(COMPOSE_DUPLICATE_ETCD=1 COMPOSE_OMIT_STANDALONE=1 doctor "$H" --json); code=$?
[ "$code" -eq 0 ] || fail "a duplicated Compose service promoted a live Milvus to degraded: exit $code"
[ "$(printf '%s' "$out" | jq -r '.milvus_container.state')" = "compose-degraded" ] || fail "duplicate etcd plus minio was reported compose-healthy without standalone"
[ "$(printf '%s' "$out" | jq -r '.milvus_container.running')" = "2" ] || fail "duplicate Compose service objects are not deduplicated"

# A project-prefixed Name without a Service field still matches the required service.
out=$(COMPOSE_PREFIXED_STANDALONE_NAME=1 doctor "$H" --json); code=$?
[ "$code" -eq 0 ] || fail "a prefixed Compose Name caused exit $code"
[ "$(printf '%s' "$out" | jq -r '.milvus_container.state')" = "compose-healthy" ] || fail "project-prefixed Compose Name failed to match standalone"
[ "$(printf '%s' "$out" | jq -r '.milvus_container.running')" = "3" ] || fail "project-prefixed Compose Name reported wrong service count"

# --- a search probe answered only by a fallback is not current --------------
H="$STUBS/home-partial-probe"
make_clean_home "$H"
printf '%s\n' "$H/repos/indexed" >"$H/.config/sindexer/expected-repos"
touch -t 202001010000 "$H/repos/indexed/.sindexer/index-manifest.json"
cat >"$H/.local/bin/sindexer" <<'SINDEXER'
#!/usr/bin/env bash
case "${1:-}" in
status) printf '{"status":"failed","collection_exists":true}' ;;
collections) printf '{"collections":[{"name":"c1","row_count":10}]}' ;;
search)
	printf '{"count":1,"results":[]}\n'
	printf 'warning: vector search unavailable; using lexical results only: down\n' >&2
	;;
*) exit 0 ;;
esac
SINDEXER
chmod +x "$H/.local/bin/sindexer"
out=$(doctor "$H" --json); code=$?
[ "$code" -eq 1 ] || fail "a single-backend search probe was counted as current: exit $code"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed[0].reason')" = "index manifest exists but a search probe did not confirm complete retrieval" ] || fail "a partial search probe is not reported as incomplete"

# A probe with both search backends dead is incomplete as well; it must not be
# mistaken for a healthy result just because no fallback warning was printed.
H="$STUBS/home-both-backends-dead"
make_clean_home "$H"
printf '%s\n' "$H/repos/indexed" >"$H/.config/sindexer/expected-repos"
touch -t 202001010000 "$H/repos/indexed/.sindexer/index-manifest.json"
cat >"$H/.local/bin/sindexer" <<'SINDEXER'
#!/usr/bin/env bash
case "${1:-}" in
status) printf '{"status":"failed","collection_exists":true}' ;;
collections) printf '{"collections":[{"name":"c1","row_count":10}]}' ;;
search)
	printf 'error: vector search failed\n' >&2
	printf 'error: lexical search failed\n' >&2
	exit 1
	;;
*) exit 0 ;;
esac
SINDEXER
chmod +x "$H/.local/bin/sindexer"
out=$(doctor "$H" --json); code=$?
[ "$code" -eq 1 ] || fail "a both-backends-dead search probe was counted as current: exit $code"
[ "$(printf '%s' "$out" | jq -r '.freshness.unindexed[0].reason')" = "index manifest exists but a search probe did not confirm complete retrieval" ] || fail "a both-backends-dead probe is not reported as incomplete"

[ -s "$STUBS/curl.calls" ] || fail "the curl stub was never called: an installed command shadows the stubs"

if [ "$failures" -eq 0 ]; then
	echo "sindexer-doctor fleet tests: pass"
else
	echo "sindexer-doctor fleet tests: $failures failure(s)"
	exit 1
fi
