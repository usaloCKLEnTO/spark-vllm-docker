#!/usr/bin/env bash
# Behavioural tests for the memlock ulimit knob in launch-cluster.sh.
#
# `--privileged` does not raise RLIMIT_MEMLOCK, so the limit must be requested
# explicitly. These tests EVALUATE the shipped lines rather than grepping for
# them: the assignment, the validation block, and the argument construction are
# extracted from launch-cluster.sh by anchor and run, so if any of them is
# edited or moved the tests break instead of silently passing.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAUNCHER="$SCRIPT_DIR/../launch-cluster.sh"
PASS=0
FAIL=0

ok()   { echo "[PASS] $1"; PASS=$((PASS + 1)); }
bad()  { echo "[FAIL] $1"; FAIL=$((FAIL + 1)); }

# Extract the real memlock logic: the assignment, the validator, and the arg.
extract() {
    sed -n '/^MEMLOCK_LIMIT=/p' "$LAUNCHER"
    sed -n '/^if \[\[ -n "\$MEMLOCK_LIMIT" \]\] && ! \[\[ "\$MEMLOCK_LIMIT"/,/^fi$/p' "$LAUNCHER"
    sed -n '/^memlock_ulimit_arg=""$/,/^fi$/p' "$LAUNCHER"
}

run_with() {  # run_with <value|__unset__> -> prints arg, exits with validator status
    local value="$1" preamble
    preamble="$(extract)"
    if [[ "$value" == "__unset__" ]]; then
        bash -c "unset VLLM_SPARK_MEMLOCK_LIMIT; $preamble; printf '%s' \"\$memlock_ulimit_arg\"" 2>&1
    else
        bash -c "export VLLM_SPARK_MEMLOCK_LIMIT='$value'; $preamble; printf '%s' \"\$memlock_ulimit_arg\"" 2>&1
    fi
}

echo "=== the extraction found the real lines ==="
if [[ "$(extract | grep -c .)" -ge 6 ]]; then
    ok "memlock logic extracted from launch-cluster.sh"
else
    bad "could not extract the memlock logic — launch-cluster.sh moved; re-derive these tests"
    echo "Passed: $PASS  Failed: $FAIL"; exit 1
fi

echo "=== unset omits the ulimit entirely ==="
out="$(run_with __unset__)"; rc=$?
if [[ $rc -eq 0 && -z "$out" ]]; then
    ok "unset VLLM_SPARK_MEMLOCK_LIMIT renders no memlock ulimit"
else
    bad "unset should render nothing, got rc=$rc out='$out'"
fi

echo "=== -1 renders unlimited ==="
out="$(run_with -1)"; rc=$?
if [[ $rc -eq 0 && "$out" == "--ulimit memlock=-1:-1" ]]; then
    ok "-1 renders '--ulimit memlock=-1:-1'"
else
    bad "-1 should render '--ulimit memlock=-1:-1', got rc=$rc out='$out'"
fi

echo "=== a positive integer renders that value ==="
out="$(run_with 67108864)"; rc=$?
if [[ $rc -eq 0 && "$out" == "--ulimit memlock=67108864:67108864" ]]; then
    ok "67108864 renders soft:hard correctly"
else
    bad "positive integer mis-rendered: rc=$rc out='$out'"
fi

echo "=== invalid values fail closed ==="
for bad_value in 0 -2 abc "-1 ; rm -rf /" "1.5" " " "1e9"; do
    out="$(run_with "$bad_value")"; rc=$?
    if [[ $rc -ne 0 && "$out" == *"must be -1 (unlimited) or a positive integer"* ]]; then
        ok "rejected invalid value '$bad_value'"
    else
        bad "invalid value '$bad_value' was accepted (rc=$rc out='$out')"
    fi
done

echo "=== the arg reaches BOTH resource branches ==="
for branch in "shm-size" "ipc=host"; do
    line="$(grep -n 'docker_resource_args=' "$LAUNCHER" | grep -- "$branch" || true)"
    if [[ -n "$line" && "$line" == *'${memlock_ulimit_arg}'* ]]; then
        ok "memlock arg present on the '$branch' resource branch"
    else
        bad "memlock arg missing from the '$branch' resource branch"
    fi
done

echo "=============================================="
echo "  Passed: $PASS   Failed: $FAIL"
echo "=============================================="
[[ $FAIL -eq 0 ]]
