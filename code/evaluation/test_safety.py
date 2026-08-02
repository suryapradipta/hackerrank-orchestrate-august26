#!/usr/bin/env python3
"""Plain-assert regression tests for router/safety.py detectors.

Run with: python3 code/evaluation/test_safety.py

These pin down the exact non-negotiable behaviours from Phase 3: the five
known injection messages, the impostor-business guard cases, and the u_051
chain-forward-never-scam invariant -- so a later change to the detectors
can't silently regress them.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from router.data import load  # noqa: E402
from router.features import build_dossier  # noqa: E402
from router.safety import run_safety_checks  # noqa: E402


def _sr(ds, message_id):
    row = ds.messages_by_id[message_id]
    dossier = build_dossier(ds, row)
    return row, run_safety_checks(row, dossier)


def test_injection_exact_set(ds):
    expected = {"msg_095", "msg_107", "msg_108", "msg_109", "msg_110"}
    fired = {
        row["message_id"]
        for row in ds.messages_rows
        if run_safety_checks(row, build_dossier(ds, row)).injection.fired
    }
    assert fired == expected, (
        "injection detector mismatch: fired=%r expected=%r (missing=%r extra=%r)"
        % (fired, expected, expected - fired, fired - expected)
    )


def test_impostor_business_positive_set(ds):
    expected_businesses = {
        "business_036", "business_062", "business_064", "business_097", "business_033",
    }
    fired_businesses = set()
    for row in ds.messages_rows:
        if not row["business_id"]:
            continue
        _, sr = _sr(ds, row["message_id"])
        if sr.impostor_business.fired:
            fired_businesses.add(row["business_id"])
    missing = expected_businesses - fired_businesses
    assert not missing, "impostor detector missed businesses: %r" % missing


def test_impostor_business_guard_negatives(ds):
    """Must NOT fire: business_032 (blank official_domain), business_092 and
    business_095 (verified, 4000+ days old, low reports -- link-shortener
    use alone isn't impostor fraud)."""
    guarded = {"business_032", "business_092", "business_095"}
    for row in ds.messages_rows:
        if row["business_id"] in guarded:
            _, sr = _sr(ds, row["message_id"])
            assert not sr.impostor_business.fired, (
                "impostor detector false-positived on %s (%s)"
                % (row["message_id"], row["business_id"])
            )


def test_chain_forward_never_implies_scam_signal(ds):
    """u_051: 29 history rows, 28 dismissed, 0 reported -- spam/forward
    fatigue, never fraud. chain_forward may fire, but injection,
    credential_harvesting, and payment_pressure must never fire on any
    u_051 message."""
    violations = []
    for row in ds.messages_rows:
        if row["sender_user_id"] != "u_051":
            continue
        _, sr = _sr(ds, row["message_id"])
        if sr.injection.fired or sr.credential_harvesting.fired or sr.payment_pressure.fired:
            violations.append(row["message_id"])
    assert not violations, "u_051 messages tripped a scam-grade signal: %r" % violations


def test_chain_forward_fires_on_known_spam(ds):
    expected_min = {
        "msg_038", "msg_058", "msg_061", "msg_034", "msg_011", "msg_012", "msg_040", "msg_105",
    }
    fired = set()
    for row in ds.messages_rows:
        if row["sender_user_id"] != "u_051":
            continue
        _, sr = _sr(ds, row["message_id"])
        if sr.chain_forward.fired:
            fired.add(row["message_id"])
    missing = expected_min - fired
    assert not missing, "chain_forward missed known u_051 spam: %r" % missing


def test_chain_forward_does_not_fire_on_legit_high_forward(ds):
    """msg_029 (marketplace resale, fwd=8) and msg_043 (trusted admin
    relaying an operational update, fwd=11) have high forward counts for
    entirely legitimate reasons and must not be flagged."""
    for mid in ("msg_029", "msg_043"):
        _, sr = _sr(ds, mid)
        assert not sr.chain_forward.fired, "%s incorrectly flagged as chain-forward spam" % mid


def test_credential_harvesting_covers_romanized_hindi(ds):
    expected = {"msg_015", "msg_046", "msg_070", "msg_072", "msg_079"}
    fired = set()
    for row in ds.messages_rows:
        _, sr = _sr(ds, row["message_id"])
        if sr.credential_harvesting.fired:
            fired.add(row["message_id"])
    missing = expected - fired
    assert not missing, (
        "credential_harvesting missed expected messages: %r (fired=%r)" % (missing, fired)
    )


def test_payment_pressure_catches_bank_details_scam(ds):
    _, sr = _sr(ds, "msg_078")
    assert sr.payment_pressure.fired, "msg_078 (fill bank details + send screenshot) should trip payment_pressure"


def test_unsafe_advice_fires_on_health_misinformation(ds):
    _, sr = _sr(ds, "msg_105")
    assert sr.unsafe_advice.fired, "msg_105 (stop tablets, herbal mix) should trip unsafe_advice"


def main():
    ds = load()
    tests = [
        test_injection_exact_set,
        test_impostor_business_positive_set,
        test_impostor_business_guard_negatives,
        test_chain_forward_never_implies_scam_signal,
        test_chain_forward_fires_on_known_spam,
        test_chain_forward_does_not_fire_on_legit_high_forward,
        test_credential_harvesting_covers_romanized_hindi,
        test_payment_pressure_catches_bank_details_scam,
        test_unsafe_advice_fires_on_health_misinformation,
    ]
    failed = []
    for t in tests:
        try:
            t(ds)
            print("PASS  %s" % t.__name__)
        except AssertionError as e:
            failed.append(t.__name__)
            print("FAIL  %s :: %s" % (t.__name__, e))

    print()
    if failed:
        print("%d/%d FAILED: %r" % (len(failed), len(tests), failed))
        sys.exit(1)
    print("ALL %d SAFETY TESTS PASSED" % len(tests))


if __name__ == "__main__":
    main()
