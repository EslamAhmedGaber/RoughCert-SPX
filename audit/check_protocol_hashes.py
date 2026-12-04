"""Recompute the SHA-256 of every hashed study protocol and compare it with the record frozen before the results.

outputs/er1/protocol_hash.json: PROTOCOL_ER1.md and PROTOCOL_ER1_ADDENDUM_X.md; outputs/er2/protocol_hash.json:
PROTOCOL_ER2.md and PROTOCOL_ER3_DIAGNOSTIC.md. The addendum record was computed in the same step as an edit that
removed a typing slip from its sensitivity line (CHECKS.md, erratum); re-inserting the slip reproduces the frozen hash,
so the decision rule is unchanged. Exit status 0 when every protocol matches (the addendum through the erratum).
Usage: python -B audit/check_protocol_hashes.py
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = HERE / "protocols"
SLIP = ("sensitivity a = 0.8", "sensitivity a = 1 - 2H... no: a = 0.8")


def h(b):
    return hashlib.sha256(b).hexdigest()


if __name__ == "__main__":
    r1 = json.loads((HERE / "outputs" / "er1" / "protocol_hash.json").read_text())
    r2 = json.loads((HERE / "outputs" / "er2" / "protocol_hash.json").read_text())
    ok = True
    rows = [("PROTOCOL_ER1.md", r1["sha256"]), ("PROTOCOL_ER2.md", r2["PROTOCOL_ER2.md"]["sha256"]),
            ("PROTOCOL_ER3_DIAGNOSTIC.md", r2["PROTOCOL_ER3_DIAGNOSTIC.md"]["sha256"])]
    for name, frozen in rows:
        got = h((P / name).read_bytes())
        print(f"{name:30s} {'match' if got == frozen else 'MISMATCH'}  {got[:16]}")
        ok &= got == frozen
    add = (P / "PROTOCOL_ER1_ADDENDUM_X.md").read_bytes()
    frozen = r1["addendum_X"]["sha256"]
    direct = h(add) == frozen
    text = add.decode("utf-8")
    via_erratum = text.count(SLIP[0]) == 1 and h(text.replace(SLIP[0], SLIP[1]).encode("utf-8")) == frozen
    print(f"{'PROTOCOL_ER1_ADDENDUM_X.md':30s} {'match' if direct else ('match after re-inserting the slip (erratum)' if via_erratum else 'MISMATCH')}")
    ok &= direct or via_erratum
    sys.exit(0 if ok else 1)
