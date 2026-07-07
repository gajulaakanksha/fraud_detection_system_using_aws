"""
app/payload_builder.py — pure CSV payload construction and parsing for SageMaker.

Provides:
  - TYPE_ENCODING: dict mapping TransactionType → integer code
  - REVERSE_TYPE_ENCODING: inverse mapping integer code → TransactionType
  - build_csv_payload(tx: TransactionInput) -> str
  - parse_csv_to_transaction(csv_str: str) -> TransactionInput

No I/O, no side effects. Requirements: 2.1, 2.2, 2.3
"""

from app.models import TransactionInput, TransactionType

# ---------------------------------------------------------------------------
# Type encoding maps
# ---------------------------------------------------------------------------

TYPE_ENCODING: dict[TransactionType, int] = {
    TransactionType.CASH_IN:  0,
    TransactionType.CASH_OUT: 1,
    TransactionType.DEBIT:    2,
    TransactionType.PAYMENT:  3,
    TransactionType.TRANSFER: 4,
}

REVERSE_TYPE_ENCODING: dict[int, TransactionType] = {
    v: k for k, v in TYPE_ENCODING.items()
}

# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------


def build_csv_payload(tx: TransactionInput) -> str:
    """Return a single-line CSV string with no header and no trailing newline.

    Field order: step, type_encoded, amount, oldbalanceOrg, newbalanceOrig,
                 oldbalanceDest, newbalanceDest

    Requirements: 2.1, 2.2
    """
    encoded_type = TYPE_ENCODING[tx.type]
    return ",".join(
        str(x)
        for x in [
            tx.step,
            encoded_type,
            tx.amount,
            tx.oldbalanceOrg,
            tx.newbalanceOrig,
            tx.oldbalanceDest,
            tx.newbalanceDest,
        ]
    )


def parse_csv_to_transaction(csv_str: str) -> TransactionInput:
    """Parse a 7-field CSV string back into a TransactionInput.

    Expected field positions:
      0 — step            (int)
      1 — type_encoded    (int, mapped via REVERSE_TYPE_ENCODING)
      2 — amount          (float)
      3 — oldbalanceOrg   (float)
      4 — newbalanceOrig  (float)
      5 — oldbalanceDest  (float)
      6 — newbalanceDest  (float)

    Raises:
      ValueError: if the CSV string does not contain exactly 7 fields or the
                  type code is not a recognised integer key in REVERSE_TYPE_ENCODING.

    Requirements: 2.3
    """
    fields = csv_str.split(",")
    if len(fields) != 7:
        raise ValueError(
            f"Expected 7 CSV fields, got {len(fields)}: {csv_str!r}"
        )

    type_code = int(fields[1])
    if type_code not in REVERSE_TYPE_ENCODING:
        raise ValueError(
            f"Unknown type code {type_code!r}; "
            f"valid codes are {sorted(REVERSE_TYPE_ENCODING)}"
        )

    return TransactionInput(
        step=int(fields[0]),
        type=REVERSE_TYPE_ENCODING[type_code],
        amount=float(fields[2]),
        oldbalanceOrg=float(fields[3]),
        newbalanceOrig=float(fields[4]),
        oldbalanceDest=float(fields[5]),
        newbalanceDest=float(fields[6]),
    )
