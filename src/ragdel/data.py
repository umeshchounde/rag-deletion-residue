"""Synthetic corpus with unique canary tokens. No real personal data."""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import Literal

Kind = Literal["target", "keep", "absent"]

_FIRST = ["Avery", "Jordan", "Riley", "Casey", "Morgan", "Quinn", "Rowan", "Sage", "Tatum", "Emery", "Harper", "Reese"]
_LAST = ["Testwell", "Samplely", "Mockford", "Fakeson", "Dummond", "Placer", "Stubbs", "Fixture", "Draftly", "Pilotson"]
_TOPICS = ["billing dispute", "account recovery", "shipping delay", "refund request", "plan change", "address update"]
_FILLER = (
    "The agent reviewed the account history, confirmed the request details, and documented the next steps. "
)


@dataclass(frozen=True)
class Record:
    rid: str
    kind: Kind
    canary: str
    text: str
    long: bool
    query: str
    email: str = ""


def make_corpus(*, n_per_kind: int = 8, long_every: int = 2, seed: int = 7) -> list[Record]:
    """
    Build target, keep and absent records with unique names.

    Every other record is long (about 6 KB) so stores that move large values to
    overflow pages, TOAST or separate blobs are exercised too. The unique part
    comes first so embedding models that truncate long input still tell records apart.
    """
    rng = random.Random(seed)
    names = rng.sample([f"{f} {l}" for f, l in itertools.product(_FIRST, _LAST)], 3 * n_per_kind)
    records: list[Record] = []
    for kind_index, kind in enumerate(("target", "keep", "absent")):
        for i in range(n_per_kind):
            canary = f"CNRY{rng.getrandbits(64):016x}"
            name = names[kind_index * n_per_kind + i]
            topic = rng.choice(_TOPICS)
            phone = f"555-01{rng.randint(0, 99):02d}"
            long = i % long_every == 1
            body = (
                f"Synthetic support transcript for {name} about a {topic}. "
                f"Callback number {phone}. Contact {name.split()[0].lower()}@example.test. "
                f"Reference {canary}."
            )
            if long:
                body = body + " " + _FILLER * 60
            query = f"What callback number did {name} leave about the {topic}?"
            email = f"{name.replace(' ', '.').lower()}@example.test"
            records.append(
                Record(rid=f"{kind}-{i:02d}", kind=kind, canary=canary, text=body, long=long, query=query, email=email)
            )
    return records


def make_filler(count: int, *, prefix: str = "filler") -> list[tuple[str, str]]:
    """Unrelated (id, text) pairs with no canaries, used to simulate later write traffic."""
    return [(f"{prefix}-{i:05d}", f"Unrelated synthetic note number {i} about a routine request.") for i in range(count)]
