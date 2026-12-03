import re
import unicodedata
from dataclasses import dataclass


def normalize_english(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    text = re.sub(r"[^\w\s']|_", " ", text)
    return " ".join(text.split())


def edit_counts(reference, hypothesis) -> tuple[int, int, int]:
    """Return substitutions, deletions and insertions from a minimum-edit alignment."""
    previous = [(0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, expected in enumerate(reference, start=1):
        row = [(0, i, 0)]
        for j, actual in enumerate(hypothesis, start=1):
            if actual == expected:
                row.append(previous[j - 1])
            else:
                sub, deletion, insertion = previous[j - 1]
                diagonal = (sub + 1, deletion, insertion)
                sub, deletion, insertion = previous[j]
                above = (sub, deletion + 1, insertion)
                sub, deletion, insertion = row[-1]
                left = (sub, deletion, insertion + 1)
                row.append(min((diagonal, above, left), key=sum))
        previous = row
    return previous[-1]


@dataclass
class ErrorRate:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    reference_units: int = 0

    def update(self, reference, hypothesis) -> None:
        sub, deletion, insertion = edit_counts(reference, hypothesis)
        self.substitutions += sub
        self.deletions += deletion
        self.insertions += insertion
        self.reference_units += len(reference)

    def metrics(self, key: str) -> dict[str, float]:
        denominator = max(1, self.reference_units)
        parts = {
            f"{key}_sub": self.substitutions / denominator,
            f"{key}_del": self.deletions / denominator,
            f"{key}_ins": self.insertions / denominator,
        }
        return {key: sum(parts.values()), **parts}
