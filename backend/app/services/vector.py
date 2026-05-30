import math
import re
from collections import Counter


TOKEN_RE = re.compile(r"[a-zA-Z0-9+#.-]+")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def cosine_text(a: str, b: str) -> float:
    left = Counter(tokenize(a))
    right = Counter(tokenize(b))
    if not left or not right:
        return 0.0

    overlap = set(left) & set(right)
    numerator = sum(left[token] * right[token] for token in overlap)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)

