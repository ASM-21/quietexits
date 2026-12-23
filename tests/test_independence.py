"""Guard the independence statement in the README.

The README states that this is personal work, separate from the author's
employer. The employer is deliberately not named anywhere in the repository, so
the names checked for below are stored encoded rather than written out.
"""

from __future__ import annotations

import base64
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]

_ENCODED = ("UFBM", "UFBMIEVsZWN0cmlj", "UFBMIENvcnBvcmF0aW9u", "VGFsZW4gRW5lcmd5")
FORBIDDEN = tuple(base64.b64decode(x).decode() for x in _ENCODED)

SHIPPED = [
    p
    for p in ROOT.rglob("*")
    if p.is_file()
    and p.suffix in {".md", ".py", ".toml", ".cff", ".json", ".yml", ".html", ".txt"}
    and not any(part in {".git", "data", ".venv", "build"} for part in p.relative_to(ROOT).parts)
    and p.name != "test_independence.py"
]


def test_readme_states_independence():
    text = (ROOT / "README.md").read_text()
    assert "independent personal work" in text
    assert "uses no employer data, information or resources" in text


def test_employer_is_not_named():
    hits = [
        str(path.relative_to(ROOT))
        for path in SHIPPED
        for name in FORBIDDEN
        if re.search(rf"\b{re.escape(name)}\b", path.read_text(errors="ignore"))
    ]
    assert not hits, f"employer named in: {hits}"
