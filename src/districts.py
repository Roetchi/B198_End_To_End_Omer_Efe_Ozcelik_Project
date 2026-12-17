"""Munich's 25 Stadtbezirke and matching of ImmoScout24 neighbourhood names (regio3) to them.

The Kaggle data has no coordinates, only a neighbourhood label (``regio3``) and a postcode.
I match neighbourhood labels to districts by name: exact alias first, then the longest
alias that appears as a whole word. I report anything left unmatched, so the alias table
can be extended by hand.
"""
from __future__ import annotations

import re
import unicodedata

import pandas as pd

# Official numbering and names of the 25 Stadtbezirke.
STADTBEZIRKE = {
    1: "Altstadt-Lehel",
    2: "Ludwigsvorstadt-Isarvorstadt",
    3: "Maxvorstadt",
    4: "Schwabing-West",
    5: "Au-Haidhausen",
    6: "Sendling",
    7: "Sendling-Westpark",
    8: "Schwanthalerhöhe",
    9: "Neuhausen-Nymphenburg",
    10: "Moosach",
    11: "Milbertshofen-Am Hart",
    12: "Schwabing-Freimann",
    13: "Bogenhausen",
    14: "Berg am Laim",
    15: "Trudering-Riem",
    16: "Ramersdorf-Perlach",
    17: "Obergiesing-Fasangarten",
    18: "Untergiesing-Harlaching",
    19: "Thalkirchen-Obersendling-Forstenried-Fürstenried-Solln",
    20: "Hadern",
    21: "Pasing-Obermenzing",
    22: "Aubing-Lochhausen-Langwied",
    23: "Allach-Untermenzing",
    24: "Feldmoching-Hasenbergl",
    25: "Laim",
}

# Extra neighbourhood names that sit inside a district but are not part of its official name.
# "Schwabing" on its own is ambiguous (districts 4 and 12); I assign it to 12, where the
# historic centre of Schwabing lies. I would change it here if the EDA suggested otherwise.
EXTRA_ALIASES = {
    "lehel": 1,
    "glockenbachviertel": 2, "gaertnerplatzviertel": 2, "schlachthofviertel": 2,
    "haidhausen": 5, "au": 5,
    "westpark": 7, "mittersendling": 7,
    "westend": 8,
    "neuhausen": 9, "nymphenburg": 9,
    "harthof": 11, "am hart": 11,
    "schwabing": 12, "freimann": 12,
    "oberfoehring": 13, "englschalking": 13, "daglfing": 13, "johanneskirchen": 13, "denning": 13,
    "riem": 15, "messestadt riem": 15, "trudering": 15,
    "neuperlach": 16, "perlach": 16, "ramersdorf": 16, "waldperlach": 16,
    "giesing": 17, "obergiesing": 17, "fasangarten": 17,
    "untergiesing": 18, "harlaching": 18,
    "solln": 19, "forstenried": 19, "fuerstenried": 19, "thalkirchen": 19, "obersendling": 19,
    "grosshadern": 20, "blumenau": 20,
    "pasing": 21, "obermenzing": 21,
    "neuaubing": 22, "freiham": 22, "aubing": 22, "lochhausen": 22, "langwied": 22,
    "allach": 23, "untermenzing": 23,
    "hasenbergl": 24, "feldmoching": 24, "lerchenau": 24,
}


# Parts of official names too generic to match on their own ("West" in "Schwabing-West").
_GENERIC_PARTS = {"west"}


def normalise(text: str) -> str:
    """Lower-case, spell out umlauts, turn separators into spaces, drop accents."""
    if not isinstance(text, str):
        return ""
    t = text.lower()
    for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")):
        t = t.replace(a, b)
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()
    t = re.sub(r"[_\-/,().]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def build_alias_table() -> dict[str, int]:
    """Every alias (normalised) -> district number."""
    table: dict[str, int] = {}
    for num, name in STADTBEZIRKE.items():
        table[normalise(name)] = num
        for part in name.split("-"):
            if normalise(part) not in _GENERIC_PARTS:
                table.setdefault(normalise(part), num)
    for alias, num in EXTRA_ALIASES.items():
        table[normalise(alias)] = num
    return table


ALIASES = build_alias_table()
# Longest aliases first, so "berg am laim" wins over "laim" and "schwabing west" over "schwabing".
_ORDERED = sorted(ALIASES, key=len, reverse=True)


def match_district(label: str) -> int | None:
    """Return the district number for an ImmoScout24 neighbourhood label, or None."""
    norm = normalise(label)
    if not norm:
        return None
    if norm in ALIASES:
        return ALIASES[norm]
    for alias in _ORDERED:
        if re.search(rf"\b{re.escape(alias)}\b", norm):
            return ALIASES[alias]
    return None


def add_district(df: pd.DataFrame, label_col: str = "regio3") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add ``district_no`` and ``district`` columns; also return a table of unmatched labels."""
    labels = df[label_col].dropna().unique()
    lookup = {lab: match_district(lab) for lab in labels}
    out = df.copy()
    out["district_no"] = out[label_col].map(lookup).astype("Int64")
    out["district"] = out["district_no"].map(STADTBEZIRKE)
    unmatched = (
        out.loc[out["district_no"].isna(), label_col]
        .value_counts(dropna=False)
        .rename_axis(label_col)
        .reset_index(name="listings")
    )
    return out, unmatched
