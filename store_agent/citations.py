"""Grounded numbers: figures are cited, not typed.

The model writes placeholders such as ``{q3.orders_per_day}`` or ``{q3[SKU-004].price}`` and code
replaces each with the value from the stored tool result. Any other figure in model-written text
is cut out and marked, as is a citation that does not exist or is about another product.

What this does not prove: that the right column was cited, or that the query computed something
meaningful (a query can hard-code a value). So every cited query and its rows are shown next to
the text that cites them.

Not covered: numbers written as words ("three days").
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from store_agent.models import Evidence
from store_agent.policy import MAX_PRICE_CHANGE_PCT, MAX_RESTOCK_COST_USD

REDACTED = "[unverified]"

_PLACEHOLDER = re.compile(r"\{(?P<ref>q\d+)(?:\[(?P<row>[\w-]+)\])?\.(?P<column>[A-Za-z_]\w*)\}")
# Meant as a placeholder, but not one: the whole of it if it closes, else just its first word.
_MALFORMED = re.compile(r"\{\s*q\d(?:[^{}\n]{0,40}\}|[^{}\s]*)")

# --- text that contains digits without stating a figure ----------------------------------------

# Whole month names only: "Margin 62%" and "Decreased 18%" are not dates.
_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?"
    r"|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?![a-z])\.?"
)
# A day of the month: not a percentage, decimal or "12,450" that happens to follow a month name.
_DAY = r"(?:3[01]|[12]\d|0?[1-9])(?:st|nd|rd|th)?\b(?!\.\d|,\d{3}\b)(?!\s?(?:%|percent\b))"
_ORDINAL = r"(?:3[01]|[12]\d|0?[1-9])(?:st|nd|rd|th)\b"
# "to 12" ends a date range unless what follows makes 12 a quantity: "to 12 a day".
_NOT_A_COUNT = r"(?!\s+(?:a|an|per|daily|days?|weeks?|units?|orders?|views?)\b)"
# After "and", a number before a plural is a count: "on Nov 14 and 28 sales were lost".
_NOT_A_PLURAL = (
    r"(?i:(?!\s+(?!(?:was|is|as|has|does|this|its|across)\b)(?:[a-z]+s|people|more|fewer|less)\b))"
)
# A tight hyphen, as in "Nov 1-19 average", is a range whatever follows it.
_DAY_RANGE_END = (
    rf"(?:[-–](?:{_MONTH}\s+)?{_DAY}"
    rf"|[^\S\n]*(?:[-–—]|to|through)[^\S\n]*(?:{_MONTH}\s+)?{_DAY}{_NOT_A_COUNT}"
    rf"|\s+and\s+{_ORDINAL})?"
)
_YEAR_AFTER = r"(?:,?\s+20\d\d\b)?"
# Look-back windows only. "The next 2 days" is a forecast, and so is "stock will last 9 days",
# so "last" counts only after a word such as "the", or where no word comes before it.
_WINDOW_WORD = (
    r"(?:(?<![\w'’]\s)last"
    r"|(?:the|its|their|in|over|during|vs|versus|than|with|compared\s+to|for|from|on|since|of)"
    r"\s+last"
    r"|past|previous|prior|preceding|earlier|recent|first|final|trailing)"
)

# The policy limits may be typed, but only where the text says it is talking about a limit.
_PCT_LIMIT = rf"\b{MAX_PRICE_CHANGE_PCT}\s?(?:%|percent\b)"
_USD_LIMIT = rf"\$\s?{MAX_RESTOCK_COST_USD:,}".replace(",", ",?") + r"(?!,?\d)"
_LIMIT = rf"(?:{_PCT_LIMIT}|{_USD_LIMIT})"
_LIMIT_NOUN = r"(?:limit|cap|maximum|ceiling|budget)"
_QUALIFIER = r"(?:price|change|single|per|step|restock|order|total|cost|policy)"

_NOT_A_FIGURE = re.compile(
    "|".join(
        (
            # identifiers: SKU-001, q3, P1, catalog_import_v2, Q4, B2B (but not USD1200)
            r"\b(?:SKU|RO|CHG)-\d+\b",
            r"\b[qP]\d+\b",
            (
                r"\b(?!(?:USD|EUR|GBP|INR)\d)"
                r"(?:[A-Za-z]+_\w*\d\w*|v\d+|[A-Za-z]\d|[A-Za-z]+\d[A-Za-z]+)\b"
            ),
            # dates and times
            r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?Z?)?",
            r"\b(?:[01]?\d|2[0-3]):[0-5]\d(?:\s?(?:UTC|GMT|Z))?\b",
            rf"\b{_MONTH}\s+20\d\d\b",
            rf"(?i:\bthe\s+{_ORDINAL}(?:\s+and\s+(?:the\s+)?{_ORDINAL})?)",
            rf"\b{_ORDINAL}\s+of\s+{_MONTH}{_YEAR_AFTER}",
            rf"\b(?i:between|on|both)\s+{_DAY}\s+and\s+{_DAY}\s+{_MONTH}{_YEAR_AFTER}",
            rf"\b{_MONTH}\s+{_DAY}{_DAY_RANGE_END}{_YEAR_AFTER}",
            (
                rf"\b(?i:between|on|both)\s+{_MONTH}\s+{_DAY}\s+and\s+{_DAY}"
                rf"{_NOT_A_COUNT}{_NOT_A_PLURAL}"
            ),
            rf"\b(?:{_DAY}[^\S\n]*(?:[-–—]|to|through)[^\S\n]*)?{_DAY}\s+{_MONTH}{_YEAR_AFTER}",
            # windows: "the last 10 days", "a 7-day average"
            (
                rf"(?i:\b{_WINDOW_WORD}\s+\d{{1,2}}\s+(?:days?|weeks?)\b)"
                r"(?!\s+of\s+(?:stock|cover|supply|inventory))"
            ),
            (
                r"\b\d{1,2}-(?:day|week)\s+"
                r"(?:(?:sales|order|revenue|trailing|rolling|moving|run)[ -]){0,2}"
                r"(?:average|avg|window|period|baseline|mean|rolling|rate|trend)\b"
            ),
            # counting the report's own items, and ordering words: "3 causes", "top 5", "#1", "(2)"
            (
                r"\b[1-9]\s+(?:(?:main|root|separate|proposed|other)\s+)?"
                r"(?:issues?|causes?|changes?|fixes|findings?|proposals?)\b"
            ),
            r"(?i:\btop[ -])[1-9]\b(?!\s?(?:%|percent\b))",
            r"(?<![\w$])#[1-9]\b",
            r"(?m:^[ \t#>*_-]*\d{1,2}[.)](?=[\s*]))",
            # "(1)" where a list item starts, not "very few days of cover (9)"
            r"(?:(?m:^)[ \t#>*_-]*|(?<=[.:;,] )|(?<= and )|(?<= then ))\([1-9]\)(?=\s)",
            r"(?<=— )\(1\)(?=\s)",
            r"\([1-4]\)(?=\s+(?:a|an|the)\s+(?!(?:day|week|month)\b))",  # "(1) a price rise"
            # policy limits, named as limits
            rf"{_LIMIT}(?=(?:[ -]{_QUALIFIER}){{0,4}}[ -]{_LIMIT_NOUN}\b)",
            (
                rf"(?i:\b(?:{_LIMIT_NOUN}(?:\s+of|\s+is)?|capped\s+at|at\s+most|no\s+more\s+than))"
                rf"\s+{_LIMIT}"
            ),
        )
    )
)
# "1) ... and 2) ..." in running text. Looked for outside brackets only, because the "2)" that
# closes "(stock: 2)" is not a marker.
_BRACKETED = re.compile(r"\([^()\n]*\)")
_INLINE_MARKER = re.compile(r"(?:(?<=[:;,.—] )|(?<= and )|(?<= then ))[1-9]\)")
# A range that runs backwards is not one: in "after Nov 20 to 12" the 12 is a quantity.
_RANGE = re.compile(
    rf"\b{_MONTH}\s+(?P<first>\d{{1,2}})(?:st|nd|rd|th)?\s*(?:[-–—]|to|through|and)\s*"
    rf"(?P<last>\d{{1,2}})\b(?!\s+{_MONTH})"
)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
# A plain filter on product ids: id = 'SKU-001', 'SKU-001' = id, LIKE, or IN (...).
_ID_EQUALS = re.compile(
    r"(?:(?<![!<>])=|\bLIKE\b)\s*'(SKU-\d+)'|'(SKU-\d+)'\s*=(?!=)", re.IGNORECASE
)
_ID_IN = re.compile(r"\bIN\s*\(([^()]*)\)", re.IGNORECASE)
_OR_NOT = re.compile(r"\b(?:OR|NOT)\b", re.IGNORECASE)
# These two uses of NOT leave a product filter meaning what it says.
_HARMLESS_NOT = re.compile(r"\bIS\s+NOT\s+NULL\b|\bNOT\s+(?=BETWEEN\b)", re.IGNORECASE)


@dataclass(frozen=True)
class Rendered:
    text: str  # safe to publish: whatever could not be traced has been cut out
    problems: list[str]
    refs: list[str]

    @property
    def ok(self) -> bool:
        return not self.problems


def render(
    template: str,
    evidence: Mapping[str, Evidence],
    *,
    products: Mapping[str, str] | None = None,
    known_values: Iterable[float] = (),
    subject: str | None = None,
) -> Rendered:
    """Substitute placeholders and cut out anything that cannot be traced.

    ``products`` maps product ids to names. ``known_values`` are numbers code already computed,
    such as a proposal's own price. ``subject`` is the product the text is about.
    """
    products = products or {}
    problems: list[str] = []
    refs: set[str] = set()
    edits: list[tuple[int, int, str]] = []  # (start, end, replacement) in the template

    for match in _PLACEHOLDER.finditer(template):
        ref, column = match["ref"], match["column"]
        result = evidence.get(ref)
        row = _find_row(result, match["row"])
        replacement = REDACTED
        if result is None or row is None or column not in row:
            problems.append(f"{match.group()} does not exist in the tool results")
        else:
            about = _about(row, result, products)
            # Refused if it is about another product, or is a total that takes others in.
            if subject is not None and about - {subject}:
                found = ", ".join(sorted(about))
                wanted = f"{subject} alone" if subject in about else subject
                problems.append(f"{match.group()} is a row about {found}, not {wanted}")
            else:
                replacement = format_value(row[column])
                refs.add(ref)
        edits.append((match.start(), match.end(), replacement))

    # Look for typed figures in what remains. Blanking with spaces keeps every position.
    rest = _blank(_PLACEHOLDER, template)
    for match in _MALFORMED.finditer(rest):
        problems.append("a placeholder is malformed: use {ref.column} or {ref[SKU-004].column}")
        edits.append((match.start(), match.end(), REDACTED))
    rest = _blank(_MALFORMED, rest)
    for pattern in _name_patterns(products.values()):
        rest = _blank(pattern, rest)
    allowed = {abs(float(value)) for value in known_values}
    for match in _NUMBER.finditer(_blank_non_figures(rest)):
        if _number(match.group()) not in allowed:
            problems.append(f"{match.group()!r} was typed directly; cite a tool result cell")
            edits.append((match.start(), match.end(), REDACTED))

    # Left to right, skipping what an earlier cut already covers (a placeholder inside a
    # malformed one), so that no offset is applied to text that has moved.
    text, done = "", 0
    for start, end, replacement in sorted(edits):
        if start >= done:
            text += template[done:start] + replacement
            done = end
    text += template[done:]
    return Rendered(text=text, problems=problems, refs=sorted(refs))


def _blank_non_figures(text: str) -> str:
    """Blank what has digits without stating a figure, keeping every position."""
    outside = text
    for _ in range(8):  # innermost first; no real sentence nests brackets deeper than this
        outside = _BRACKETED.sub(lambda match: " " * len(match.group()), outside)
    unmarked = text
    for marker in _INLINE_MARKER.finditer(outside):
        unmarked = unmarked[: marker.start()] + "  " + unmarked[marker.end() :]
    blanked = _blank(_NOT_A_FIGURE, unmarked)
    for found in _RANGE.finditer(text):
        if int(found["last"]) <= int(found["first"]):
            start, end = found.span("last")
            blanked = blanked[:start] + text[start:end] + blanked[end:]
    return blanked


def format_value(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool) or not isinstance(value, int | float):
        return str(value)
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.4f}".rstrip("0").rstrip(".")


def _find_row(result: Evidence | None, selector: str | None) -> dict[str, Any] | None:
    """A row by position, or by a value only that row holds (usually its product id)."""
    if result is None:
        return None
    if selector is None or re.fullmatch(r"\d{1,6}", selector):  # not "²", nor 5,000 digits
        index = int(selector or 0)
        return result.rows[index] if index < len(result.rows) else None
    matches = [row for row in result.rows if selector in row.values()]
    return matches[0] if len(matches) == 1 else None


def _about(row: dict[str, Any], result: Evidence, products: Mapping[str, str]) -> set[str]:
    """The products a cited row is about: those it names, else those the query filtered to."""
    cells = {value for value in row.values() if isinstance(value, str)}
    named = {pid for pid, name in products.items() if pid in cells or name in cells}
    return named or _filtered_products(result)


def _filtered_products(result: Evidence) -> set[str]:
    """Deliberately simple: a query with OR or NOT in it is not guessed at."""
    query = _HARMLESS_NOT.sub(" ", str(result.input.get("query", "")))
    where = re.search(r"\bWHERE\b", query, re.IGNORECASE)
    if where is None or _OR_NOT.search(query):
        return set()
    condition = query[where.end() :]
    ids = {left or right for left, right in _ID_EQUALS.findall(condition)}
    for group in _ID_IN.findall(condition):
        ids.update(re.findall(r"SKU-\d+", group))
    return ids


def _name_patterns(names: Iterable[str]) -> list[re.Pattern[str]]:
    """Product names, and the words in them that carry digits ("65W", "6-Pack"), are not figures.

    A length such as "2m" only counts beside another word of its name: alone it reads as millions.
    """
    names = sorted(names, key=len, reverse=True)
    phrases: set[str] = set()
    for name in names:
        words = [word.strip("()") for word in name.split()]
        for word in (w for w in words if any(c.isdigit() for c in w)):
            if re.fullmatch(r"[\d.]+m", word):
                others = [w for w in words if w != word]
                phrases.update(f"{word} {other}" for other in others)
                phrases.update(f"{other} {word}" for other in others)
            else:
                phrases.add(word)
    whole = [re.compile(re.escape(name)) for name in names]
    return whole + [
        re.compile(rf"(?<![\w.$]){re.escape(phrase)}(?![\w%])", re.IGNORECASE)
        for phrase in sorted(phrases, key=len, reverse=True)
    ]


def _blank(pattern: re.Pattern[str], text: str) -> str:
    return pattern.sub(lambda match: " " * len(match.group()), text)


def _number(text: str) -> float | None:
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None
