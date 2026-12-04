from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, Union

BinaryKind = Literal["have", "are"]

TERM_ORDER = {
    "Spring": 1,
    "Summer": 2,
    "Fall": 3,
}


def sort_semesters(semesters: list[str], reverse: bool = False) -> list[str]:
    """Sort semester labels like 'Fall 2026' chronologically (or reverse chronologically)."""
    def sort_key(sem: str) -> tuple[int, int]:
        parts = sem.strip().split()
        if len(parts) != 2:
            return (9999, 99)
        term, year = parts
        return (int(year), TERM_ORDER.get(term.title(), 99))

    return sorted(semesters, key=sort_key, reverse=reverse)


def semesters_forward(semesters: list[str]) -> list[str]:
    """Return semesters ordered from oldest to newest."""
    return sort_semesters(semesters, reverse=False)


def semesters_backward(semesters: list[str]) -> list[str]:
    """Return semesters ordered from newest to oldest."""
    return sort_semesters(semesters, reverse=True)


@dataclass(frozen=True)
class _BaseSpec:
    col: str
    is_filter: bool = False
    is_control: bool = False
    hide_control: bool = False
    is_x: bool = False
    is_y: bool = False
    is_count: bool = False
    is_table: bool = False
    filter_hidden_in: tuple[str, ...] = ()   # cards that must not offer this as a filter, e.g. ("time",)
    control_hidden_in: tuple[str, ...] = ()   # cards that must not offer this as a control
    label: str | None = None
    level_order: list[str] | None = None
    level_order_fn: Callable[[list[str]], list[str]] | None = None


@dataclass(frozen=True)
class CategoricalSpec(_BaseSpec):
    default_levels: list[str] = field(default_factory=list)
    value_labels: dict[str, str] = field(default_factory=dict)

    @property
    def is_categorical(self) -> bool:
        return True

    @property
    def is_binary(self) -> bool:
        return False

    @property
    def is_numeric(self) -> bool:
        return True


@dataclass(frozen=True)
class BinarySpec(_BaseSpec):
    kind: BinaryKind = "have"
    phrase: str | None = None
    value_labels: dict[int | str, str] = field(default_factory=dict)
    gained: str | None = None   # what a student did who newly has it, e.g. "gained a scholarship"
    lost: str | None = None     # what a student did who no longer has it, e.g. "lost their scholarship"

    @property
    def is_categorical(self) -> bool:
        return False

    @property
    def is_binary(self) -> bool:
        return True

    @property
    def is_numeric(self) -> bool:
        return True


@dataclass(frozen=True)
class NumericSpec(_BaseSpec):
    unit_label: str | None = None
    scale: float = 1.0

    @property
    def is_categorical(self) -> bool:
        return False

    @property
    def is_binary(self) -> bool:
        return False

    @property
    def is_numeric(self) -> bool:
        return True


VariableSpec = Union[CategoricalSpec, BinarySpec, NumericSpec]


VARIABLES: tuple[VariableSpec, ...] = (
    # --- Categorical variables ---
    CategoricalSpec(
        col="Chapter",
        is_filter=True,
        is_control=True,
        is_x=True,
        is_count=True,
        is_table=True,
        default_levels=["Ch 35", "Ch 33", "Ch 31", "Ch 1606"],
        level_order=["Ch 31", "Ch 33", "Ch 33 Partial", "Ch 35", "Ch 1606"],
    ),
    CategoricalSpec(
        col="Broad Type",
        is_filter=True,
        is_control=True,
        is_x=True,
        is_count=True,
        is_table=True,
        default_levels=["Veteran", "Family Member", "National Guard and Reserves"],
        level_order=["Veteran", "Family Member", "National Guard and Reserves"],
    ),
    CategoricalSpec(
        col="Degree Type",
        is_filter=True,
        is_control=True,
        is_x=True,
        is_count=True,
        is_table=True,
        default_levels=["Bachelors", "Associates", "Graduate Student"],
        level_order=["Bachelors", "Associates", "Graduate Student"],
    ),
    CategoricalSpec(
        col="Semester",
        is_control=True,
        is_table=True,
        hide_control=True,
        default_levels=['Fall 2026'],
        level_order_fn=semesters_forward,
    ),
    # --- Binary: "are" variables ---
        BinarySpec(
            col='New Student',
            kind='are',
            phrase='a new student at UM',
            is_filter=True,
            is_control=True,
            is_x=True,
            is_count=True,
            is_table=True,
            value_labels={1: 'New Student', 0: 'Returning Student'},
            control_hidden_in=("time",),
            filter_hidden_in=("time",),   # the time card compares new and returning students itself
        ),
    BinarySpec(
        col="Online",
        kind="are",
        phrase="online",
        is_filter=True,
        is_control=True,
        is_x=True,
        is_count=True,
        is_table=True,
        value_labels={1: "Online", 0: "In Person"},
    ),
    BinarySpec(
        col="Part Time",
        kind="are",
        phrase="part time",
        is_filter=True,
        is_control=True,
        is_x=True,
        is_count=True,
        is_table=True,
        value_labels={1: "Part Time", 0: "Full Time"},
    ),
    # --- Binary: "have" variables ---
    BinarySpec(
        col="Has Scholarship",
        kind="have",
        phrase="a scholarship",
        is_filter=True,
        is_control=True,
        is_x=True,
        is_y=True,
        is_count=True,
        is_table=True,
        value_labels={1: "Has Scholarship", 0: "No Scholarship"},
        gained="gained a scholarship",
        lost="lost their scholarship",
    ),
    BinarySpec(
        col="Has Scholarship, T&F Unrestricted",
        kind="have",
        phrase="an unrestricted T&F scholarship",
        is_filter=True,
        is_y=True,
        is_count=True,
        is_table=True,
        value_labels={1: "Has Unrestricted Scholarship", 0: "No Unrestricted Scholarship"},
        gained="gained an unrestricted T&F scholarship",
        lost="lost their unrestricted T&F scholarship",
    ),
    BinarySpec(
        col="Has Pell Grant",
        kind="have",
        phrase="a pell grant",
        is_filter=True,
        is_control=True,
        is_x=True,
        is_y=True,
        is_count=True,
        is_table=True,
        value_labels={1: "Has Pell Grant", 0: "No Pell Grant"},
        gained="began receiving a Pell Grant",
        lost="stopped receiving a Pell Grant",
    ),
    BinarySpec(
        col="Has Loan",
        kind="have",
        phrase="a loan",
        is_filter=True,
        is_control=True,
        is_x=True,
        is_y=True,
        is_count=True,
        is_table=True,
        value_labels={1: "Has Loan", 0: "No Loan"},
        gained="took out a loan",
        lost="no longer had a loan",
    ),
    BinarySpec(
        col="Has Private Loan",
        kind="have",
        phrase="a private loan",
        is_filter=True,
        is_y=True,
        is_table=True,
        value_labels={1: "Has Private Loan", 0: "No Private Loan"},
        gained="took out a private loan",
        lost="no longer had a private loan",
    ),
    BinarySpec(
        col="Has Student Health Insurance Plan",
        kind="have",
        phrase="a student health insurance plan",
        is_filter=True,
        is_y=True,
        is_table=True,
        value_labels={1: "Has SHIP", 0: "No SHIP"},
        gained="enrolled in a student health insurance plan",
        lost="no longer had a student health insurance plan",
    ),
    BinarySpec(
        col="Has Tuition Fully Covered by VA Benefits",
        kind="have",
        phrase="tuition fully covered by VA benefits",
        is_filter=True,
        is_y=True,
        is_count=True,
        is_table=True,
        value_labels={
            1: "Has Tuition Fully Covered by VA Benefits",
            0: "Has Tuition Left after VA Benefits",
        },
        gained="had their tuition fully covered by VA benefits",
        lost="no longer had their tuition fully covered by VA benefits",
    ),
    BinarySpec(
        col="Has Out of Pocket Tuition and Fee Expenses",
        kind="have",
        phrase="out-of-pocket tuition and fee expenses",
        is_filter=True,
        is_y=True,
        is_count=True,
        is_table=True,
        value_labels={
            1: "Has Out of Pocket T&F Expenses",
            0: "Has No Out of Pocket T&F Expenses",
        },
        gained="began having out-of-pocket tuition and fee expenses",
        lost="no longer had out-of-pocket tuition and fee expenses",
    ),
    BinarySpec(
        col="Transfer Ch 33",
        kind="are",
        phrase="transferred Ch 33 benefits",
        is_control=True,
    ),
    # --- Numeric variables ---
    NumericSpec(
        col="Tuition / 1000",
        is_control=True,
        label="Tuition",
        unit_label="thousand dollars",
        is_table=True,
    ),
)

_BY_COL: dict[str, VariableSpec] = {s.col: s for s in VARIABLES}


def spec_for(col: str) -> VariableSpec:
    return _BY_COL.get(col, _BaseSpec(col=col))


def filter_cols(card: str | None = None) -> list[str]:
    """Columns offered as filters. `card` names a card ("time") that hides some of them."""
    return [s.col for s in VARIABLES
            if s.is_filter and (card is None or card not in s.filter_hidden_in)]


def control_cols(card: str | None = None) -> list[str]:
    """Columns offered as controls. `card` names a card ("time") that hides some of them."""
    return [s.col for s in VARIABLES
            if s.is_control and not s.hide_control
            and (card is None or card not in s.control_hidden_in)]


def hidden_controls(card: str | None) -> list[str]:
    """Controls this card must never adjust for, even if one is ticked."""
    return [s.col for s in VARIABLES if card is not None and card in s.control_hidden_in]


def x_cols() -> list[str]:
    return [s.col for s in VARIABLES if s.is_x]


def y_cols() -> list[str]:
    return [s.col for s in VARIABLES if s.is_y]


def count_cols() -> list[str]:
    return [s.col for s in VARIABLES if s.is_count]


def table_cols() -> list[str]:
    return [s.col for s in VARIABLES if s.is_table]


def numeric_cols() -> list[str]:
    return [s.col for s in VARIABLES if isinstance(s, NumericSpec) or s.is_numeric]


def display_label(col: str) -> str:
    spec = spec_for(col)
    return spec.label or col


def value_labels_for(col: str) -> dict:
    spec = spec_for(col)
    if isinstance(spec, BinarySpec):
        return dict(spec.value_labels) if spec.value_labels else {1: "Yes", 0: "No"}
    if isinstance(spec, CategoricalSpec):
        return dict(spec.value_labels)
    return {}


def label_for(col: str, val) -> str:
    """Return the display label for a single raw value of a column."""
    labels = value_labels_for(col)
    if not labels:
        return str(val)
    if val in labels:
        return str(labels[val])
    if str(val) in labels:
        return str(labels[str(val)])
    return str(val)


def ordered_levels_for(col: str, present_levels) -> list:
    """Return unique observed levels ordered according to the column's VariableSpec."""
    spec = spec_for(col)
    present_list = list(dict.fromkeys(present_levels))
    present_set = set(present_list)

    if isinstance(spec, BinarySpec):
        return [v for v in (1, 0) if v in present_set]

    if spec.level_order_fn is not None:
        return spec.level_order_fn(present_list)

    preferred = spec.level_order or []
    ordered = [lvl for lvl in preferred if lvl in present_set]
    ordered_set = set(ordered)
    extras = sorted(
        (lvl for lvl in present_list if lvl not in ordered_set),
        key=lambda v: str(v),
    )
    return ordered + extras


def choices_for(col: str, df=None) -> dict[str, str]:
    spec = spec_for(col)
    labels = value_labels_for(col)
    if isinstance(spec, BinarySpec):
        return {str(k): str(v) for k, v in labels.items()}
    if df is not None and col in df.columns:
        raw_vals = df[col].dropna().unique().tolist()
        ordered = ordered_levels_for(col, raw_vals)
        return {str(v): label_for(col, v) for v in ordered}
    if isinstance(spec, CategoricalSpec) and spec.default_levels:
        return {str(v): label_for(col, v) for v in spec.default_levels}
    return {str(k): str(v) for k, v in labels.items()}


def _base_phrase(spec: BinarySpec) -> str:
    if spec.phrase:
        return spec.phrase.strip()
    if spec.kind == "have" and spec.col.startswith("Has "):
        return spec.col.removeprefix("Has ").strip().lower()
    return (spec.label or spec.col).strip().lower()


def binary_phrase(col: str, positive: bool = True) -> str:
    spec = spec_for(col)
    if not isinstance(spec, BinarySpec):
        noun = display_label(col).lower()
        return f"are {noun}" if positive else f"are not {noun}"
    p = _base_phrase(spec)
    if spec.kind == "are":
        return f"are {p}" if positive else f"are not {p}"
    return f"have {p}" if positive else f"do not have {p}"


def gained_phrase(col: str) -> str:
    """What a student did who did NOT have this outcome before and does now, e.g. 'gained a scholarship'.
    Set `gained` on the variable's spec to change it. The default is 'gained' plus the usual phrase."""
    spec = spec_for(col)
    if isinstance(spec, BinarySpec):
        return spec.gained or f"gained {_base_phrase(spec)}"
    return f"gained {display_label(col).lower()}"


def lost_phrase(col: str) -> str:
    """What a student did who had this outcome before and no longer does, e.g. 'lost their scholarship'.
    Set `lost` on the variable's spec to change it. The default is 'lost' plus the usual phrase."""
    spec = spec_for(col)
    if isinstance(spec, BinarySpec):
        return spec.lost or f"lost {_base_phrase(spec)}"
    return f"lost {display_label(col).lower()}"


def question_phrase(col: str) -> str:
    spec = spec_for(col)
    if isinstance(spec, BinarySpec):
        p = _base_phrase(spec)
        if spec.kind == "are":
            return f"being {p}"
        return f"having {p}"
    return display_label(col).lower()


def filter_clause(col: str, vals: list[str], choice_map: dict[str, str] | None = None) -> str | None:
    if not vals:
        return None
    spec = spec_for(col)
    if isinstance(spec, BinarySpec):
        if len(vals) == 1:
            return binary_phrase(col, positive=(vals[0] == "1"))
        names = [label_for(col, v) for v in vals]
        return f"who are {' or '.join(names)}"
    mapping = choice_map or {}
    names = [mapping.get(v, v) for v in vals]
    return f"whose {display_label(col).lower()} is {' or '.join(names)}"


def count_line_choices() -> dict[str, str]:
    out: dict[str, str] = {}
    for s in VARIABLES:
        if not s.is_count:
            continue
        if isinstance(s, CategoricalSpec):
            out[s.col] = f"are in each {display_label(s.col).lower()}"
        elif isinstance(s, BinarySpec):
            out[s.col] = binary_phrase(s.col, positive=True)
    return out


# Centralized field constants
FILTERS: list[str] = filter_cols()
TABLE_COLS: list[str] = table_cols()

DEFAULT_CATEGORICALS: dict[str, list[str]] = {
    s.col: list(s.default_levels)
    for s in VARIABLES
    if isinstance(s, CategoricalSpec) and s.default_levels
}

ALWAYS_CONTROLS: list[str] = ["Semester"]

_DEFAULT_CONTROL_PICKS: list[str] = [
    "Chapter",
    "Transfer Ch 33",
    "Degree Type",
    "Part Time",
    "Online",
    "Tuition / 1000",
]

CONTROLS_DIC: dict[str, list[str]] = {
    "defaults": [c for c in _DEFAULT_CONTROL_PICKS if c in control_cols()],
    "optionals": [c for c in control_cols() if c not in _DEFAULT_CONTROL_PICKS],
}

CONTROL_CHOICES: list[str] = control_cols()

NO_FILTER_PAIRS: list[set[str]] = [
    {"Has Scholarship", "Has Scholarship, T&F Unrestricted"},
    {"Transfer Ch 33", "Broad Type"},
]

NO_XY_PAIRS: list[set[str]] = [
    {"Has Scholarship", "Has Scholarship, T&F Unrestricted"},
]

COLINEAR: list[set[str]] = NO_FILTER_PAIRS + [{"Broad Type", "Chapter"}]