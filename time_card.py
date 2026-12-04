# time_card.py
# Module for exploring how an outcome [y] varies across semesters
# among filtered student characteristics between a start and end semester,
# broken out across four cohort tabs.

from html import escape

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from shiny import module, reactive, render, req, ui
from shinywidgets import output_widget, render_widget

import data
import stats
from shared import (
    C2,
    GRIZ_MAROON,
    compute_control_limits,
    controls_server,
    display_name,
    filter_frames,
    fmt_p,
    filter_scope_ui,
    filters_panel_ui,
    filters_server,
    pick_dataset,
    question_text,
    regression_tabs_ui,
    regression_table,
    regression_write_up,
    student_table_server,
    student_table_ui,
    SHARE_BAR_TEXT,
    current_outcome_int,
    outcome_choices,
    outcome_toggle_server,
    resolve_semester_range,
    semester_range_inputs,
    semester_range_server,
    style_bars,
    warning_alert,
    wire_bar_selection,
)
from variable_registry import (
    CONTROLS_DIC,
    binary_phrase,
    gained_phrase,
    lost_phrase,
    y_cols,
)

YS = y_cols()

# Exact tab labels requested for the four time-series views.
TAB_ALL = "All students"
TAB_NEW = "New students"
TAB_NEW_CHAR = "Students who did not have this characteristic the previous semester"
TAB_LOST_CHAR = "Students who lost this characteristic the following semester"
TABS = (TAB_ALL, TAB_NEW, TAB_NEW_CHAR, TAB_LOST_CHAR)

COHORT_NOTES = {
    TAB_ALL: None,
    TAB_NEW: None,
    TAB_NEW_CHAR: (
        "Note: Denominator is returning students in this semester who did not have "
        "this characteristic in the previous semester; proportion is the share who "
        "have it this semester."
    ),
    TAB_LOST_CHAR: (
        "Note: Denominator is students who have this characteristic this semester; "
        "proportion is the share who no longer have it in the following semester."
    ),
}


def _adjacent_semester(sem: str, offset: int) -> str | None:
    """Return the semester at `offset` steps (+1 next, -1 previous) in data.semesters."""
    if sem not in data.semesters:
        return None
    idx = data.semesters.index(sem) + offset
    return data.semesters[idx] if 0 <= idx < len(data.semesters) else None


def _earliest_semester() -> str | None:
    """The first semester in the data. Its students cannot be sorted into new and continuing,
    because nothing is known about the semester before it."""
    return data.semesters[0] if data.semesters else None


def _left_out(tab_name: str):
    """(semester, 'earliest' or 'latest', why) for the one semester a tab cannot judge, or None.
    New students, and students who did not have it the previous semester, need to know who was
    new or continuing, which is unknown for the earliest semester in the data. Students who lost it
    the following semester need the semester after, which does not exist for the latest one."""
    if not data.semesters:
        return None
    if tab_name in (TAB_NEW, TAB_NEW_CHAR):
        return (data.semesters[0], "earliest",
                "it isn't known whether its students were new or continuing")
    if tab_name == TAB_LOST_CHAR:
        return (data.semesters[-1], "latest",
                "it isn't known whether its students lost this characteristic the following semester")
    return None


def _bar_semesters(sems: list[str], tab_name: str) -> list[str]:
    """The semesters a tab can show: all of them, except the one it cannot judge (see _left_out)."""
    out = _left_out(tab_name)
    return [s for s in sems if not out or s != out[0]]


def _build_outcome_lookup(df: pd.DataFrame, y: str) -> dict[tuple, float]:
    """Map (Student ID, Semester) -> outcome value y for quick previous/next lookups."""
    if df.empty or "Student ID" not in df.columns or "Semester" not in df.columns:
        return {}
    clean = df[["Student ID", "Semester", y]].dropna(subset=[y]).drop_duplicates(
        subset=["Student ID", "Semester"]
    )
    return clean.set_index(["Student ID", "Semester"])[y].to_dict()


def _tab_denom_and_event(df: pd.DataFrame, y: str, tab_name: str) -> tuple[pd.Series, pd.Series]:
    """Return boolean masks `(in_denominator, event_occurs)` aligned to `df.index`.

    For Tabs #1 and #2, `event_occurs` is `y == 1` among `in_denominator`.
    For Tab #3, `in_denominator` is returning students who had `y == 0` in the
    previous semester, and `event_occurs` is `y == 1` in the current semester.
    For Tab #4, `in_denominator` is students with `y == 1` in the current semester,
    and `event_occurs` is `y == 0` in the following semester.
    """
    n = len(df)
    if n == 0:
        empty = pd.Series(dtype=bool, index=df.index)
        return empty, empty

    if tab_name == TAB_ALL:
        denom = pd.Series(True, index=df.index)
        event = df[y] == 1
        return denom, event

    if tab_name == TAB_NEW:
        if "New Student" not in df.columns:
            false_s = pd.Series(False, index=df.index)
            return false_s, false_s
        denom = df["New Student"] == 1
        event = denom & (df[y] == 1)
        return denom, event

    lookup = _build_outcome_lookup(df, y)

    if tab_name == TAB_NEW_CHAR:
        is_returning = (
            df["New Student"] != 1 if "New Student" in df.columns else pd.Series(True, index=df.index)
        )
        # Optional enrichment from data.col_is_new on returning students.
        returning_df = df[is_returning]
        newly_set: set[tuple] = set()
        if not returning_df.empty:
            info = data.col_is_new(returning_df, y)
            newly_col = f"Newly {y}"
            if info is not None and not info.empty and newly_col in info.columns:
                flagged = info[info[newly_col] == 1]
                if "Semester" in flagged.columns:
                    newly_set = set(zip(flagged["Student ID"], flagged["Semester"]))

        denom_list: list[bool] = []
        event_list: list[bool] = []
        for _, row in df.iterrows():
            if not is_returning.loc[row.name]:
                denom_list.append(False)
                event_list.append(False)
                continue
            prev_sem = _adjacent_semester(row["Semester"], -1)
            had_no_prev = prev_sem is not None and lookup.get((row["Student ID"], prev_sem)) == 0
            denom_list.append(bool(had_no_prev))
            if not had_no_prev:
                event_list.append(False)
            elif newly_set:
                event_list.append((row["Student ID"], row["Semester"]) in newly_set and row[y] == 1)
            else:
                event_list.append(row[y] == 1)

        return (
            pd.Series(denom_list, index=df.index, dtype=bool),
            pd.Series(event_list, index=df.index, dtype=bool),
        )

    if tab_name == TAB_LOST_CHAR:
        denom_list = []
        event_list = []
        for _, row in df.iterrows():
            has_now = row[y] == 1
            denom_list.append(bool(has_now))
            if not has_now:
                event_list.append(False)
                continue
            next_sem = _adjacent_semester(row["Semester"], +1)
            lost_next = next_sem is not None and lookup.get((row["Student ID"], next_sem)) == 0
            event_list.append(bool(lost_next))

        return (
            pd.Series(denom_list, index=df.index, dtype=bool),
            pd.Series(event_list, index=df.index, dtype=bool),
        )

    false_s = pd.Series(False, index=df.index)
    return false_s, false_s


def _semester_summary_for_tab(
    df: pd.DataFrame,
    y: str,
    sems: list[str],
    tab_name: str,
    masks=None,
) -> pd.DataFrame:
    """Compute semester-level proportion (event / denominator) across `sems`.
    masks is the result of _tab_denom_and_event(df, y, tab_name) if it is already known.
    The semester a tab cannot judge (see _left_out) gets no bar."""
    sems = _bar_semesters(sems, tab_name)
    if not sems:
        return pd.DataFrame(columns=["Semester", "proportion", "count_label"])

    denom, event = masks if masks is not None else _tab_denom_and_event(df, y, tab_name)
    work = pd.DataFrame(
        {
            "Semester": df["Semester"],
            "denom": denom.astype(int),
            "event": event.astype(int),
        },
        index=df.index,
    )

    grouped = (
        work.groupby("Semester")[["event", "denom"]]
        .sum()
        .reindex(sems, fill_value=0)
    )
    grouped["proportion"] = grouped.apply(
        lambda r: (r["event"] / r["denom"]) if r["denom"] > 0 else 0.0,
        axis=1,
    )
    out = grouped.reset_index().rename(columns={"index": "Semester"})
    out["count_label"] = out["event"].astype(str) + "/" + out["denom"].astype(str)
    return out[["Semester", "proportion", "count_label"]]


def _table_cohort_rows(
    df: pd.DataFrame,
    y: str,
    tab_name: str,
    outcome_val: int,
) -> pd.DataFrame:
    """Filter rows for the drill-down table to match the active tab and outcome toggle."""
    if df.empty:
        return df.iloc[0:0]

    denom, event = _tab_denom_and_event(df, y, tab_name)

    if tab_name in (TAB_ALL, TAB_NEW):
        return df[denom & (df[y] == outcome_val)]

    # For Tabs #3 and #4, show rows in the tab's denominator matching the outcome choice:
    # '1' -> students who experienced the transition (event == True)
    # '0' -> students in the denominator who did not experience the transition
    if outcome_val == 1:
        return df[denom & event]
    return df[denom & (~event)]


# ---------------------------------------------------------------------------
# Comparing two semesters (All students tab only)
# ---------------------------------------------------------------------------

_COMPARE_NOTE = (
    "The comparison is adjusted for the controls ticked here. Controls are hidden if they match "
    "the outcome, overlap with an active filter, or are left with only one value among the "
    "students being compared. Whether a student is new is not offered as a control."
)

_SHAPLEY_ORDER = ("depart", "new", "returning", "cont_gain", "cont_loss")
_TURNOVER_KEYS = ("depart", "new", "returning")
_STATUS_KEYS = ("cont_gain", "cont_loss")
_TURNOVER = "student turnover"


def _question_filters(q: dict) -> dict:
    return {col: list(vals) for col, vals in q["filters"]}


def _compare_frames(q: dict) -> dict:
    """Filtered rows for the two semesters being compared. On the other tabs the whole semester
    range is needed, because who is in the group depends on the semester before or after."""
    sems = list(q["sems"]) if q["sems"] else [q["earlier"], q["later"]]
    return filter_frames(sems, _question_filters(q))


def _range_rows(frames: dict, y: str, sems) -> pd.DataFrame:
    """The rows the graph is drawn from: students with a known outcome in the semester range."""
    df = pick_dataset(frames, [y, "New Student"])
    return df[df["Semester"].isin(list(sems)) & df[y].notna()].copy()


def _cohort_outcome(base: pd.DataFrame, masks, later: str, earlier: str) -> pd.Series:
    """For the students a tab counts, in the two compared semesters: 1 if they have what the tab
    counts, 0 if not. It uses the graph's own masks, so the comparison tests the difference the
    bars show. `base` and `masks` come from _range_rows and _tab_denom_and_event."""
    denom, event = masks
    inside = denom & base["Semester"].isin([later, earlier])
    return event[inside].astype(int)


def _compare_rows(frames: dict, y: str, outcome: pd.Series | None = None):
    """cols -> the rows being compared (like pick_dataset). With an outcome (the other tabs), only
    the students in the tab's group are kept, and y is replaced by that 1/0 outcome."""
    def rows(cols):
        df = pick_dataset(frames, cols)
        if outcome is None:
            return df
        df = df[df.index.isin(outcome.index)].copy()
        df[y] = outcome.reindex(df.index)
        return df
    return rows


def _question_rows(q: dict, frames: dict):
    """cols -> the rows for question q. All students: everyone in the two semesters. Other tabs:
    only that tab's group. New Student is never used as a filter, only to tell new from returning."""
    y = q["y"]
    if q["tab"] == TAB_ALL:
        return _compare_rows(frames, y)
    base = _range_rows(frames, y, q["sems"])
    masks = _tab_denom_and_event(base, y, q["tab"])
    return _compare_rows(frames, y, _cohort_outcome(base, masks, q["later"], q["earlier"]))


def _cohort_text(tab: str, y: str) -> tuple[str | None, str | None]:
    """(who the records are about, what the outcome is) in words, for the write-up. (None, None)
    for all students."""
    thing = _holding(y)[1]
    if tab == TAB_NEW:
        return "new students", None
    if tab == TAB_NEW_CHAR:
        return (f"returning students who did not have {thing} in the previous semester",
                f"to start having {thing}")
    if tab == TAB_LOST_CHAR:
        return f"students who have {thing}", f"to stop having {thing} the following semester"
    return None, None


def _cohort_problem(q: dict, df: pd.DataFrame) -> str | None:
    """Why this tab's group cannot be compared between the two semesters, or None. `df` holds the
    group's rows in those semesters."""
    sems, later, earlier = list(q["sems"]), q["later"], q["earlier"]
    out = _left_out(q["tab"])
    if out and out[0] in (earlier, later):
        return (f"{out[0]} is the {out[1]} semester in the data, and {out[2]}, so this tab can't use it. "
                f"Compare {'later' if out[1] == 'earliest' else 'earlier'} semesters.")
    if q["tab"] == TAB_NEW_CHAR:
        prev = _adjacent_semester(earlier, -1)
        if prev is None:
            return (f"This group is defined by the semester before {earlier}, and there is no earlier "
                    "semester in the data. Compare later semesters.")
        if prev not in sems:
            return (f"This group is defined by the semester before {earlier} ({prev}), which is outside "
                    f"the selected semester range. Start the range at {prev}, or compare later semesters.")
    if q["tab"] == TAB_LOST_CHAR:
        nxt = _adjacent_semester(later, +1)
        if nxt is not None and nxt not in sems:
            return (f"This group is defined by the semester after {later} ({nxt}), which is outside "
                    f"the selected semester range. End the range at {nxt}, or compare earlier semesters.")
    group = _cohort_text(q["tab"], q["y"])[0]
    empty = [s for s in (earlier, later) if not (df["Semester"] == s).any()]
    if empty:
        return f"There are no {group} in {' or '.join(empty)}, so the two semesters cannot be compared."
    return None


def _compare_limits(q: dict, rows) -> dict:
    """Which controls the filters and the compared students rule out (same idea as the analysis card)."""
    return compute_control_limits(_question_filters(q), rows, card="time")


def _compare_regression(q: dict, rows, limits: dict, controls) -> dict:
    y = q["y"]
    controls = stats.clean_controls("Semester", y, list(controls), **limits)
    df = rows([y] + controls)
    if q["tab"] != TAB_ALL:
        problem = _cohort_problem(q, df)
        if problem:
            return {"error": problem}
    return stats.semester_regression(
        df, y, q["later"], q["earlier"], controls=controls, **limits
    )


def _compare_decomposition(q: dict, frames: dict) -> dict:
    # `data.rdata` is the full, unfiltered list of students, used to tell new from returning.
    filtered = pick_dataset(frames, [q["y"], "New Student"])
    return stats.decompose_semesters(filtered, data.rdata, q["y"], q["later"], q["earlier"])


def _semester_p(reg: dict) -> float:
    """p-value of the semester difference in a no-controls regression (its only row)."""
    return float(reg["marginal effects"].summary_frame().iloc[0, 3])


def _holding(y: str) -> tuple[str, str]:
    """('have a scholarship', 'a scholarship') for the outcome y."""
    holds = binary_phrase(y, True)
    thing = holds[len("have "):] if holds.startswith("have ") else display_name(y).lower()
    return holds, thing


def _shapley_labels(y: str, earlier: str) -> dict[str, str]:
    return {
        "depart": "students who graduated or otherwise left",
        "new": f"students who first enrolled after {earlier}",
        "returning": "students who returned after a break",
        "cont_gain": f"continuing students who {gained_phrase(y)}",
        "cont_loss": f"continuing students who {lost_phrase(y)}",
    }


def _shapley_keys(d: dict, decimals: int = 1) -> list[str]:
    """Sources of change to show. Returning students (back after a gap, not new) are left out
    when they have no effect, so the usual four-source story is unchanged."""
    tiny = 0.5 * 10 ** (-decimals)
    keys = list(_SHAPLEY_ORDER)
    if abs(d["contrib_pp"]["returning"]) < tiny and d["contrib_students"]["returning"] == 0:
        keys.remove("returning")
    return keys


def _total_p(reg: dict, d: dict, component_sig: dict) -> float | None:
    """p-value of the total change. Normally it is the 'No other adjustments' regression's. If
    students who moved into or out of the filtered group were left out of the breakdown, the
    regression is about a different set of students, so the same re-draws as the rows are used."""
    if d["counts"].get("n_switched", 0):
        return component_sig["total_p"]
    return _semester_p(reg) if "error" not in reg else None


def _shapley_table_html(d: dict, y: str, later: str, earlier: str, decimals: int = 1,
                        component_sig: dict | None = None, total_p: float | None = None) -> str:
    """The Shapley table. component_sig is stats.shapley_significance(d); total_p is the p-value
    of the whole change (see _total_p). Rows with p < stats.SIG are highlighted, as in the
    regression tables."""
    holds, thing = _holding(y)
    labels = _shapley_labels(y, earlier)
    cn = d["counts"]
    p_by_key = (component_sig or {}).get("p", {})

    def pp(v):
        s = f"{v:+.{decimals}f}"
        return f"{0:.{decimals}f}" if float(s) == 0 else s

    def num(v):
        return f"{v:+,}" if v else "0"

    def row(label, pp_text, n_text, p, bold=False):
        if p is not None and p < stats.SIG:
            style = f' style="background-color:{C2} !important;font-weight:600;"'
        else:
            style = ' style="font-weight:600;"' if bold else ""
        p_text = "&ndash;" if p is None else escape(fmt_p(p))
        cells = (escape(label), pp_text, n_text, p_text)
        return "<tr>" + "".join(f"<td{style}>{c}</td>" for c in cells) + "</tr>"

    rows = [
        row(labels[k][0].upper() + labels[k][1:], pp(d["contrib_pp"][k]),
            num(d["contrib_students"][k]), p_by_key.get(k))
        for k in _shapley_keys(d, decimals)
    ]
    change = cn["n_with_scholarship_end"] - cn["n_with_scholarship_start"]
    rows.append(row("Total change", pp(d["total_pp"]), num(change), total_p, bold=True))

    caption = (
        f"<p><b>Share of students who {escape(holds)}:</b> {d['share_start']:.1f}% in "
        f"{escape(earlier)} to {d['share_end']:.1f}% in {escape(later)}.</p>"
    )
    header = (
        "<th>Source of the change</th>"
        f"<th>Change in the share of students who {escape(holds)} (percentage points)</th>"
        f"<th>Change in the number of students who {escape(holds)}</th>"
        "<th>p-value</th>"
    )
    n_out = cn.get("n_switched", 0)
    left_out = ""
    if n_out:
        left_out = (
            f'<p class="text-muted small">{n_out:,} student{"" if n_out == 1 else "s"} '
            f'{"was" if n_out == 1 else "were"} left out of this breakdown because '
            f'{"their" if n_out > 1 else "the student&rsquo;s"} characteristics changed between '
            f"{escape(earlier)} and {escape(later)}, moving them into ({cn['n_switched_in']:,}) or out of "
            f"({cn['n_switched_out']:,}) the filtered group while still enrolled. The numbers above "
            "cover all other students, so they can differ slightly from the regression, "
            "which includes everyone.</p>"
        )
    total_source = (
        "the same re-draws" if n_out else "the &ldquo;No other adjustments&rdquo; regression"
    )
    note = (
        '<p class="text-muted small">Each row is the average effect on the share of counting that group&rsquo;s change, '
        "across every order in which the changes could be counted (a Shapley "
        "decomposition). Because the order matters, a row can differ from a plain comparison "
        f"of that group with everyone else. The rows add up to the total. Rows with p &lt; {stats.SIG} are highlighted. "
        f"Each source&rsquo;s p-value comes from recomputing this table on {stats.N_BOOT:,} random "
        f"re-draws of the same students; the total&rsquo;s comes from {total_source}.</p>"
    )
    return (
        f'{caption}<table class="table table-sm"><thead><tr>{header}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table>{left_out}{note}"
    )


def describe_shapley(d, y, later, earlier, significant, decimals=1,
                     dominance_share=0.8, minor_share=0.1, component_sig=None):
    """Explain a Shapley decomposition in a few short paragraphs.

    d            : the dict from stats.decompose_semesters (contributions and counts)
    y            : the outcome column, used to word the text
    later, earlier : the two semesters
    significant  : is the overall change statistically significant? If not, there is nothing to
                   explain and the text is empty ("").
    Returning students (back after a gap, not new) are described only when they have an effect.
    dominance_share : one or two sources making up at least this share of all movement, all
                   pushing the same way as the total, are said to drive the change
    minor_share  : a source smaller than this fraction of the largest is called small
    component_sig : optional {source: is its own change statistically significant?}, from
                   stats.shapley_significance (its 'status' entry is the two groups of continuing
                   students taken together). A source that is not significant gets one sentence
                   and nothing more. If both groups of continuing students are significant but
                   their combined effect is not, the text says so. If None, every source is
                   treated as significant.
    """
    if not significant:
        return ""
    start, end = earlier, later
    cn = d["counts"]
    holds, thing = _holding(y)
    share_of = f"the share of students who {holds}"
    LABEL = _shapley_labels(y, start)
    natural = _shapley_keys(d, decimals)
    vals = {k: d["contrib_pp"][k] for k in natural}
    total = d["total_pp"]
    tiny = 0.5 * 10 ** (-decimals)              # anything smaller rounds to zero

    def sgn(x):
        return 0 if abs(x) < tiny else (1 if x > 0 else -1)

    sg = {k: sgn(v) for k, v in vals.items()}
    stotal = sgn(total)

    def pp(x):
        return f"{abs(x):.{decimals}f} percentage points"

    def pp_adj(x):
        return f"{abs(x):.{decimals}f} percentage point"

    def cap(s):
        return s[0].upper() + s[1:]

    def join(items):
        return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

    def students(n, one, many):
        return f"{n:,} {one if n == 1 else many}"

    verb = {1: "increased", -1: "decreased"}
    noun = {1: "increase", -1: "decrease"}
    STATUS = f"changes among continuing students in who has {thing}"
    FAMILY = {**{k: _TURNOVER for k in _TURNOVER_KEYS}, **{k: STATUS for k in _STATUS_KEYS}}
    turnover = [k for k in _TURNOVER_KEYS if k in natural]

    def csig(k):
        """Is this source's own change statistically significant? (True when unknown.)"""
        return True if component_sig is None else bool(component_sig.get(k, True))

    unsig = [k for k in natural if not csig(k)]
    # Gained and lost are each significant, pull in opposite directions, but not together.
    offset = []
    if (component_sig is not None and not component_sig.get("status", True)
            and all(k in natural and csig(k) and sg[k] for k in _STATUS_KEYS)
            and sg[_STATUS_KEYS[0]] != sg[_STATUS_KEYS[1]]):
        offset = list(_STATUS_KEYS)

    # ---------- second sentence: change in the number of holders, with enrollment ----------
    enr_start, enr_end = cn["n_enrolled_start"], cn["n_enrolled_end"]
    hc = cn["n_with_scholarship_end"] - cn["n_with_scholarship_start"]
    e = enr_end - enr_start

    def headcount_sentence():
        """The change in the number of holders, then (in parentheses) the change in total enrollment."""
        if hc == 0:
            first = f"The same number of students {holds} in {end} as in {start}."
        else:
            who = "student has" if abs(hc) == 1 else "students have"
            first = f"{abs(hc):,} {'more' if hc > 0 else 'fewer'} {who} {thing} in {end} compared to {start}."
        lead, also = "", ""
        if hc != 0 and e != 0:
            if (hc > 0) == (e > 0):
                also = "also "
            else:
                lead = "By contrast, "
        elif hc == 0 and e == 0:
            also = "also "
        elif hc != 0 and e == 0:
            lead = "By contrast, "
        subject = f"{lead}total enrollment" if lead else "Total enrollment"
        if e == 0:
            second = f"{subject} was {also}unchanged at {students(enr_end, 'student', 'students')}."
        else:
            second = (f"{subject} {also}{'grew' if e > 0 else 'fell'} by "
                      f"{students(abs(e), 'student', 'students')}, from {enr_start:,} to {enr_end:,}.")
        return f"{first} ({second})"

    # ---------- count sentences for the two groups of continuing students ----------
    def have_verb(n):
        return f"has {thing}" if n == 1 else f"have {thing}"

    def count_sentence(key):
        if key == "cont_gain":
            dn, n = cn["n_prev_without_scholarship"], cn["n_cont_gain"]
            return (f"Of the {students(dn, 'continuing student', 'continuing students')} who did not have "
                    f"{thing} in {start}, {n:,} {gained_phrase(y)} in {end}.")
        dn, n = cn["n_prev_with_scholarship"], cn["n_cont_loss"]
        return (f"Of the {students(dn, 'continuing student', 'continuing students')} who had "
                f"{thing} in {start}, {n:,} {lost_phrase(y)} in {end}.")

    def with_counts(text, keys):
        return " ".join([text] + [count_sentence(k) for k in keys])

    # ---------- turnover groups: who they were, and what their coming or going did ----------
    _TURN_COUNTS = {
        "depart": ("n_depart_total", "n_depart_with_scholarship"),
        "new": ("n_new_total", "n_new_with_scholarship"),
        "returning": ("n_returning_total", "n_returning_with_scholarship"),
    }

    def rate(n, t):
        return 100.0 * n / t if t else 0.0

    def pct(n, t):
        return f"{rate(n, t):.1f}%"

    def likelihood(key):
        """+1 / 0 / -1: is this group more / about as / less likely to have the outcome than the
        students it is compared with? Students who left are compared with the students who stayed;
        new and returning students with everyone enrolled in the earlier semester. Worked out from
        the counts (rounded the way they are shown), not from the sign of the contribution."""
        t, n = cn[_TURN_COUNTS[key][0]], cn[_TURN_COUNTS[key][1]]
        if key == "depart":
            stay = cn["n_prev_without_scholarship"] + cn["n_prev_with_scholarship"]
            base = rate(cn["n_prev_with_scholarship"], stay)
        else:
            base = d["share_start"]
        mine, base = round(rate(n, t), decimals), round(base, decimals)
        return 0 if mine == base else (1 if mine > base else -1)

    def turnover_subject(key):
        """The group as a sentence subject, and 'was' / 'were'."""
        one = cn[_TURN_COUNTS[key][0]] == 1
        subject = {
            "depart": (f"The student from {start} who left before {end}" if one
                       else f"The students from {start} who left before {end}"),
            "new": (f"The student who first enrolled after {start}" if one
                    else f"Students who first enrolled after {start}"),
            "returning": ("The student who returned after a break" if one
                          else "Students who returned after a break"),
        }[key]
        return subject, ("was" if one else "were")

    def turnover_comparison(key):
        """Plain comparison, used only where no effect is claimed (groups with no effect)."""
        subject, be = turnover_subject(key)
        other = "other students" if key == "depart" else "students"
        c = likelihood(key)
        if c == 0:
            return f"{subject} {be} about as likely to have {thing} as {other} in {start}."
        return f"{subject} {be} {'more' if c > 0 else 'less'} likely to have {thing} than {other} in {start}."

    def turnover_counts(key):
        t, n = cn[_TURN_COUNTS[key][0]], cn[_TURN_COUNTS[key][1]]
        if key == "depart":
            return f"{n:,} of {t:,} ({pct(n, t)}) had {thing}."
        return f"{n:,} of {t:,} ({pct(n, t)}) {have_verb(n)} in {end}."

    # ---------- classify sources: major / minor / zero ----------
    # Only significant sources are described; the rest get one sentence (see unsig_sentence).
    described = [k for k in natural if csig(k) and k not in offset]
    largest = max((abs(vals[k]) for k in described), default=0.0)
    minor = [k for k in described if sg[k] and abs(vals[k]) < minor_share * largest]
    major = [k for k in described if sg[k] and k not in minor]
    zero = [k for k in described if not sg[k]]

    # ---------- are one or two sources driving the change? ----------
    dominant = []
    if stotal != 0:
        order = sorted(natural, key=lambda k: abs(vals[k]), reverse=True)
        mags = [abs(vals[k]) for k in order]
        total_abs = sum(mags)
        for n_top in (1, 2):
            if mags[n_top - 1] >= tiny and sum(mags[:n_top]) >= dominance_share * total_abs:
                cand = order[:n_top]
                if all(sg[c] == stotal and csig(c) and c not in offset for c in cand):
                    dominant = [c for c in natural if c in cand]
                break

    # ---------- paragraph builders ----------
    prev = 0          # direction of the most recent paragraph, used for "also" / "However,"
    forces = []       # (name, value) for each major piece described, used in the closing
    paragraphs = []

    def connect(subject, s, contrast):
        if prev and s != prev:
            return f"{contrast} ", subject, ""
        return "", cap(subject), ("also " if prev else "")

    def single(key, contrast="However,"):
        nonlocal prev
        s = sg[key]
        lead, subj, also = connect(LABEL[key], s, contrast)
        prev = s
        forces.append((LABEL[key], vals[key]))
        return with_counts(f"{lead}{subj} {also}{verb[s]} the share by {pp(vals[key])}.", [key])

    def grouped(label, keys):
        nonlocal prev
        total_g = sum(vals[k] for k in keys)
        s = sgn(total_g)
        lead, subj, also = connect(label, s, "However,")
        prev = s
        forces.append((label, total_g))
        parts = [f"{LABEL[k]} accounting for {pp(vals[k])} of the {noun[s]}" for k in keys]
        text = f"{lead}{subj} {also}{verb[s]} the share by {pp(total_g)}, with {join(parts)}."
        return with_counts(text, keys)

    def family(keys, contrast):
        ms = [k for k in keys if k in major]
        if len(ms) >= 2 and len({sg[k] for k in ms}) == 1:
            paragraphs.append(grouped(FAMILY[ms[0]], ms))
        else:
            for i, k in enumerate(ms):
                paragraphs.append(single(k, contrast if i else "However,"))

    def offset_paragraph():
        """Gained and lost are each significant, but together they are not."""
        a, b = _STATUS_KEYS
        net = vals[a] + vals[b]
        s = sgn(net)
        net_text = f"a net {noun[s]} of {pp(net)}" if s else "essentially no net change"
        text = (f"{cap(LABEL[a])} {verb[sg[a]]} the share by {pp(vals[a])}, and {LABEL[b]} "
                f"{verb[sg[b]]} it by {pp(vals[b])}. Each of these changes is statistically "
                f"significant on its own, but taken together they amount to {net_text}, which "
                "is not statistically significant.")
        return with_counts(text, [a, b])

    def unsig_sentence():
        """One sentence for the sources that are not statistically significant."""
        if len(unsig) == len(natural):
            return "The change in the share is statistically significant, but none of the individual sources of change is significant on its own."
        names = []
        for fam, keys in ((_TURNOVER, turnover), (STATUS, list(_STATUS_KEYS))):
            us = [k for k in keys if k in unsig]
            names += [fam] if len(us) == len(keys) and len(keys) >= 2 else [LABEL[k] for k in us]
        return f"{cap(join(names))} did not have a statistically significant effect on the share."

    share_named = False       # the first turnover paragraph spells out which share is meant

    def rates_text(group_rate, other_rate):
        """Both rates as percentages, with enough decimals that they do not look equal."""
        for dec in range(decimals, decimals + 6):
            g, o = f"{group_rate:.{dec}f}%", f"{other_rate:.{dec}f}%"
            if g != o:
                break
        return g, o

    def turnover_reason(key):
        """One sentence comparing the group with the students it is measured against, with the
        counts, or None. It is the comparison behind the sign of the table's number, found by
        stats.turnover_benchmark, so it is true whenever that number is not zero. Usually the
        others are the students who stayed (for leavers) or everyone enrolled in the earlier
        semester (for arrivals). If that comparison would point the other way, it names the
        changes counted first."""
        # Prefer a comparison that does not need a source that is not significant.
        b = (stats.turnover_benchmark(d, key, allowed=[k for k in _SHAPLEY_ORDER if csig(k)])
             or stats.turnover_benchmark(d, key))
        if b is None:
            return None
        t, n = cn[_TURN_COUNTS[key][0]], cn[_TURN_COUNTS[key][1]]
        g, o = rates_text(b["group_rate"], b["other_rate"])
        if b["counted"]:
            others = ("the other students once the changes from "
                      f"{join([LABEL[c] for c in b['counted']])} are counted")
        else:
            others = "the students who stayed" if key == "depart" else f"everyone enrolled in {start}"
        subject, be = turnover_subject(key)
        when = "" if key == "depart" else f" in {end}"
        how = "less" if b["lower"] else "more"
        return (f"{subject} {be} {how} likely to have {thing}{when} than {others} "
                f"({n:,} of {t:,}, or {g}, compared with {o}).")

    def turnover_detail(key):
        """Who they were and how they compare, for a group whose effect is stated elsewhere."""
        return turnover_reason(key) or f"{turnover_comparison(key)} {turnover_counts(key)}"

    def turnover_paragraph(key):
        """How the group compares, then what their coming or going did to the share."""
        nonlocal prev, share_named
        prev = sg[key]
        forces.append((LABEL[key], vals[key]))
        what = "share" if share_named else f"share of students who {holds}"
        share_named = True
        act = {"depart": "their departure", "new": "their arrival", "returning": "their return"}[key]
        change = f"{act} {'raised' if sg[key] > 0 else 'lowered'} the {what} by {pp(vals[key])}."
        reason = turnover_reason(key)
        if reason is None:
            return " ".join([turnover_comparison(key), turnover_counts(key), cap(change)])
        return f"{reason} Because of this, {change}"

    def zero_effect_sentence(key):
        """A group that came or went but did not move the share: who they were, and what they
        did to the NUMBER of students with the outcome."""
        n = cn[_TURN_COUNTS[key][1]]
        c = likelihood(key)
        act = {"depart": "departure", "new": "arrival", "returning": "return"}[key]
        head = f"{turnover_comparison(key)} {turnover_counts(key)}"
        if not n:
            return f"{head} Their {act} did not change the share."
        did = "removed" if key == "depart" else "added"
        verb_ = "had" if key == "depart" else ("has" if n == 1 else "have")
        who = f"{n:,} student who {verb_} {thing}" if n == 1 else f"{n:,} students who {verb_} {thing}"
        if c == 0:
            return f"{head} Their {act} {did} {who}, but did not change the share."
        return f"{head} Their {act} {did} {who}, but there were too few of them to change the share."

    # ---------- paragraph 1: the overall change ----------
    if stotal == 0:
        opening = f"{cap(share_of)} was essentially unchanged from {start} to {end}."
    else:
        opening = f"{cap(share_of)} {verb[stotal]} by {pp(total)} from {start} to {end}."
    opening += " " + headcount_sentence()

    maj_pos = any(vals[k] > 0 for k in major)
    maj_neg = any(vals[k] < 0 for k in major)
    if dominant:
        names = (_TURNOVER if len(dominant) == 2 and all(k in _TURNOVER_KEYS for k in dominant)
                 else join([LABEL[k] for k in dominant]))
        opening += f" The {noun[stotal]} in the share was driven mainly by {names}."
    elif maj_pos and maj_neg:
        opening += (" The net change in the share reflects forces pulling in opposite directions."
                    if stotal else
                    " The lack of overall change hides forces pulling in opposite directions.")
    elif len(major) >= 2:
        direction = 1 if maj_pos else -1
        if unsig or offset or any(sg[k] == -direction for k in minor):
            opening += " The main sources of change all pushed the share in the same direction."
        else:
            opening += " Every source of change pushed the share in the same direction."
    paragraphs.append(opening)

    # ---------- body: only the major sources ----------
    for k in turnover:
        if k in major:
            paragraphs.append(turnover_paragraph(k))
    family(list(_STATUS_KEYS), "However,")
    if offset:
        paragraphs.append(offset_paragraph())

    # ---------- small and zero sources ----------
    tail = []
    if minor:
        clauses = [f"{LABEL[k]} {verb[sg[k]]} the share by only {pp(vals[k])}" for k in minor]
        if len(clauses) == 1:
            tail.append(f"{cap(clauses[0])}, which is small relative to the other sources of change.")
        else:
            if len(clauses) == 2 and sg[minor[0]] != sg[minor[1]]:
                body = f"{clauses[0]}, while {clauses[1]}"
            else:
                body = join(clauses)
            tail.append(f"The other sources of change were small: {body}.")
        tail += [turnover_detail(k) if k in turnover else count_sentence(k) for k in minor]
    zero_turn = [k for k in turnover if k in zero and cn[_TURN_COUNTS[k][0]] > 0]
    for k in zero_turn:
        tail.append(zero_effect_sentence(k))
    zero_rest = [k for k in zero if k not in zero_turn]
    if zero_rest:
        names = []
        for fam, keys in ((_TURNOVER, turnover), (STATUS, list(_STATUS_KEYS))):
            zs = [k for k in keys if k in zero_rest]
            names += [fam] if len(zs) == len(keys) and len(keys) >= 2 else [LABEL[k] for k in zs]
        tail.append(f"{cap(join(names))} had essentially no effect on the share.")
    if unsig:
        tail.append(unsig_sentence())
    if tail:
        paragraphs.append(" ".join(tail))

    # ---------- closing: how the major pieces added up ----------
    if dominant:
        return "\n\n".join(paragraphs)

    if stotal == 0:
        result = f"essentially no change in {share_of}"
    else:
        result = f"a {pp_adj(total)} {'increase' if total > 0 else 'drop'} in {share_of}"

    def phrase(group, word):
        names = join([nm for nm, _ in group])
        return f"the {word if len(group) == 1 else word + 's'} from {names}"

    pos = [(nm, v) for nm, v in forces if v > 0]
    neg = [(nm, v) for nm, v in forces if v < 0]
    if pos and neg:
        ps, ns = sum(v for _, v in pos), -sum(v for _, v in neg)
        p_phr, n_phr = phrase(pos, "increase"), phrase(neg, "decrease")
        if abs(ps - ns) < tiny:
            paragraphs.append(f"On balance, {p_phr} and {n_phr} nearly cancelled each other out, "
                              f"resulting in {result}.")
        else:
            big, small = (p_phr, n_phr) if ps > ns else (n_phr, p_phr)
            paragraphs.append(f"On balance, {big} outweighed {small}, ultimately resulting in {result}.")
    elif len(forces) >= 2 and stotal:
        paragraphs.append(f"Taken together, these changes resulted in {result}.")

    return "\n\n".join(paragraphs)


def _compare_ui(range_sems: list[str]):
    """The 'Compare [later] to [earlier] [Enter]' line and everything that appears after Enter.
    The whole section is hidden while the tab being looked at has fewer than two semesters to compare."""
    return ui.div(
        # Set by the server: true when the tab being looked at has at least two semesters to compare.
        ui.div(ui.input_checkbox("cmp_available", "Can compare", len(range_sems) >= 2), style="display:none;"),
        ui.panel_conditional("input.cmp_available", _compare_body(range_sems[1:], range_sems[:-1])),
    )


def _compare_body(later_choices: list[str], earlier_choices: list[str]):
    return ui.div(
        ui.hr(),
        ui.div(
            ui.span("Compare"),
            ui.input_select(
                "cmp_later", None, later_choices,
                selected=later_choices[-1] if later_choices else None,
            ),
            ui.span("to"),
            ui.input_select(
                "cmp_earlier", None, earlier_choices,
                selected=earlier_choices[-1] if earlier_choices else None,
            ),
            ui.input_action_button("cmp_go", "Enter", class_="btn-sm btn-primary"),
            class_="question-line",
        ),
        ui.output_ui("cmp_note"),
        # Set by the server: true once Enter has been pressed for the tab being looked at.
        ui.div(ui.input_checkbox("cmp_ready", "Results ready", False), style="display:none;"),
        ui.panel_conditional(
            "input.cmp_ready",
            regression_tabs_ui(
                CONTROLS_DIC["defaults"],
                selected_panel="controls",
                first_label="No other adjustments",
                note=_COMPARE_NOTE,
                card="time",
            ),
            ui.output_ui("reg_explanation"),
            ui.output_ui("shapley_heading"),
            ui.output_ui("shapley_table"),
            ui.output_ui("shapley_text"),
        ),
    )


@module.ui
def time_card_ui(
    y: str = "Has Scholarship",
    start_sem: str = "DEFAULT",
    end_sem: str = "DEFAULT",
):
    """UI for the semester-by-semester proportion bar card with four cohort tabs."""
    start_sem, default_end = resolve_semester_range(start_sem, end_sem)
    initial_y = y if y in YS else YS[0]
    i0 = data.semesters.index(start_sem) if start_sem in data.semesters else 0
    i1 = data.semesters.index(default_end) if default_end in data.semesters else len(data.semesters) - 1
    range_sems = data.semesters[i0 : i1 + 1]

    return ui.card(
        ui.card_body(
            ui.output_ui("filter_error_banner"),
            ui.layout_columns(
                ui.div(  # Left sidebar: inline question prompt + student filters
                    ui.div(
                        ui.div(
                            ui.span("How did"),
                            ui.input_select(
                                "y",
                                None,
                                {col: question_text(col) for col in YS},
                                selected=initial_y,
                            ),
                            class_="question-line",
                        ),
                        ui.div(
                            ui.span("vary with time among"),
                            filter_scope_ui("filters_ui"),
                            ui.input_action_button(
                                "filter_toggle",
                                "(Filter student characteristics)",
                                class_="btn-link p-0 filter-toggle",
                            ),
                            class_="question-line",
                        ),
                        semester_range_inputs(start_sem, default_end, "between", "and", "."),
                        class_="question-box",
                    ),
                    filters_panel_ui("filters_ui"),
                    class_="side-bar",
                ),
                ui.div(  # Main column: 4 cohort tabs, graph, denominator note, table, and stats
                    ui.navset_tab(
                        *(
                            ui.nav_panel(
                                tab_label,
                                ui.div(class_="pt-2"),
                                value=tab_label,
                            )
                            for tab_label in TABS
                        ),
                        id="cohort_tab",
                        selected=TAB_ALL,
                    ),
                    ui.div(
                        output_widget("graph"),
                        style="position: sticky; top: 1rem;",
                    ),
                    ui.output_ui("cohort_note_ui"),
                    ui.output_ui("outcome_toggle"),
                    student_table_ui("student_table"),
                    _compare_ui(range_sems),
                ),
                col_widths=(5, 7),
            ),
        ),
    )


@module.server
def time_card_server(
    input,
    output,
    session,
    default_filters=None,
):
    """Server logic for time_card across all four cohort tabs."""

    active_filters = filters_server(
        "filters_ui",
        toggle_trigger=input.filter_toggle,
        hidden_when_cols=("y",),
        excluded_cols_fn=lambda: (input.y(),),
        initial_filters=default_filters,
        card="time",
    )

    sems_in_range = semester_range_server(input)    # also keeps the end semester at or after the start

    @reactive.calc
    def filtered_sets():
        return filter_frames(sems_in_range(), active_filters())

    # Base rows with known outcome values across the selected semester range.
    @reactive.calc
    def base_range_df() -> pd.DataFrame:
        y = input.y()
        sems = sems_in_range()
        if not y or not sems:
            return pd.DataFrame()
        return _range_rows(filtered_sets(), y, sems)

    @reactive.calc
    def data_error() -> str | None:
        if base_range_df().empty:
            return (
                "No student records with known values for this outcome match the "
                "selected semester range and filters."
            )
        tab = input.cohort_tab()
        out = _left_out(tab)
        if out and not _bar_semesters(sems_in_range(), tab):
            return (
                f"{out[0]} is the {out[1]} semester in the data, and {out[2]}, so this tab can't show it. "
                "Choose a range that includes another semester."
            )
        return None

    @reactive.calc
    def tab_masks():
        """(is in the tab's group, has what the tab counts) for every row the graph is drawn from."""
        return _tab_denom_and_event(base_range_df(), input.y(), input.cohort_tab())

    @render.ui
    def filter_error_banner():
        return warning_alert(data_error())

    @render.ui
    def cohort_note_ui():
        tab = input.cohort_tab()
        parts = [COHORT_NOTES.get(tab)]
        out = _left_out(tab)
        if out and out[0] in sems_in_range():
            parts.append(f"The {out[1]} semester in the data ({out[0]}) is left out, because {out[2]}.")
        parts = [p for p in parts if p]
        if not parts:
            return None
        return ui.div(" ".join(parts), class_="text-muted small mt-1")


    def _filter_table_rows(df: pd.DataFrame, _) -> pd.DataFrame:
        y = input.y()
        if not y or y not in df.columns:
            return df.iloc[0:0]
        return _table_cohort_rows(df, y, input.cohort_tab(), current_outcome_int(input))

    selected_levels = student_table_server(
        "student_table",
        frames_fn=filtered_sets,
        current_sem_fn=lambda: selected_levels()[0] if selected_levels() else None,
        active_filters_fn=active_filters,
        reset_triggers_fn=lambda: (
            input.y(),
            input.cohort_tab(),
            tuple(active_filters().items()),
            tuple(sems_in_range()),
        ),
        row_filter_fn=_filter_table_rows,
        title_fn=lambda sel, sem, rows: (
            f"{sem} ({input.cohort_tab()}) — "
            f"{outcome_choices(input.y())[str(current_outcome_int(input))]} "
            f"({len(rows):,} students)"
        ),
        focus_cols_fn=lambda: [input.y(), data.RAW_COLUMN.get(input.y(), input.y())],
        filename_prefix="time_students",
    )

    outcome_toggle_server(selected_levels, input.y)

    @render_widget
    def graph():
        req(not data_error())
        y = input.y()
        tab_name = input.cohort_tab()
        summary = _semester_summary_for_tab(base_range_df(), y, sems_in_range(), tab_name,
                                            masks=tab_masks())
        sems = summary["Semester"].tolist()
        fig = px.bar(
            summary,
            x="Semester",
            y="proportion",
            labels={"Semester": "Semester", "proportion": display_name(y)},
        )

        # every redraw starts with all bars unselected
        style_bars(fig, summary["count_label"], SHARE_BAR_TEXT, color=[GRIZ_MAROON for _ in sems])
        fig.update_layout(
            xaxis=dict(categoryorder="array", categoryarray=sems, tickangle=0),
            yaxis=dict(tickformat=".0%"),
            hovermode="closest",
        )

        widget = go.FigureWidget(fig)

        wire_bar_selection(widget, sems, selected_levels, multi=False)
        return widget

    # ------------------------------------------------------------------
    # Comparing two semesters. Shown under every tab; the Shapley breakdown only on "All students".
    # ------------------------------------------------------------------
    snap = reactive.value(None)      # the question as it was when Enter was pressed

    def _compare_sems() -> list[str]:
        """The semesters the Compare line offers on the tab being looked at."""
        return _bar_semesters(sems_in_range(), input.cohort_tab())

    @reactive.effect
    def _show_compare_line():
        """The Compare line (and its results) is offered only when the tab has two or more bars."""
        ui.update_checkbox("cmp_available", value=len(_compare_sems()) >= 2)

    @reactive.effect
    def _sync_cmp_later():
        later_choices = _compare_sems()[1:]
        with reactive.isolate():
            current = input.cmp_later()
        ui.update_select(
            "cmp_later",
            choices=later_choices,
            selected=current if current in later_choices
            else (later_choices[-1] if later_choices else None),
        )

    @reactive.effect
    def _sync_cmp_earlier():
        sems = _compare_sems()
        later = input.cmp_later()
        earlier_choices = sems[: sems.index(later)] if later in sems else []
        with reactive.isolate():
            current = input.cmp_earlier()
        ui.update_select(
            "cmp_earlier",
            choices=earlier_choices,
            selected=current if current in earlier_choices
            else (earlier_choices[-1] if earlier_choices else None),
        )

    def _question() -> dict:
        return {
            "y": input.y(),
            "later": input.cmp_later(),
            "earlier": input.cmp_earlier(),
            "filters": tuple((col, tuple(vals)) for col, vals in active_filters().items()),
            "tab": input.cohort_tab(),
            # the other tabs depend on the whole range; All students does not
            "sems": tuple(sems_in_range()) if input.cohort_tab() != TAB_ALL else (),
        }

    @reactive.effect
    @reactive.event(input.cmp_go)
    def _enter():
        q = _question()
        snap.set(q if q["later"] and q["earlier"] else None)

    @reactive.effect
    def _show_results():
        """Results are shown only for the tab Enter was pressed on."""
        q = snap()
        ui.update_checkbox("cmp_ready", value=bool(q) and q["tab"] == input.cohort_tab())

    @reactive.calc
    def cmp_frames():
        q = snap()
        req(q)
        return _compare_frames(q)

    @reactive.calc
    def cmp_rows():
        q = snap()
        req(q)
        return _question_rows(q, cmp_frames())

    @reactive.calc
    def cmp_limits():
        q = snap()
        req(q)
        return _compare_limits(q, cmp_rows())

    @reactive.calc
    def cmp_plain_reg():
        q = snap()
        req(q)
        return _compare_regression(q, cmp_rows(), cmp_limits(), [])

    @reactive.calc
    def cmp_custom_reg():
        q = snap()
        req(q)
        return _compare_regression(q, cmp_rows(), cmp_limits(), input.controls())

    @reactive.calc
    def cmp_decomp():
        q = snap()
        req(q)
        return _compare_decomposition(q, cmp_frames())

    @reactive.calc
    def cmp_decomp_sig():
        d = cmp_decomp()
        req("error" not in d)
        return stats.shapley_significance(d)

    @reactive.calc
    def cmp_no_change() -> bool:
        """True when the total change is not statistically significant: there is nothing to
        explain, so the heading, table and write-up are all left out. False if that cannot be
        told (an error), so the message is still shown."""
        q = snap()
        req(q)
        d = cmp_decomp()
        if "error" in d:
            return False
        p = _total_p(cmp_plain_reg(), d, cmp_decomp_sig())
        return p is not None and p >= stats.SIG

    # The tick boxes follow the question as it is now (like the analysis card).
    @reactive.calc
    def live_limits():
        y, tab = input.y(), input.cohort_tab()
        later, earlier = input.cmp_later(), input.cmp_earlier()
        base = base_range_df()
        if tab == TAB_ALL or base.empty:
            frames = filter_frames([s for s in (earlier, later) if s], active_filters())
            rows = _compare_rows(frames, y)
        else:
            rows = _compare_rows(filtered_sets(), y, _cohort_outcome(base, tab_masks(), later, earlier))
        return compute_control_limits(active_filters(), rows, card="time")

    controls_server(
        input,
        x_fn=lambda: "Semester",
        y_fn=lambda: input.y(),
        limits_fn=live_limits,
    )

    @render.ui
    def cmp_note():
        q = snap()
        if q is not None and q["tab"] == input.cohort_tab() and q != _question():
            return ui.div(
                "The question has changed since you pressed Enter. "
                "Press Enter again to update the results below.",
                class_="alert alert-info py-1 small",
            )
        return None

    @render.ui
    def semester_table():
        return regression_table(cmp_plain_reg())

    @render.ui
    def custom_table():
        return regression_table(cmp_custom_reg())

    @render.ui
    def reg_explanation():
        q = snap()
        req(q)
        reg = cmp_custom_reg() if input.reg_tab() == "controls" else cmp_plain_reg()
        group, outcome = _cohort_text(q["tab"], q["y"])
        text = regression_write_up(reg, q["y"], _question_filters(q), group=group, outcome=outcome)
        return ui.div(ui.HTML(text), class_="write-up") if text else None

    @render.ui
    def shapley_heading():
        q = snap()
        req(q)
        if q["tab"] != TAB_ALL or cmp_no_change():
            return None
        return ui.h6("Where did the change come from?", class_="mt-3")

    @render.ui
    def shapley_table():
        q = snap()
        req(q)
        if q["tab"] != TAB_ALL:
            return None
        d = cmp_decomp()
        if "error" in d:
            return warning_alert(d["error"])
        if cmp_no_change():
            return None
        sig = cmp_decomp_sig()
        return ui.HTML(_shapley_table_html(
            d, q["y"], q["later"], q["earlier"],
            component_sig=sig, total_p=_total_p(cmp_plain_reg(), d, sig),
        ))

    @render.ui
    def shapley_text():
        q = snap()
        req(q)
        if q["tab"] != TAB_ALL:
            return None
        d = cmp_decomp()
        if "error" in d:
            return None
        sig = cmp_decomp_sig()
        reg = cmp_plain_reg()
        p = _total_p(reg, d, sig)
        if p is None:
            return ui.div(
                "The explanation needs the 'No other adjustments' regression, which could not "
                f"run: {reg['error']}",
                class_="text-muted small",
            )
        text = describe_shapley(
            d, q["y"], q["later"], q["earlier"], p < stats.SIG,
            component_sig=sig["significant"],
        )
        if not text:            # the total change is not significant: nothing to explain
            return None
        return ui.div(*[ui.p(par) for par in text.split("\n\n")], class_="write-up")
