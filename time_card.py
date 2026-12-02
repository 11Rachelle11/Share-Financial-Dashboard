# time_card.py
# Module for exploring how an outcome [y] varies across semesters
# among filtered student characteristics between a start and end semester,
# broken out across four cohort tabs.

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from shiny import module, reactive, render, req, ui
from shinywidgets import output_widget, render_widget

import data
from shared import (
    GRIZ_MAROON,
    GRIZ_MAROON_LIGHT,
    display_name,
    filter_frames,
    filter_scope_ui,
    filters_panel_ui,
    filters_server,
    pick_dataset,
    question_text,
    student_table_server,
    student_table_ui,
)
from variable_registry import label_for, y_cols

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


def _outcome_choices(y: str) -> dict[str, str]:
    """Map binary outcome values ('1' and '0') to display labels."""
    return {
        "1": label_for(y, 1),
        "0": label_for(y, 0),
    }


def _adjacent_semester(sem: str, offset: int) -> str | None:
    """Return the semester at `offset` steps (+1 next, -1 previous) in data.semesters."""
    if sem not in data.semesters:
        return None
    idx = data.semesters.index(sem) + offset
    return data.semesters[idx] if 0 <= idx < len(data.semesters) else None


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
) -> pd.DataFrame:
    """Compute semester-level proportion (event / denominator) across `sems`."""
    if not sems:
        return pd.DataFrame(columns=["Semester", "proportion", "count_label"])

    denom, event = _tab_denom_and_event(df, y, tab_name)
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

    print(denom, event)
    if tab_name in (TAB_ALL, TAB_NEW):
        return df[denom & (df[y] == outcome_val)]

    # For Tabs #3 and #4, show rows in the tab's denominator matching the outcome choice:
    # '1' -> students who experienced the transition (event == True)
    # '0' -> students in the denominator who did not experience the transition
    if outcome_val == 1:
        return df[denom & event]
    return df[denom & (~event)]


@module.ui
def time_card_ui(
    y: str = "Has Scholarship",
    start_sem: str = "DEFAULT",
    end_sem: str = "DEFAULT",
):
    """UI for the semester-by-semester proportion bar card with four cohort tabs."""
    if start_sem == "DEFAULT":
        start_sem = data.semesters[0]
    if end_sem == "DEFAULT":
        end_sem = data.semesters[-1]

    default_end = end_sem if len(data.semesters) > 1 else start_sem
    initial_y = y if y in YS else YS[0]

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
                        ui.div(
                            ui.span("between"),
                            ui.input_select(
                                "sem_start",
                                None,
                                data.semesters,
                                selected=start_sem,
                            ),
                            ui.span("and"),
                            ui.input_select(
                                "sem_end",
                                None,
                                data.semesters,
                                selected=default_end,
                            ),
                            ui.span("."),
                            class_="question-line",
                        ),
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
                    # Keep outcome_group mounted so first-click table selection isn't reset.
                    ui.panel_conditional(
                        "output.show_outcome_toggle === 'yes'",
                        ui.div(
                            ui.input_radio_buttons(
                                "outcome_group",
                                "Show students:",
                                _outcome_choices(initial_y),
                                selected="1",
                                inline=True,
                            ),
                            class_="mt-2 mb-1",
                        ),
                    ),
                    student_table_ui("student_table"),
                    ui.output_ui("stats_placeholder"),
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
    )

    # Keep end semester at or after start semester.
    @reactive.effect
    @reactive.event(input.sem_start)
    def _sync_end_sem():
        start_val = input.sem_start()
        if not start_val or start_val not in data.semesters:
            return
        start_idx = data.semesters.index(start_val)
        valid_ends = data.semesters[start_idx:]
        current_end = input.sem_end()
        new_end = current_end if current_end in valid_ends else valid_ends[0]
        ui.update_select("sem_end", choices=valid_ends, selected=new_end)

    # Keep radio button labels synced with the selected outcome y.
    @reactive.effect
    @reactive.event(input.y, ignore_init=True)
    def _sync_outcome_radios():
        ui.update_radio_buttons(
            "outcome_group",
            choices=_outcome_choices(input.y()),
            selected="1",
        )

    @reactive.calc
    def sems_in_range() -> list[str]:
        start_val = input.sem_start()
        end_val = input.sem_end()
        if start_val not in data.semesters or end_val not in data.semesters:
            return []
        i0 = data.semesters.index(start_val)
        i1 = data.semesters.index(end_val)
        return data.semesters[i0 : max(i0, i1) + 1]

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
        df = pick_dataset(filtered_sets(), [y, "New Student"])
        return df[df["Semester"].isin(sems) & df[y].notna()].copy()

    @reactive.calc
    def data_error() -> str | None:
        if base_range_df().empty:
            return (
                "No student records with known values for this outcome match the "
                "selected semester range and filters."
            )
        return None

    @render.ui
    def filter_error_banner():
        msg = data_error()
        return ui.div(msg, class_="alert alert-warning py-2") if msg else None

    @render.ui
    def cohort_note_ui():
        note = COHORT_NOTES.get(input.cohort_tab())
        if not note:
            return None
        return ui.div(note, class_="text-muted small mt-1")

    def _current_outcome_int() -> int:
        try:
            val = input.outcome_group()
        except Exception:
            val = "1"
        return int(val or "1")

    def _filter_table_rows(df: pd.DataFrame, _) -> pd.DataFrame:
        y = input.y()
        if not y or y not in df.columns:
            return df.iloc[0:0]
        return _table_cohort_rows(df, y, input.cohort_tab(), _current_outcome_int())

    selected_levels = student_table_server(
        "student_table",
        frames_fn=filtered_sets,
        current_sem_fn=lambda: selected_levels()[0] if selected_levels() else None,
        active_filters_fn=active_filters,
        reset_triggers_fn=lambda: (
            input.y(),
            input.cohort_tab(),
            _current_outcome_int(),
            tuple(active_filters().items()),
            tuple(sems_in_range()),
        ),
        row_filter_fn=_filter_table_rows,
        title_fn=lambda sel, sem, rows: (
            f"{sem} ({input.cohort_tab()}) — "
            f"{_outcome_choices(input.y())[str(_current_outcome_int())]} "
            f"({len(rows):,} students)"
        ),
        focus_cols_fn=lambda: [input.y(), data.RAW_COLUMN.get(input.y(), input.y())],
        filename_prefix="time_students",
    )

    @render.text
    def show_outcome_toggle():
        return "yes" if selected_levels() else "no"

    @render_widget
    def graph():
        req(not data_error())
        y = input.y()
        tab_name = input.cohort_tab()
        summary = _semester_summary_for_tab(base_range_df(), y, sems_in_range(), tab_name)
        sems = summary["Semester"].tolist()
        with reactive.isolate():
            active_sem = selected_levels()[0] if selected_levels() else None

        fig = px.bar(
            summary,
            x="Semester",
            y="proportion",
            labels={"Semester": "Semester", "proportion": display_name(y)},
        )

        bar_colors = [
            GRIZ_MAROON_LIGHT if s == active_sem else GRIZ_MAROON for s in sems
        ]
        fig.update_traces(
            marker=dict(color=bar_colors),
            texttemplate="%{customdata} students<br>(%{y:.1%})",
            customdata=summary["count_label"].tolist(),
            textangle=0,
            textposition="outside",
            cliponaxis=False,
            hoverinfo="none",
            hovertemplate=None,
        )
        fig.update_layout(
            xaxis=dict(categoryorder="array", categoryarray=sems, tickangle=0),
            yaxis=dict(tickformat=".0%"),
            hovermode="closest",
        )

        widget = go.FigureWidget(fig)

        def _on_bar_click(trace, points, state):
            if not points.point_inds:
                return
            picked = sems[points.point_inds[0]]
            with reactive.isolate():
                current_sel = selected_levels()
            next_sel = () if current_sel == (picked,) else (picked,)
            selected_levels.set(next_sel)
            active = next_sel[0] if next_sel else None
            trace.marker.color = [
                GRIZ_MAROON_LIGHT if s == active else GRIZ_MAROON for s in sems
            ]

        widget.data[0].on_click(_on_bar_click)
        return widget

    # Left blank for future statistical test integration.
    @render.ui
    def stats_placeholder():
        req(not data_error())
        return None