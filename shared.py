from html import escape
import re
import pandas as pd
from shiny import module, reactive, render, ui
import data
from variable_registry import *

GRIZ_MAROON = "#70002e"
C2 = "#DFD1A7"
GRIZ_MAROON_LIGHT = "#a8486f"

SHARED_CSS = """
.card {
    width:80vw;
    margin: 0 auto;
}

.side-bar {
    background-color: #fcfcfc;
    padding: 15px;
    border-right: 10px solid #ddd;
    height: 100%;
}

.table-card .card-header .shiny-input-container {
    margin-bottom: 0 !important;
    width: auto;
}
.table-card .card-header .form-check {
    margin-bottom: 0;
    line-height: 1.5;
}
.table-card .card-header .shiny-options-group {
    display: flex;
    gap: 0.75rem;
}

.question-box {
    background-color: #f4f0e8;
    border: 1px solid #ddd3c0;
    border-radius: 10px;
    padding: 1rem 1.5rem;
    margin-bottom: 1rem;
    font-size: 1.05rem;
    min-width: 280px;
    margin: 0 auto;
    margin-left: 10px;
    margin-right: 10px;
}

.question-line {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
    margin-bottom: 0.45rem;
}

.question-line:last-child {
    margin-bottom: 0;
}

.question-line .shiny-input-container {
    width: auto !important;
    margin-bottom: 0;
}

.question-line .form-select {
    width: auto;
    font-size: inherit;
    font-weight: 500;
    padding: 0.15rem 2rem 0.15rem 0.55rem;
}

.question-line .btn-link {
    font-size: inherit;
    text-decoration: underline;
    border: none;
    background: none;
    cursor: pointer;
}

.ref-picker label {
    margin-bottom: 0;
    white-space: nowrap;
}
.ref-picker .shiny-input-container > div {
    flex: 0 0 auto;
}
.ref-picker .form-select {
    width: 170px;
    font-size: 0.8rem;
    padding: 0.1rem 1.75rem 0.1rem 0.4rem;
    color: #888;
    background-color: transparent;
    border: 1px solid #ddd;
    box-shadow: none;
}
.ref-picker .form-select:focus {
    color: #333;
    border-color: #bbb;
    box-shadow: none;
}

.sem-nav {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    align-items: center;
    margin-bottom: 0.25rem;
}
.sem-nav > :first-child { justify-self: start; }
.sem-nav > :last-child  { justify-self: end; }
.sem-nav .shiny-text-output {
    text-align: center;
    font-weight: 600;
    white-space: nowrap;
}
.sem-nav .btn,
.sem-nav .btn.btn-sm {
    font-size: 0.75rem !important;
    --bs-btn-padding-y: 0.05rem;
    --bs-btn-padding-x: 0.3rem;
    padding: 0.05rem 0.3rem !important;
    min-width: 0 !important;
    width: auto !important;
    white-space: nowrap;
}
.sem-nav .btn .action-label {
    padding: 0 !important;
    margin: 0 !important;
}

.filter-row .shiny-input-container { margin-bottom: 0; }
.filter-row label {
    font-size: 0.75rem;
    color: #666;
    margin-bottom: 0.15rem;
}
.filter-row .selectize-input {
    font-size: 0.8rem;
    min-height: 0;
    padding: 0.2rem 0.4rem;
}
.filter-row .selectize-input > .item { font-size: 0.75rem; }
.filter-row .selectize-dropdown { font-size: 0.8rem; }

.question-filter-layout {
    position: relative;
}

.filter-panel {
    min-width: 280px;
    background-color: #f8f6f2;
    border: 1px solid #ddd3c0;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.12);
    margin-top: 10px;
    margin-left: 10px;
    margin-right: 10px;
}

.filter-toggle {
    color: #6c757d !important;
    text-decoration: none !important;
    font-weight: normal;
}
.filter-toggle:hover {
    color: #495057 !important;
    text-decoration: underline !important;
}

.write-up {
    border-left: 3px solid #70002e;
    background: #faf6ee;
    padding: 0.6rem 0.9rem;
    margin-top: 1rem;
    font-size: 0.95rem;
}
.write-up ul {
    padding-left: 1.25rem;
    margin-bottom: 0.4rem;
}
"""

def display_name(col: str) -> str:
    return display_label(col)


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def filter_id(col: str) -> str:
    return "f_" + re.sub(r"\W+", "_", col)


def join_and(items) -> str:
    items = list(items)
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + ", and " + items[-1]


# def have_text(col: str, positive: bool = True) -> str:
#     return have_phrase(col, positive=positive)

def question_text(col: str) -> str:
    return question_phrase(col)

def format_filter_scope(active_filters: dict, include_students_prefix: bool = True, df=None) -> ui.Tag | None:
    if not active_filters:
        return None if not include_students_prefix else ui.span("all students")

    clauses = []
    for col, vals in active_filters.items():
        if not vals:
            continue
        clause = filter_clause(col, vals, choice_map=choices_for(col, df=df))
        if clause:
            clauses.append(clause)

    if not clauses:
        return None if not include_students_prefix else ui.span("all students")

    joined = join_and(clauses)
    if include_students_prefix:
        if not joined.startswith(("who ", "whose ", "where ")):
            joined = f"who {joined}"
        return ui.span(escape(f"students {joined}"))

    return ui.span(escape(joined))

def filter_control_ui(
    col: str,
    hidden_when_cols: tuple[str, ...] = (),
    selected=None,
):
    df = data.rdata
    
    box = ui.input_selectize(
        filter_id(col),
        display_name(col),
        choices_for(col, df=df),
        multiple=True,
        options={"placeholder": "All"},
        width="160px",
        selected=selected or [],
    )
    if hidden_when_cols:
        conditions = " && ".join(f"input.{c} !== {col!r}" for c in hidden_when_cols)
        return ui.panel_conditional(conditions, box)
    return box

@module.ui
def filter_scope_ui():
    return ui.output_ui("filter_scope")


@module.ui
def filters_panel_ui():
    return ui.output_ui("panel")


@module.ui
def semester_nav_ui():
    return ui.div(
        ui.output_ui("prev_btn"),
        ui.output_text("sem_title", inline=True),
        ui.output_ui("next_btn"),
        class_="sem-nav",
    )


@module.ui
def student_table_ui(extra_header_ui=None):
    header_right = []
    if extra_header_ui is not None:
        header_right.append(extra_header_ui)
    header_right.append(
        ui.download_button(
            "download_table",
            "Download CSV",
            class_="btn-sm btn-outline-secondary",
        )
    )
    return ui.output_ui(
        "table_container",
    )


def filter_frames(semesters: list[str], active_filters: dict) -> dict[str, pd.DataFrame]:
    base = data.source_frame(list(active_filters))
    mask = base["Semester"].isin(semesters)
    for col, vals in active_filters.items():
        mask &= base[col].astype(str).isin([str(v) for v in vals])
    keep = base.index[mask]

    return {
        "rdata": data.rdata[data.rdata.index.isin(keep)],
        "known": data.known[data.known.index.isin(keep)],
        "bach": data.bach_ass_grad[data.bach_ass_grad.index.isin(keep)],
    }


def pick_dataset(frames: dict[str, pd.DataFrame], cols) -> pd.DataFrame:
    cols = list(cols)
    if any(c in data.need_bach_ass_grad for c in cols):
        return frames["bach"]
    if any(c in data.need_known for c in cols):
        return frames["known"]
    return frames["rdata"]

def filter_question():
    return ui.div(
        ui.span("among"),
        filter_scope_ui("filters_ui"),
        ui.input_action_button(
            "filter_toggle",
            "(Filter student characteristics)",
            class_="btn-link p-0 filter-toggle",
        ),
        class_="question-line",
    ),

@module.server
def filters_server(
    input,
    output,
    session,
    toggle_trigger=None,
    hidden_when_cols=(),
    excluded_cols_fn=lambda: (),
    include_students_prefix: bool = True,
    initial_filters=None,
):
    is_open = reactive.value(False)

    def normalize_filters(filters):
        normalized = {}

        for col, vals in (filters or {}).items():
            if vals is None:
                continue

            if isinstance(vals, (str, int, float)):
                vals = [vals]

            vals = [str(v) for v in vals]

            if vals:
                normalized[col] = vals

        return normalized

    applied_filters = reactive.value(
        normalize_filters(initial_filters)
    )

    def _read_current_vals() -> dict[str, list[str]]:
        out = {}

        for col in filter_cols():
            try:
                vals = input[filter_id(col)]()
            except Exception:
                vals = None

            if vals:
                if isinstance(vals, str):
                    vals = [vals]

                out[col] = list(vals)

        return out

    def _build_active(raw: dict[str, list[str]]) -> dict[str, list[str]]:
        excluded = set(excluded_cols_fn() or ())
        active = {}

        for col, vals in raw.items():
            if col in data.RAW_COLUMN and col in excluded:
                continue

            if vals:
                active[col] = list(vals)

        return active

    def _sync_selectizes_to_applied():
        current_applied = applied_filters()

        for col in filter_cols():
            ui.update_selectize(
                filter_id(col),
                selected=current_applied.get(col, []),
            )

    if toggle_trigger is not None:

        @reactive.effect
        @reactive.event(toggle_trigger, ignore_init=True)
        def _open_panel():
            is_open.set(True)

    @reactive.effect
    @reactive.event(input.close_filters, ignore_init=True)
    def _close_panel():
        _sync_selectizes_to_applied()
        is_open.set(False)

    @reactive.effect
    @reactive.event(input.apply_filters, ignore_init=True)
    def _apply_filters():
        applied_filters.set(_read_current_vals())

    @reactive.effect
    @reactive.event(input.clear_filters, ignore_init=True)
    def _clear_filters():
        for col in filter_cols():
            ui.update_selectize(
                filter_id(col),
                selected=[],
            )

        applied_filters.set({})

    @render.ui
    def panel():
        if not is_open():
            return None

        current_applied = applied_filters()

        controls = [
            filter_control_ui(
                c,
                hidden_when_cols,
                selected=current_applied.get(c, []),
            )
            for c in filter_cols()
        ]

        return ui.div(
            ui.div(
                ui.span("Student Characteristics", class_="fw-semibold"),
                ui.div(
                    ui.input_action_button(
                        "apply_filters",
                        "Apply filters",
                        class_="btn-sm btn-primary",
                    ),
                    ui.input_action_button(
                        "close_filters",
                        "Close filters",
                        class_="btn-sm btn-outline-secondary",
                    ),
                    class_="d-flex gap-2",
                ),
                class_="d-flex justify-content-between align-items-center mb-2",
            ),
            ui.div(
                *controls,
                ui.input_action_button(
                    "clear_filters",
                    "Clear all filters",
                    class_="btn-sm btn-outline-secondary",
                ),
                class_="filter-row d-flex flex-wrap align-items-end gap-2",
            ),
            class_="filter-panel",
        )


    @reactive.calc
    def active_filters() -> dict[str, list[str]]:
        return _build_active(applied_filters())

    @render.ui
    def filter_scope():
        return format_filter_scope(
            active_filters(),
            include_students_prefix=include_students_prefix,
        )

    return active_filters

@module.server
def semester_nav_server(input, output, session, available_sems_fn, start_at_latest: bool = True):
    current_sem = reactive.value(None)

    @reactive.effect
    def _sync_semester():
        sems = list(available_sems_fn() or ())
        if not sems:
            current_sem.set(None)
            return
        with reactive.isolate():
            cur = current_sem()
        if cur not in sems:
            current_sem.set(sems[-1] if start_at_latest else sems[0])

    @reactive.effect
    @reactive.event(input.prev_sem)
    def _prev_sem():
        sems = list(available_sems_fn() or ())
        cur = current_sem()
        if cur in sems:
            current_sem.set(sems[max(sems.index(cur) - 1, 0)])

    @reactive.effect
    @reactive.event(input.next_sem)
    def _next_sem():
        sems = list(available_sems_fn() or ())
        cur = current_sem()
        if cur in sems:
            current_sem.set(sems[min(sems.index(cur) + 1, len(sems) - 1)])

    @render.ui
    def prev_btn():
        sems = list(available_sems_fn() or ())
        cur = current_sem()
        if cur not in sems or sems.index(cur) == 0:
            return ui.div()
        return ui.input_action_button(
            "prev_sem",
            f"◀ {sems[sems.index(cur) - 1]}",
            class_="btn-sm btn-outline-secondary",
        )

    @render.ui
    def next_btn():
        sems = list(available_sems_fn() or ())
        cur = current_sem()
        if cur not in sems or sems.index(cur) == len(sems) - 1:
            return ui.div()
        return ui.input_action_button(
            "next_sem",
            f"{sems[sems.index(cur) + 1]} ▶",
            class_="btn-sm btn-outline-secondary",
        )

    @render.text
    def sem_title():
        return current_sem() or ""

    return current_sem


@module.server
def student_table_server(
    input,
    output,
    session,
    frames_fn,
    current_sem_fn,
    active_filters_fn,
    reset_triggers_fn,
    row_filter_fn,
    title_fn,
    focus_cols_fn,
    extra_header_ui=None,
    filename_prefix: str = "students",
):
    selected_levels = reactive.value(())
    first_run = reactive.value(True)

    @reactive.effect
    def _reset_on_change():
        reset_triggers_fn()
        if first_run():
            first_run.set(False)
            return
        selected_levels.set(())

    @reactive.calc
    def matching_rows() -> pd.DataFrame:
        sel = selected_levels()
        sem = current_sem_fn()
        if not sel or not sem:
            return pd.DataFrame()
        active = active_filters_fn()
        focus = list(focus_cols_fn() or ())
        df = pick_dataset(frames_fn(), focus + list(active.keys()))
        df = df[df["Semester"] == sem]
        return row_filter_fn(df, tuple(sel))

    @reactive.calc
    def display_df() -> pd.DataFrame:
        df = matching_rows()
        if df.empty:
            return df
        active = list(active_filters_fn().keys())
        focus = list(focus_cols_fn() or ())
        cols = list(
            dict.fromkeys(
                ["Student ID", "Last", "First"] + focus + active + list(table_cols())
            )
        )
        out = df[[c for c in cols if c in df.columns]].copy()
        for col in out.columns:
            if value_labels_for(col):
                out[col] = out[col].map(lambda v, c=col: label_for(c, v))
        return out

    @render.ui
    def table_container():
        if not selected_levels():
            return None
        header_controls = []
        if extra_header_ui is not None:
            header_controls.append(extra_header_ui)
        header_controls.append(
            ui.download_button(
                "download_table",
                "Download CSV",
                class_="btn-sm btn-outline-secondary",
            )
        )
        return ui.card(
            ui.card_header(
                ui.div(
                    ui.span(
                        title_fn(tuple(selected_levels()), current_sem_fn(), matching_rows())
                    ),
                    ui.div(
                        *header_controls,
                        class_="d-flex align-items-center gap-3",
                    ),
                    class_="d-flex flex-wrap align-items-center justify-content-between gap-2",
                ),
            ),
            ui.output_data_frame("my_grid"),
            class_="table-card",
        )

    @render.data_frame
    def my_grid():
        return render.DataGrid(
            display_df(), selection_mode="rows", height="300px", width="100%"
        )

    @render.download(
        filename=lambda: f"{filename_prefix}_{(current_sem_fn() or 'data').replace(' ', '_')}.csv"
    )
    def download_table():
        yield display_df().to_csv(index=False)

    return selected_levels