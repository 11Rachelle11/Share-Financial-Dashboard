from html import escape
import re
import pandas as pd
from shiny import module, reactive, render, ui
import data
import stats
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
def student_table_ui():
    return ui.output_ui("table_container")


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
    card: str | None = None,
):
    cols = filter_cols(card)      # the filters this card offers (filter_hidden_in in variable_registry)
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

        for col in cols:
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
            if card is not None and col not in cols:
                continue
            if col in data.RAW_COLUMN and col in excluded:
                continue

            if vals:
                active[col] = list(vals)

        return active

    def _sync_selectizes_to_applied():
        current_applied = applied_filters()

        for col in cols:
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
        for col in cols:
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
            for c in cols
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


def wire_bar_selection(fig, levels, selected_levels, multi=True):
    """Make the bars of a FigureWidget clickable. Shared by all the cards.

    levels          : the raw level behind each bar, in bar order
    selected_levels : the reactive value holding the chosen levels (a tuple)
    multi           : True lets several bars be selected (click a bar again to unselect it);
                      False allows one bar at a time (click it again to unselect)
    Chosen bars are drawn in the lighter maroon and the rest in the usual maroon."""
    def on_click(trace, points, state):
        if not points.point_inds:
            return
        with reactive.isolate():
            sel = list(selected_levels())
        picked = [levels[i] for i in points.point_inds]
        if multi:
            for lvl in picked:
                if lvl in sel:
                    sel.remove(lvl)
                else:
                    sel.append(lvl)
        else:
            sel = [] if sel == [picked[0]] else [picked[0]]
        selected_levels.set(tuple(sel))
        trace.marker.color = [GRIZ_MAROON_LIGHT if lvl in sel else GRIZ_MAROON for lvl in levels]

    fig.data[0].on_click(on_click)
    return fig


# ---------------------------------------------------------------------------
# Regression results and control checkboxes, shared by the analysis and time cards
# ---------------------------------------------------------------------------

REGRESSION_NOTE = (
    "If looking at data across multiple semesters, then semester is always adjusted for. "
    "Controls are hidden if they match the outcome or the variable of interest, overlap with an "
    "active filter, or are left with only one value by the filters."
)


def parse_param(name: str):
    var = re.search(r'Q\("([^"]+)"\)', name)
    level = re.search(r"\[T\.(.+)\]$", name)
    return (
        var.group(1) if var else name,
        level.group(1) if level else None,
    )


def effects_frame(reg):
    x = reg["regressors"][0]
    relabel = {}
    if "Chapter" in reg["regressors"] and "Transfer Ch 33" in reg["regressors"]:
        relabel = {
            "Ch 33": "Ch 33 (Veteran)",
            "Ch 33 Partial": "Ch 33 Partial (Veteran)",
        }
    focal = [x]
    if x == "Chapter" and "Transfer Ch 33" in reg["regressors"]:
        focal.append("Transfer Ch 33")

    me = reg["marginal effects"].summary_frame()
    new_cols = pd.DataFrame([parse_param(n) for n in me.index], columns=["Variable", "Level"])
    me = pd.concat([new_cols, me.reset_index()], axis=1).drop(columns="index").fillna("")
    is_chapter = me["Variable"] == "Chapter"
    me.loc[is_chapter, "Level"] = me.loc[is_chapter, "Level"].replace(relabel)

    rank = me["Variable"].map({v: i for i, v in enumerate(focal)}).fillna(len(focal))
    me = me.assign(_rank=rank).sort_values("_rank", kind="stable").drop(columns="_rank")
    return me, relabel, focal

def regression_table(reg):
    if "error" in reg:
        return warning_alert(reg["error"])

    me, relabel, focal = effects_frame(reg)
    rows = []
    for _, row in me.iterrows():
        var, level, est, se, z, p, lo, hi = row.iloc[:8]
        if var in focal:
            td = (
                f'style="background-color:{C2} !important;font-weight:600;"'
                if p < stats.SIG
                else ""
            )
        else:
            td = 'style="color:#888;"'
        vals = [
            escape(display_name(var)),
            escape(level),
            f"{est:.3f}",
            f"{se:.3f}",
            f"{z:.2f}",
            fmt_p(p),
            f"[{lo:.3f}, {hi:.3f}]",
        ]
        rows.append(f"<tr>{''.join(f'<td {td}>{v}</td>' for v in vals)}</tr>")

    headers = [
        "Variable",
        "Level",
        "Marginal Effect",
        "Standard Error",
        "Z-Statistic",
        "p-value",
        "95% Confidence Interval",
    ]
    header_html = "".join(f"<th>{h}</th>" for h in headers)
    ref = (
        f" Reference group: {escape(relabel.get(reg['reference'], reg['reference']))}."
        if reg["reference"]
        else ""
    )
    notes = (
        f'<p style="font-size:0.85em">Highlighted rows: '
        f'{escape(" and ".join(display_name(f) for f in focal))} with p &lt; {stats.SIG}. '
        f"Controls are shown in gray.{ref}</p>"
    )
    return ui.HTML(
        f"<p><b>Pseudo R²:</b> {reg['pseudo R-squared']:.4f}</p>"
        f'<table class="table table-sm"><thead><tr>{header_html}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table>{notes}"
    )


def regression_write_up(reg, y: str, filters: dict, group: str | None = None, outcome: str | None = None):
    """Plain-language reading of a regression result, used by the analysis and time cards.
    Returns an HTML string, or None if the regression has an error.
    group   : who the records are about, when the regression covers only part of the students
              (e.g. "new students"). Left out, the records are all the students the filters keep.
    outcome : replaces "to have a loan" when the outcome is a change (e.g. "to start having a loan")."""
    if "error" in reg:
        return None
    me, relabel, focal = effects_frame(reg)
    x = focal[0]
    y_spec = spec_for(y)
    if isinstance(y_spec, BinarySpec) and y_spec.kind == "are":
        to_have = f"to be {y_spec.phrase or y.lower()}"
    else:
        to_have = f"to {binary_phrase(y, True)}"
    if outcome:
        to_have = outcome

    ref = relabel.get(reg["reference"], reg["reference"])
    labels = value_labels_for(x) or {1: x, 0: f"not {x}"}

    sentences, same = [], {}
    for _, row in me[me["Variable"].isin(focal)].iterrows():
        var, level, est, se, z, p, lo, hi = row.iloc[:8]
        if var != x:
            subject, baseline = (
                "Family members using transferred Ch 33 benefits",
                "Ch 33 veterans",
            )
        elif level:
            subject, baseline = f"{level} students", f"{ref} students"
        elif isinstance(spec_for(x), BinarySpec):
            subject = f"Students {binary_phrase(x, True)}"
            baseline = f"students {binary_phrase(x, False)}"
        else:
            subject, baseline = f"{labels[1]} students", f"{labels[0]} students"

        if p < stats.SIG:
            pts = round(abs(est) * 100)
            size = (
                "less than 1 percentage point"
                if pts == 0
                else f"about {pts} percentage point{'s' if pts != 1 else ''}"
            )
            p_text = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
            direction = "more" if est > 0 else "less"
            sentences.append(
                f"{subject} are {size} {direction} likely {to_have} than {baseline} ({p_text})."
            )
        else:
            same.setdefault(baseline, []).append(subject)

    for baseline, subjects in same.items():
        sentences.append(
            f"{join_and(subjects)} did not differ significantly from {baseline}."
        )

    for a, b, _ in reg["pairwise similarities"]:
        sentences.append(
            f"{relabel.get(a, a)} and {relabel.get(b, b)} students "
            f"did not differ significantly from each other."
        )

    clauses = []
    for col, vals in filters.items():
        if not vals:
            continue
        if isinstance(spec_for(col), BinarySpec):
            if len(vals) == 1:
                clauses.append("who " + binary_phrase(col, vals[0] == "1"))
        else:
            names = [label_for(col, v) for v in vals]
            clauses.append(f"whose {question_phrase(col)} is {' or '.join(names)}")
    who = join_and(clauses)
    if group:
        records = f"{reg['n']:,} records of {group}" + (f", among those {who}" if clauses else "")
    else:
        records = f"{reg['n']:,} student records" + (f" from students {who}" if clauses else "")

    adjusted = [
        question_phrase(c) for c in reg["regressors"][1:]
    ]
    basis = (
        f"adjusting for {join_and(adjusted)}"
        if adjusted
        else "with no other adjustments"
    )

    intro = f"Based on {records}, {basis}:"
    items = "".join(f"<li>{escape(s)}</li>" for s in sentences)
    return (
        f'<p class="mb-1">{escape(intro)}</p><ul>{items}</ul>'
        '<span class="text-muted small">These are associations, not proof that one thing causes the other.</span>'
    )


def outcome_choices(y: str) -> dict[str, str]:
    labels = value_labels_for(y)
    return {"1": str(labels.get(1, labels.get("1", "Yes"))), "0": str(labels.get(0, labels.get("0", "No")))}



def regression_tabs_ui(
    controls,
    selected_panel="semester",
    first_label="Adjusted only for Semester",
    note=REGRESSION_NOTE,
    card=None,
):
    """The two regression tabs: no controls, and with the 'Also adjust for' checkboxes.
    Fills the outputs semester_table and custom_table and the inputs controls and reg_tab."""
    return ui.navset_tab(
        ui.nav_panel(
            first_label,
            ui.output_ui("semester_table"),
            value="semester",
        ),
        ui.nav_panel(
            "With Control Variables",
            ui.input_checkbox_group(
                "controls",
                "Also adjust for:",
                choices={c: display_name(c) for c in control_cols(card)},
                selected=controls,
                inline=True,
            ),
            ui.p(note, class_="text-muted small"),
            ui.output_ui("custom_table"),
            value="controls",
        ),
        selected=selected_panel,
        id="reg_tab",
    )


def compute_control_limits(active_filters: dict, dataset_fn, card: str | None = None) -> dict:
    """What stats.available_controls needs to know: the active filters, and the controls the
    filtered data leaves with a single value. dataset_fn(cols) returns the filtered data frame."""
    return {
        "filters": list(active_filters.keys()),
        "constant": [
            c
            for c in control_cols(card)
            if dataset_fn([c])[c].nunique() < 2
        ] + hidden_controls(card),     # controls a card never adjusts for are treated like constant ones
    }


def controls_server(input, x_fn, y_fn, limits_fn, initial=None):
    """Keeps the 'Also adjust for' checkboxes in step with the question.

    Call it inside a module server. x_fn / y_fn return the current x and y, and limits_fn the
    current compute_control_limits(). Boxes a user ticked stay remembered while they are hidden.
    Returns the reactive value holding every control the user wants."""
    wanted = reactive.value(tuple(initial or CONTROLS_DIC["defaults"]))

    @reactive.effect
    @reactive.event(input.controls, ignore_init=True)
    def _remember_wanted():
        x, y = x_fn(), y_fn()
        visible = set(stats.available_controls(x, y, **limits_fn()))
        kept_hidden = [c for c in wanted() if c not in visible]
        wanted.set(tuple(kept_hidden + list(input.controls())))

    @reactive.effect
    def _sync_control_choices():
        x, y = x_fn(), y_fn()
        limits = limits_fn()
        with reactive.isolate():
            selected = stats.clean_controls(x, y, wanted(), **limits)
        ui.update_checkbox_group(
            "controls",
            choices={
                c: display_name(c)
                for c in stats.available_controls(x, y, **limits)
            },
            selected=selected,
        )

    return wanted


# ---------------------------------------------------------------------------
# Pieces every card shares: banners, the semester range, the outcome buttons, bar styling
# ---------------------------------------------------------------------------

SHARE_BAR_TEXT = "%{customdata} students<br>(%{y:.1%})"   # bar height is a share; customdata is "n/N"
COUNT_BAR_TEXT = "%{y:,} students<br>(%{customdata})"     # bar height is a count; customdata is the percentage


def warning_alert(msg):
    """The yellow banner a card shows when there is nothing to display. None if there is no message."""
    return ui.div(msg, class_="alert alert-warning py-2") if msg else None


def style_bars(fig, customdata, texttemplate, color=GRIZ_MAROON):
    """The look the cards share for bar charts: maroon bars with the label above each one.
    customdata holds the text that goes into the label's %{customdata}."""
    fig.update_traces(
        marker=dict(color=color),
        texttemplate=texttemplate,
        customdata=list(customdata),
        textangle=0,
        textposition="outside",
        cliponaxis=False,
        hoverinfo="none",
        hovertemplate=None,
    )
    return fig


def resolve_semester_range(start_sem="DEFAULT", end_sem="DEFAULT"):
    """Fill in 'DEFAULT' with the first and last semester. With only one semester, end = start."""
    sems = data.semesters
    start = sems[0] if start_sem == "DEFAULT" else start_sem
    end = sems[-1] if end_sem == "DEFAULT" else end_sem
    return start, (end if len(sems) > 1 else start)


def semester_range_inputs(start_sem, end_sem, lead, joiner, closing):
    """The 'between [start] and [end]' line of a question box. `lead`, `joiner` and `closing`
    are the words around the two drop-downs (ids sem_start and sem_end)."""
    return ui.div(
        ui.span(lead),
        ui.input_select("sem_start", None, data.semesters, selected=start_sem),
        ui.span(joiner),
        ui.input_select("sem_end", None, data.semesters, selected=end_sem),
        ui.span(closing),
        class_="question-line",
    )


def semester_range_server(input):
    """The semesters from sem_start to sem_end, as a reactive calc (an empty list if either is
    unknown). Also keeps sem_end from falling before sem_start. Call it inside a card's server."""

    @reactive.effect
    @reactive.event(input.sem_start)
    def _sync_end_sem():
        start_val = input.sem_start()
        if not start_val or start_val not in data.semesters:
            return
        valid_ends = data.semesters[data.semesters.index(start_val):]
        current_end = input.sem_end()
        ui.update_select(
            "sem_end",
            choices=valid_ends,
            selected=current_end if current_end in valid_ends else valid_ends[0],
        )

    @reactive.calc
    def sems_in_range() -> list[str]:
        start_val, end_val = input.sem_start(), input.sem_end()
        if start_val not in data.semesters or end_val not in data.semesters:
            return []
        i0, i1 = data.semesters.index(start_val), data.semesters.index(end_val)
        return data.semesters[i0 : max(i0, i1) + 1]

    return sems_in_range


def current_outcome_int(input) -> int:
    """1 or 0: the group the 'Show students:' buttons ask for (1 until the buttons exist)."""
    try:
        val = input.outcome_group()
    except Exception:
        val = None
    return int(val or "1")


def outcome_toggle_server(selected_levels, y_fn):
    """The 'Show students:' buttons (output outcome_toggle, input outcome_group). They exist only
    while a bar is selected. The flag changes only when the selection starts or ends, so the
    buttons keep their value while the selection changes. y_fn returns the current outcome."""
    has_selection = reactive.value(False)

    @reactive.effect
    def _track_selection():
        now = bool(selected_levels())
        with reactive.isolate():
            if has_selection() != now:
                has_selection.set(now)

    @render.ui
    def outcome_toggle():
        if not has_selection():
            return None
        with reactive.isolate():
            y = y_fn()
        return ui.div(
            ui.input_radio_buttons(
                "outcome_group",
                "Show students:",
                outcome_choices(y),
                selected="1",
                inline=True,
            ),
            class_="mt-2 mb-1",
        )
