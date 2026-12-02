from html import escape
import re
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from shiny import module, reactive, render, req, ui
from shinywidgets import output_widget, render_widget
from variable_registry import *

import data
import stats
from shared import *

YS = y_cols()
XS = x_cols()

def _parse_param(name: str):
    var = re.search(r'Q\("([^"]+)"\)', name)
    level = re.search(r"\[T\.(.+)\]$", name)
    return (
        var.group(1) if var else name,
        level.group(1) if level else None,
    )


def _effects_frame(reg):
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
    new_cols = pd.DataFrame([_parse_param(n) for n in me.index], columns=["Variable", "Level"])
    me = pd.concat([new_cols, me.reset_index()], axis=1).drop(columns="index").fillna("")
    is_chapter = me["Variable"] == "Chapter"
    me.loc[is_chapter, "Level"] = me.loc[is_chapter, "Level"].replace(relabel)

    rank = me["Variable"].map({v: i for i, v in enumerate(focal)}).fillna(len(focal))
    me = me.assign(_rank=rank).sort_values("_rank", kind="stable").drop(columns="_rank")
    return me, relabel, focal

def _write_up(reg, y: str, filters: dict):
    if "error" in reg:
        return None
    me, relabel, focal = _effects_frame(reg)
    x = focal[0]
    y_spec = spec_for(y)
    if isinstance(y_spec, BinarySpec) and y_spec.kind == "are":
        to_have = f"to be {y_spec.phrase or y.lower()}"
    else:
        to_have = f"to {binary_phrase(y, True)}"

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
                clauses.append(binary_phrase(col, vals[0] == "1"))
        else:
            names = [label_for(col, v) for v in vals]
            clauses.append(f"whose {question_phrase(col)} is {' or '.join(names)}")
    scope = f" from students {join_and(clauses)}" if clauses else ""

    adjusted = [
        question_phrase(c) for c in reg["regressors"][1:]
    ]
    basis = (
        f"adjusting for {join_and(adjusted)}"
        if adjusted
        else "with no other adjustments"
    )

    intro = f"Based on {reg['n']:,} student records{scope}, {basis}:"
    items = "".join(f"<li>{escape(s)}</li>" for s in sentences)
    return (
        f'<p class="mb-1">{escape(intro)}</p><ul>{items}</ul>'
        '<span class="text-muted small">These are associations, not proof that one thing causes the other.</span>'
    )

def _regression_table(reg):
    if "error" in reg:
        return ui.div(reg["error"], class_="alert alert-warning py-2")

    me, relabel, focal = _effects_frame(reg)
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


def _outcome_choices(y: str) -> dict[str, str]:
    labels = value_labels_for(y)
    return {"1": str(labels.get(1, labels.get("1", "Yes"))), "0": str(labels.get(0, labels.get("0", "No")))}


@module.ui
def analysis_card_ui(
    x='Chapter',
    y='Has Scholarship',
    start_sem='DEFAULT',
    end_sem='DEFAULT',
    controls='DEFAULT',
):
    if start_sem == 'DEFAULT':
        start_sem = data.semesters[0]
    if end_sem ==  'DEFAULT':
        end_sem = data.semesters[-1]

    if controls == 'DEFAULT':
        controls = CONTROLS_DIC["defaults"]
        selected_panel = 'semester'
    else:
        selected_panel = 'controls'

    return ui.card(
        ui.card_body(
            ui.output_ui("filter_error_banner"),
            ui.layout_columns(
                ui.div( # side bar
                    ui.div( # question box
                        ui.div( # question
                            ui.span("Does"),
                            ui.input_select("y", None, {y: question_text(y) for y in YS}, selected=y),
                            class_="question-line",
                        ),
                        ui.div(
                            ui.span("vary with"),
                            ui.input_select("x", None, {x: question_text(x) for x in XS}, selected=x),
                            class_="question-line",
                        ),
                        filter_question(), 
                        ui.div(
                            ui.span("between semesters"),
                            ui.input_select("sem_start", None, data.semesters, selected=start_sem),
                            ui.span("to"),
                            ui.input_select(
                                "sem_end",
                                None,
                                data.semesters,
                                selected=end_sem if len(data.semesters) > 1 else start_sem,
                            ),
                            ui.span("?"),
                            class_="question-line",
                        ),
                        class_="question-box",
                    ),
                    filters_panel_ui("filters_ui"),
                    class_='side-bar'
                ),
                ui.div( # main
                    ui.div( # graph
                        semester_nav_ui("sem_nav"),
                        output_widget("graph"),
                        style="position: sticky; top: 1rem;",
                    ),
                    student_table_ui(
                        "student_table",
                        ui.input_radio_buttons(
                            "outcome_group",
                            None,
                            _outcome_choices(YS[0]),
                            inline=True,
                        ),
                    ),
                    ui.div( # regression table
                        ui.output_ui('reference_selection'),
                        ui.navset_tab(
                            ui.nav_panel(
                                "Adjusted only for Semester",
                                ui.output_ui("semester_table"),
                                value="semester",
                            ),
                            ui.nav_panel(
                                "With Control Variables",
                                ui.input_checkbox_group(
                                    "controls",
                                    "Also adjust for:",
                                    choices={c: display_name(c) for c in CONTROL_CHOICES},
                                    selected=controls,
                                    inline=True,
                                ),
                                ui.p(
                                    "If looking at data across multiple semesters, then semester is always adjusted for. "
                                    "Controls are hidden if they match the outcome or the variable of interest, overlap with an "
                                    "active filter, or are left with only one value by the filters.",
                                    class_="text-muted small",
                                ),
                                ui.output_ui("custom_table"),
                                value="controls",
                            ),
                            selected=selected_panel,
                            id="reg_tab",
                        ),
                        ui.output_ui("write_up_text"),
                        
                    ),
                ), 
                
                col_widths=(5, 7)
            ),
        ),
    )

@module.server
def analysis_card_server(input, output, session, 
        reference_default='DEFAULT',
        default_filters=None,
        card_controls=None,
    ):

    active_filters = filters_server(
        "filters_ui",
        toggle_trigger=input.filter_toggle,
        hidden_when_cols=("x", "y"),
        excluded_cols_fn=lambda: (input.x(), input.y()),
        initial_filters=default_filters,
    )

    def current_reference():
        return input.reference() if "reference" in input else None


    @render.ui
    def reference_selection():
        req(not x_filter_error())
        x = input.x()
        if x not in DEFAULT_CATEGORICALS:
            return None
        df = choose_dataset([x, *input.controls()])
        levels = ordered_levels_for(x, df[x].dropna().unique())
        default = stats.pick_reference(df, x, y=input.y())
        with reactive.isolate():
            current = current_reference()
        if reference_default == 'DEFAULT':
            selected = current if current in levels else default
        else:
            selected = reference_default
        return ui.div(
            ui.input_select(
                "reference",
                ui.span("Baseline group", class_="small text-muted"),
                [default] + [l for l in levels if l != default],
                selected=selected,
                width="200px",
            ),
            class_="ref-picker",
        )

    @reactive.effect
    def _sync_x_choices():
        y = input.y()
        with reactive.isolate():
            current = input.x()
        choices = {
            x: question_text(x)
            for x in XS
            if x != y and {x, y} not in NO_XY_PAIRS
        }
        ui.update_select(
            "x",
            choices=choices,
            selected=current if current in choices else next(iter(choices)),
        )

    @reactive.effect
    @reactive.event(input.sem_start)
    def _update_end_sem():
        start_val = input.sem_start()
        if not start_val or start_val not in data.semesters:
            return
        start_idx = data.semesters.index(start_val)
        valid_end_sems = data.semesters[start_idx:]
        current_end = input.sem_end()
        new_selected = (
            current_end if current_end in valid_end_sems else valid_end_sems[0]
        )
        ui.update_select("sem_end", choices=valid_end_sems, selected=new_selected)

    @reactive.calc
    def sems_in_range():
        i0 = data.semesters.index(input.sem_start())
        i1 = data.semesters.index(input.sem_end())
        return data.semesters[i0 : max(i0, i1) + 1]

    @reactive.calc
    def filtered_sets():
        return filter_frames(sems_in_range(), active_filters())

    def choose_dataset(cols):
        return pick_dataset(filtered_sets(), cols)

    current_sem = semester_nav_server(
        "sem_nav", available_sems_fn=sems_in_range, start_at_latest=True
    )

    @reactive.calc
    def x_filter_error():
        x, y = input.x(), input.y()
        df = choose_dataset([x])
        if len(df) == 0:
            return "No students are left after filtering. Widen the filters or the semester range."
        for col in (x, y):
            vals = df[col].dropna().unique()
            if len(vals) >= 2:
                continue
            labels = value_labels_for(col)
            if labels and len(vals) == 1:
                v = vals[0]
                lbl = labels.get(v, labels.get(str(v)))
                group = (
                    f"students"
                    if col in data.RAW_COLUMN
                    else f"{lbl} students"
                )
                return (
                    f"Only {group} are left after filtering, so there is nothing to compare. "
                    "Widen the filters or the semester range."
                )
            return (
                f"Fewer than two {col} groups are left after filtering, so there is nothing to compare. "
                f"Select more {col} groups or widen the other filters."
            )
        return None

    @render.ui
    def filter_error_banner():
        msg = x_filter_error()
        return ui.div(msg, class_="alert alert-warning py-2") if msg else None

    @reactive.calc
    def control_limits():
        return {
            "filters": list(active_filters().keys()),
            "constant": [
                c
                for c in CONTROL_CHOICES
                if choose_dataset([c])[c].nunique() < 2
            ],
        }

    @render_widget
    def graph():
        req(not x_filter_error())
        x, y = input.x(), input.y()
        df = choose_dataset([x])
        order = ordered_levels_for(x, df[x].dropna().unique())
        df = df[df["Semester"] == current_sem()]

        bars = df.groupby(x)[y].mean().reindex(order).reset_index().round(3)
        raw_levels = bars[x].tolist()

        x_labels = value_labels_for(x)
        if x_labels:
            bars[x] = bars[x].map(lambda v: label_for(x, v))

        fig = px.bar(
            bars,
            x=x,
            y=y,
            text=y,
            labels={x: display_name(x), y: display_name(y)},
        )

        label_data = df.groupby(x)[y].agg(["sum", "count"]).reindex(order)
        label_strs = (
            label_data["sum"].astype(str) + "/" + label_data["count"].astype(str)
        )

        fig.update_traces(
            marker=dict(color=GRIZ_MAROON),
            texttemplate="%{customdata} students<br>(%{y:.1%})",
            customdata=list(label_strs),
            textangle=0,
            textposition="outside",
            cliponaxis=False,
            hoverinfo="none",
            hovertemplate=None,
        )
        fig.update_layout(
            xaxis=dict(tickangle=0),
            hovermode="closest",
        )

        fig = go.FigureWidget(fig)

        def on_bar_click(trace, points, state):
            with reactive.isolate():
                sel = list(selected_levels())
            for i in points.point_inds:
                lvl = raw_levels[i]
                if lvl in sel:
                    sel.remove(lvl)
                else:
                    sel.append(lvl)
            selected_levels.set(tuple(sel))
            trace.marker.color = [
                GRIZ_MAROON_LIGHT if l in sel else GRIZ_MAROON for l in raw_levels
            ]

        fig.data[0].on_click(on_bar_click)
        return fig
    
    @reactive.calc
    def semester_reg():
        df = choose_dataset(tuple([input.x()]) + input.controls())
        return stats.logistic_regression(
            df[df[input.x()].notna()],
            input.y(),
            input.x(),
            reference=current_reference(),
        )

    @render.ui
    def semester_table():
        req(not x_filter_error())
        return _regression_table(semester_reg())

    wanted = card_controls or tuple(CONTROLS_DIC["defaults"])
    wanted = reactive.value(wanted)

    @reactive.effect
    @reactive.event(input.controls, ignore_init=True)
    def _remember_wanted():
        x, y = input.x(), input.y()
        visible = set(stats.available_controls(x, y, **control_limits()))
        kept_hidden = [c for c in wanted() if c not in visible]
        wanted.set(tuple(kept_hidden + list(input.controls())))

    @reactive.effect
    def _sync_control_choices():
        x, y = input.x(), input.y()
        limits = control_limits()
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

    @reactive.calc
    def custom_reg():
        x, y = input.x(), input.y()
        controls = stats.clean_controls(x, y, input.controls(), **control_limits())
        df = choose_dataset([x, y] + controls)
        df = df.dropna(subset=[x, y] + controls)
        return stats.logistic_regression(
            df, y, x, controls=controls, reference=current_reference()
        )

    @render.ui
    def custom_table():
        req(not x_filter_error())
        return _regression_table(custom_reg())

    @reactive.effect
    @reactive.event(input.y)
    def _sync_outcome_radios():
        ui.update_radio_buttons(
            "outcome_group", choices=_outcome_choices(input.y()), selected="1"
        )

    def _current_outcome_int() -> int:
        try:
            val = input.outcome_group()
        except Exception:
            val = None
        return int(val or "1")

    selected_levels = student_table_server(
        "student_table",
        frames_fn=filtered_sets,
        current_sem_fn=current_sem,
        active_filters_fn=active_filters,
        reset_triggers_fn=lambda: (
            input.x(),
            input.y(),
            _current_outcome_int(),
            current_sem(),
            tuple(active_filters().items()),
            tuple(sems_in_range()),
        ),
        row_filter_fn=lambda df, sel: df[
            df[input.x()].isin(sel) & (df[input.y()] == _current_outcome_int())
        ],
        title_fn=lambda sel, sem, rows: (
            f"{', '.join(str(value_labels_for(input.x()).get(l, value_labels_for(input.x()).get(str(l), l))) for l in sel)}: "
            f"{_outcome_choices(input.y())[str(_current_outcome_int())]}, "
            f"{sem} ({len(rows)} students)"
        ),
        focus_cols_fn=lambda: [input.x(), data.RAW_COLUMN.get(input.y(), input.y())],
        filename_prefix="analysis_students",
    )

    @render.ui
    def write_up_text():
        req(not x_filter_error())
        reg = custom_reg() if input.reg_tab() == "controls" else semester_reg()
        text = _write_up(reg, input.y(), active_filters())
        return ui.div(ui.HTML(text), class_="write-up") if text else None