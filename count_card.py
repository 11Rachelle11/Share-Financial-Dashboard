import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from shiny import module, reactive, render, req, ui
from shinywidgets import output_widget, render_widget
from variable_registry import *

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
    semester_nav_server,
    semester_nav_ui,
    student_table_server,
    student_table_ui,
)

@module.ui
def count_card_ui():
    return ui.div(
            ui.card(
                ui.output_ui("filter_error_banner"),
                ui.layout_columns(
                    ui.div( # side bar
                        ui.div( # question box
                            ui.div( # How many students
                                ui.span("How many students"),
                                filter_scope_ui("filters_ui"),
                                ui.input_action_button(
                                    "filter_toggle",
                                    "(Filter student characteristics)",
                                    class_="btn-link p-0 filter-toggle",
                                ),
                                class_="question-line",
                            ),
                            ui.div( # count drop down
                                ui.input_select(
                                    "count_var",
                                    None,
                                    count_line_choices(),
                                ),
                                ui.span("?"),
                                class_="question-line",
                            ),
                            class_="question-box",
                        ),
                        filters_panel_ui("filters_ui"),
                        class_="side-bar",
                    ),
                    ui.div( # main body
                        ui.div( # graph
                            semester_nav_ui("sem_nav"),
                            output_widget("graph"),
                            ui.output_ui("denominator_note"),
                        ),
                        student_table_ui("student_table"),
                    ),
                col_widths=(5, 7),
                ),
            ),
            class_='card',
        )


@module.server
def count_card_server(input, output, session):
    active_filters = filters_server(
        "filters_ui",
        toggle_trigger=input.filter_toggle,
        hidden_when_cols=("count_var",),
        excluded_cols_fn=lambda: (input.count_var(),),
        include_students_prefix=False,
    )

    current_sem = semester_nav_server(
        "sem_nav",
        available_sems_fn=lambda: data.semesters,
        start_at_latest=True,
    )

    @reactive.calc
    def sem_filtered_df() -> pd.DataFrame:
        sem = current_sem()
        col = input.count_var()
        if not sem or not col:
            return pd.DataFrame()
        active = active_filters()
        frames = filter_frames([sem], active)
        df = pick_dataset(frames, [col] + list(active.keys()))
        return df[(df["Semester"] == sem) & df[col].notna()]

    @reactive.calc
    def count_error() -> str | None:
        df = sem_filtered_df()
        if len(df) == 0:
            return "No students with known values for this variable match the current filters and semester."
        return None

    @render.ui
    def filter_error_banner():
        msg = count_error()
        return ui.div(msg, class_="alert alert-warning py-2") if msg else None

    @reactive.calc
    def bar_summary() -> pd.DataFrame:
        col = input.count_var()
        df = sem_filtered_df()
        if df.empty:
            return pd.DataFrame(columns=["raw_level", "label", "count", "pct"])

        order = ordered_levels_for(col, df[col].unique())
        counts = df.groupby(col).size().reindex(order, fill_value=0)
        total = int(counts.sum())
        value_map = value_labels_for(col)

        rows = []
        for lvl, cnt in counts.items():
            cnt_int = int(cnt)
            pct = (cnt_int / total * 100.0) if total > 0 else 0.0
            rows.append(
                {
                    "raw_level": lvl,
                    "label": str(label_for(col, lvl)),
                    "count": cnt_int,
                    "pct": pct,
                }
            )
        return pd.DataFrame(rows)

    @render.ui
    def denominator_note():
        req(not count_error())
        df = sem_filtered_df()
        col = input.count_var()
        return ui.p(
            f"Percentages are out of {len(df):,} students with known {display_name(col)} in {current_sem()}.",
            class_="text-muted small mt-1 mb-0",
        )

    @render_widget
    def graph():
        req(not count_error())
        col = input.count_var()
        summary = bar_summary()
        raw_levels = summary["raw_level"].tolist()
        pct_labels = [f"{p:.1f}%" for p in summary["pct"]]

        fig = px.bar(
            summary,
            x="label",
            y="count",
            text="count",
            labels={"label": display_name(col), "count": "Number of Students"},
        )
        fig.update_traces(
            marker=dict(color=GRIZ_MAROON),
            texttemplate="%{y:,} students<br>(%{customdata})",
            customdata=pct_labels,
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

    selected_levels = student_table_server(
        "student_table",
        frames_fn=lambda: filter_frames(
            [current_sem()] if current_sem() else [], active_filters()
        ),
        current_sem_fn=current_sem,
        active_filters_fn=active_filters,
        reset_triggers_fn=lambda: (
            input.count_var(),
            current_sem(),
            tuple(active_filters().items()),
        ),
        row_filter_fn=lambda df, sel: df[
            df[input.count_var()].isin(sel) & df[input.count_var()].notna()
        ],
        title_fn=lambda sel, sem, rows: (
            f"{', '.join(str(value_labels_for(input.count_var()).get(l, value_labels_for(input.count_var()).get(str(l), l))) for l in sel)}: "
            f"{sem} ({len(rows):,} students)"
        ),
        focus_cols_fn=lambda: [
            input.count_var(),
            data.RAW_COLUMN.get(input.count_var(), input.count_var()),
        ],
        filename_prefix="count_students",
    )