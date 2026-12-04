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

@module.ui
def analysis_card_ui(
    x='Chapter',
    y='Has Scholarship',
    start_sem='DEFAULT',
    end_sem='DEFAULT',
):
    start_sem, end_sem = resolve_semester_range(start_sem, end_sem)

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
                        semester_range_inputs(start_sem, end_sem, "between semesters", "to", "?"),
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
                    ui.output_ui("outcome_toggle"),
                    student_table_ui("student_table"),
                    ui.div( # regression table
                        ui.output_ui('reference_selection'),
                        regression_tabs_ui(CONTROLS_DIC["defaults"]),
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

    sems_in_range = semester_range_server(input)    # also keeps the end semester at or after the start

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
                    "students"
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
        return warning_alert(x_filter_error())

    @reactive.calc
    def control_limits():
        return compute_control_limits(active_filters(), choose_dataset)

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

        style_bars(fig, label_strs, SHARE_BAR_TEXT)
        fig.update_layout(
            xaxis=dict(tickangle=0),
            hovermode="closest",
        )

        fig = go.FigureWidget(fig)

        wire_bar_selection(fig, raw_levels, selected_levels)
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
        return regression_table(semester_reg())

    controls_server(
        input,
        x_fn=lambda: input.x(),
        y_fn=lambda: input.y(),
        limits_fn=control_limits,
        initial=card_controls,
    )

    if card_controls:       # a card that is given its own controls opens on the controls tab
        @reactive.effect
        def _open_controls_tab():
            ui.update_navset("reg_tab", selected="controls")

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
        return regression_table(custom_reg())


    selected_levels = student_table_server(
        "student_table",
        frames_fn=filtered_sets,
        current_sem_fn=current_sem,
        active_filters_fn=active_filters,
        reset_triggers_fn=lambda: (
            input.x(),
            input.y(),
            current_sem(),
            tuple(active_filters().items()),
            tuple(sems_in_range()),
        ),
        row_filter_fn=lambda df, sel: df[
            df[input.x()].isin(sel) & (df[input.y()] == current_outcome_int(input))
        ],
        title_fn=lambda sel, sem, rows: (
            f"{', '.join(str(value_labels_for(input.x()).get(l, value_labels_for(input.x()).get(str(l), l))) for l in sel)}: "
            f"{outcome_choices(input.y())[str(current_outcome_int(input))]}, "
            f"{sem} ({len(rows)} students)"
        ),
        focus_cols_fn=lambda: [input.x(), data.RAW_COLUMN.get(input.y(), input.y())],
        filename_prefix="analysis_students",
    )
    
    outcome_toggle_server(selected_levels, input.y)

    @render.ui
    def write_up_text():
        req(not x_filter_error())
        reg = custom_reg() if input.reg_tab() == "controls" else semester_reg()
        text = regression_write_up(reg, input.y(), active_filters())
        return ui.div(ui.HTML(text), class_="write-up") if text else None