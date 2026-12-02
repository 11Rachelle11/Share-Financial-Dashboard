from shiny import App, ui
from analysis_card import analysis_card_server, analysis_card_ui
from count_card import count_card_server, count_card_ui
from time_card import time_card_ui, time_card_server
from shared import SHARED_CSS

def server_demonstration(input, output, session):
    count_card_server('count_card'),
    analysis_card_server("analysis_sch_chp_1")
    analysis_card_server("analysis_sch_chp_2")
    analysis_card_server("analysis_sch_33",
        default_filters={
            "Chapter": ["Ch 33", 'Ch 33 Partial'],
        },
        card_controls=['Part Time', 'Online', 'Tuition / 1000']
    )

demonstration = {
    'ui': ui.page_fluid(
        ui.tags.style(SHARED_CSS),
        count_card_ui('count_card'),
        analysis_card_ui("analysis_sch_chp_1", 
            y='Has Scholarship',
            x='Chapter',
            controls=['Degree Type', 'Online', 'Part Time', 'Tuition / 1000']
        ),
        analysis_card_ui("analysis_sch_chp_2", 
            y='Has Scholarship, T&F Unrestricted',
            x='Chapter',
            controls=['Degree Type', 'Online', 'Part Time', 'Tuition / 1000']
        ),
        analysis_card_ui("analysis_sch_33", 
            y='Has Scholarship',
            x='Broad Type',
            controls=['Tuition / 1000']
        ),
        style="padding: 1.5rem;",
    ),
    'server': server_demonstration
}

def test_server(input, output, session):
    print("ENTERED test_server")
    time_card_server('time_card')

test = {
    'ui': ui.page_fluid(
        ui.tags.style(SHARED_CSS),
        time_card_ui('time_card'),
        style="padding: 1.5rem;",
    ),
    'server': test_server

}

def make_app(dic):
    app = App(dic['ui'], dic['server'])
    return app

app = make_app(demonstration)
