#RUN: gunicorn app:server
import pandas as pd
from dash import Dash, html, dcc, Input, Output, State, ctx
import dash_bootstrap_components as dbc

from config import COLORS, CSV_PATH, REFRESH_INTERVAL_MS
from utils.data_loader import load_training_csv, check_training_alerts
from components.header import create_header
from components.modals import create_modals
from components.charts import (
    make_band_chart,
    make_time_chart,
    make_pr_chart,
    make_confusion_matrix,
    make_class_balance_chart,
    make_metric_line_chart,
)
from components.tables import (
    make_time_table,
    make_error_freq_table,
    make_loss_gap_table,
)

def get_card_class(state: str = "normal") -> str:
    classes = {
        "focus": "omr-card omr-card--focus",
        "dim": "omr-card omr-card--dim",
        "normal": "omr-card",
    }
    return classes.get(state, "omr-card")


# --- 2. DATOS COMPLEMENTARIOS (Dataset y matriz de confusión) ---
df_classes = pd.DataFrame({
    "simbolo": ["Sol", "Do", "Puntillo", "Corchea", "Re", "Fa", "Mi", "Semicorchea", "La", "Si"],
    "cantidad": [160, 145, 120, 75, 130, 95, 110, 60, 85, 140],
})

CONF_X = ["Sol", "Do", "Re", "Semicorchea", "Puntillo", "Corchea", "Fa", "Mi", "La", "Si"]
CONF_Y = CONF_X

# Matriz 11x11: diagonal = aciertos, fuera de diagonal = confusiones
CONF_MATRIX = [
    # Sol   Do   Re  Semi  Corc   Fa   Mi Pnto   La   Si
    [ 142,   3,   2,   2,   1,   4,   2,   0,   3,   2],  # Sol
    [   2, 130,   6,   1,   0,   1,   2,   3,   0,   1],  # Do
    [   1,   5, 115,   1,   0,   0,   2,   5,   0,   1],  # Re
    [   0,   0,   0,  34,   2,  18,   0,   0,   4,   1],  # Semicorchea (alta confusión con Corchea)
    [   0,   0,   0,   3,  98,   2,   0,   0,  16,   1],  # Puntillo (confusión con Punto)
    [   1,   0,   0,  14,   2,  55,   0,   0,   2,   1],  # Corchea
    [   4,   1,   2,   0,   0,   0,  82,   4,   0,   2],  # Fa
    [   1,   2,   4,   0,   2,   0,   5,  96,   0,   1],  # Mi
    [   3,   1,   1,   0,   3,   0,   2,   1,   0, 126],  # La
    [   2,   1,   0,   0,   0,   0,   1,   1,   0,   7],  # Si
]

# Tabla de frecuencias calculada automáticamente desde la matriz (100% consistente)
df_freq = pd.DataFrame({
    "Símbolo": CONF_Y,
    "Correcto": [CONF_MATRIX[i][i] for i in range(len(CONF_Y))],
    "Incorrecto": [sum(CONF_MATRIX[i]) - CONF_MATRIX[i][i] for i in range(len(CONF_Y))],
})
# --- 3. LAYOUT PRINCIPAL ---
app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
server = app.server
app.title = "Dashboard OMR - Monitoreo de Entrenamiento"

app.layout = dbc.Container(
    fluid=True,
    style={"backgroundColor": COLORS["bg_main"], "color": COLORS["text"], "minHeight": "100vh", "padding": "16px"},
    children=[
        # Temporizador en vivo y estados de interfaz
        dcc.Interval(id="interval-refresh", interval=REFRESH_INTERVAL_MS, n_intervals=0),
        dcc.Store(id="store-time-view", data="chart"),
        dcc.Store(id="store-error-view", data="matrix"),
        dcc.Store(id="store-sort-asc", data=False),
        dcc.Store(id="store-active-task", data="all"),
        html.Div(id="dummy-scroll", className="omr-card"),
        create_header(),
        # ================= STORYTELLING (TASK MAP) =================
        html.Div(
            className="omr-card omr-card--story",
            children=[
                dbc.Row([
                    dbc.Col(
                        html.Div([
                            html.Span("Guía de monitoreo · ", style={"fontWeight": "700", "color": COLORS["primary"]}),
                            html.Span("¿Qué deseas evaluar en este momento?", style={"fontWeight": "600"}),
                        ]),
                        md=12,
                        className="mb-2",
                    ),
                    dbc.Col(
                        html.Div(
                            className="d-flex flex-wrap gap-2 mb-3",
                            children=[
                                dbc.Button("Panorama general", id="btn-task-all"),
                                dbc.Button("1. ¿Qué tanta precisión tiene mi modelo?", id="btn-task-1"),
                                dbc.Button("2. ¿Es hora de parar el entrenamiento?", id="btn-task-2"),
                                dbc.Button("3. ¿Qué símbolos fallan y faltan en el dataset?", id="btn-task-3"),
                            ],
                        ),
                        md=12,
                    ),
                    dbc.Col(html.Div(id="storytelling-panel"), md=12),
                ]),
            ],
        ),
        dbc.Row([
            dbc.Col(md=6, children=[
                # 1. Precisión y sensibilidad
                html.Div(id="card-pr", className="omr-card", children=[
                    dbc.Row([
                        dbc.Col(html.H5("Precisión y sensibilidad", style={"fontWeight": "700", "margin": 0}), width="auto"),
                        dbc.Col(dbc.Button("Ver Detalles", id="btn-pr-details", className="omr-btn"), width="auto", className="ms-auto"),
                    ], align="center", className="mb-2"),
                    dcc.Graph(id="graph-pr-connected", config={"displayModeBar": False}),
                ]),
            ]),
            dbc.Col(md=6, children=[
                # 2. Avance cronológico
                html.Div(id="card-time", className="omr-card", children=[
                    dbc.Row([
                        dbc.Col(html.H5("Avance cronológico", style={"fontWeight": "700", "margin": 0}), width="auto"),
                        dbc.Col(dbc.Button("Tabla", id="btn-toggle-time", className="omr-btn"), width="auto", className="ms-auto"),
                    ], align="center", className="mb-2"),
                    html.Div(id="container-time"),
                ]),
            ])
        ]),
        # ================= 3. GENERALIZACIÓN DE RUIDO =================
        html.Div(id="card-loss", className="omr-card", children=[
            html.H5("Generalización de ruido", style={"fontWeight": "700", "textAlign": "center", "marginBottom": "12px"}),
            dbc.Row([
                dbc.Col(md=3, children=[
                    dbc.Row([
                        dbc.Col(html.Strong("Box-loss"), width="auto"),
                        dbc.Col(dbc.Button("⤢", id="btn-expand-box", size="sm", className="omr-btn"), width="auto", className="ms-auto"),
                    ], align="center"),
                    dcc.Graph(id="graph-box-loss", config={"displayModeBar": False}),
                ]),
                dbc.Col(md=3, children=[
                    dbc.Row([
                        dbc.Col(html.Strong("Cls-loss"), width="auto"),
                        dbc.Col(dbc.Button("⤢", id="btn-expand-cls", size="sm", className="omr-btn"), width="auto", className="ms-auto"),
                    ], align="center"),
                    dcc.Graph(id="graph-cls-loss", config={"displayModeBar": False}),
                ]),
                dbc.Col(md=3, children=[
                    dbc.Row([
                        dbc.Col(html.Strong("Dfl-loss"), width="auto"),
                        dbc.Col(dbc.Button("⤢", id="btn-expand-dfl", size="sm", className="omr-btn"), width="auto", className="ms-auto"),
                    ], align="center"),
                    dcc.Graph(id="graph-dfl-loss", config={"displayModeBar": False}),
                ]),
                dbc.Col(md=3, className="d-flex flex-column justify-content-center align-items-start ps-4", children=[
                    dbc.Button("Ver Detalles", id="btn-loss-details", className="omr-btn"),
                    html.Div([
                        html.Span("━━ ", style={"color": COLORS["primary"], "fontWeight": "bold"}),
                        html.Span("Entrenamiento"),
                    ], className="mb-1"),
                    html.Div([
                        html.Span("╌╌ ", style={"color": COLORS["accent"], "fontWeight": "bold"}),
                        html.Span("Validación"),
                    ]),
                ]),
            ]),
        ]),

        # ================= BLOQUE PRINCIPAL (2 COLUMNAS) =================
        dbc.Row([
            dbc.Col(md=6, children=[
                # 4. Balance de clases
                html.Div(id="card-balance", className="omr-card", children=[
                    dbc.Row([
                        dbc.Col(html.H5("Balance de clases", style={"fontWeight": "700", "margin": 0}), width="auto"),
                        dbc.Col(dbc.Button("↑↓ Ordenar", id="btn-sort-classes", className="omr-btn"), width="auto", className="ms-2"),
                    ], align="center", className="mb-2"),
                    dbc.Row([
                        dbc.Col(md=7, children=[
                            dcc.Graph(id="graph-class-balance", config={"displayModeBar": False}),
                        ]),
                        dbc.Col(md=5, children=[
                            html.Strong("Filtrar por símbolo", style={"fontSize": "0.9rem"}),
                            dbc.Checklist(
                                id="chk-symbols",
                                options=[{"label": s, "value": s} for s in df_classes["simbolo"]],
                                value=["Sol", "Do", "Puntillo", "Corchea"],
                                style={"columnCount": 2, "fontSize": "0.85rem", "marginTop": "8px"},
                            ),
                        ]),
                    ]),
                ]),
            ]),
            dbc.Col(md=6, children=[
                # 5. Patrones de error
                html.Div(id="card-error", className="omr-card", children=[
                    dbc.Row([
                        dbc.Col(html.H5("Patrones de error", style={"fontWeight": "700", "margin": 0}), width="auto"),
                        dbc.Col(dbc.Button("Ver tabla de frecuencia", id="btn-toggle-error", className="omr-btn"), width="auto", className="ms-auto"),
                    ], align="center", className="mb-2"),
                    html.Div(id="container-error"),
                ]),
            ]),
        ]),
        create_modals(),
    ],
)

# --- 4. CALLBACKS ---

@app.callback(
    Output("store-active-task", "data"),
    Output("storytelling-panel", "children"),
    Output("btn-task-all", "className"),
    Output("btn-task-1", "className"),
    Output("btn-task-2", "className"),
    Output("btn-task-3", "className"),
    Output("card-time", "className"),
    Output("card-pr", "className"),
    Output("card-error", "className"),
    Output("card-balance", "className"),
    Output("card-loss", "className"),
    Input("btn-task-all", "n_clicks"),
    Input("btn-task-1", "n_clicks"),
    Input("btn-task-2", "n_clicks"),
    Input("btn-task-3", "n_clicks"),
    Input("interval-refresh", "n_intervals"),
    State("store-active-task", "data"),
)
def update_task_guide(n_all, n1, n2, n3, n_intervals, current_task):
    current_task = current_task
    task_map_clicks = {
        "btn-task-all": "all",
        "btn-task-1": "task-1",
        "btn-task-2": "task-2",
        "btn-task-3": "task-3",
    }
    active = task_map_clicks.get(ctx.triggered_id, current_task)

    df, is_real = load_training_csv(CSV_PATH, n_intervals)
    last_epoch = int(df["epoch"].iloc[-1])
    source_label = "En vivo" if is_real else "Datos de ejemplo"

    btn_classes = {
        key: ("omr-btn" if active == key else "omr-btn--outline")
        for key in ["all", "task-1", "task-2", "task-3"]
    }

    card_class_map = {
        "normal": "omr-card",
        "focus": "omr-card omr-card--focus",
        "dim": "omr-card omr-card--dim",
    }
    if active == "task-1":
        prec = df["metrics/precision(B)"].iloc[-1]
        rec = df["metrics/recall(B)"].iloc[-1]
        banner_bg = COLORS["primary"]
        story = [
            html.Strong(f"Evaluar (Época {last_epoch}): "),
            f"Precisión actual = {prec:.2f} y Sensibilidad = {rec:.2f}. Revisa en 'Precisión y sensibilidad' si ambas suben hacia la esquina superior derecha. ",
            html.Strong("Hacer: "),
            "Detén el entrenamiento si alguna de las dos métricas comienza a caer. Si quieres verlas por separado o revisar mAP50 y mAP50-95, abre 'Ver Detalles'.",
        ]
        cards = ("dim", "focus", "dim", "dim", "dim")

    elif active == "task-2":
        status = check_training_alerts(df, patience=8)
        is_warn = status["level"] == "warning"
        banner_bg = COLORS["accent"] if is_warn else COLORS["primary"]
        action_text = (
            "Se detectó divergencia o estancamiento: considera detener el entrenamiento y aplicar aumento de datos (data augmentation)."
            if is_warn
            else "Las bandas de entrenamiento y validación siguen estables: puedes continuar entrenando."
        )
        story = [
            html.Strong(f"Evaluar (Época {last_epoch}): "),
            f"{status['message']} ",
            html.Strong("Hacer: "),
            action_text,
        ]
        cards = ("focus", "dim", "dim", "dim", "focus")

    elif active == "task-3":
        min_row = df_classes.loc[df_classes["cantidad"].idxmin()]
        worst_err = df_freq.loc[df_freq["Incorrecto"].idxmax()]
        banner_bg = COLORS["primary"]
        story = [
            html.Strong("Evaluar: "),
            f"El símbolo con menos muestras es '{min_row['simbolo']}' ({min_row['cantidad']}) y el de mayor error registrado es '{worst_err['Símbolo']}' ({worst_err['Incorrecto']} fallos). ",
            html.Strong("Hacer: "),
            "Refuerza en el dataset únicamente los símbolos que tengan baja representación y además presenten fallos frecuentes en la matriz.",
        ]
        cards = ("dim", "dim", "focus", "focus", "dim")

    else:
        banner_bg = COLORS["text"]
        story = [
            html.Strong(f"Panorama general ({source_label} · Época {last_epoch}): "),
            "Selecciona cualquiera de las 3 preguntas superiores para enfocar las gráficas relevantes y recibir una guía de acción paso a paso.",
        ]
        cards = ("normal", "normal", "normal", "normal", "normal")

    panel = html.Div(
        story,
        style={
            "backgroundColor": banner_bg,
            "color": COLORS["bg_main"],
            "padding": "10px 14px",
            "borderRadius": "6px",
            "fontSize": "0.9rem",
            "lineHeight": "1.45",
        },
    )

    return (
        active,
        panel,
        btn_classes["all"],
        btn_classes["task-1"],
        btn_classes["task-2"],
        btn_classes["task-3"],
        *[get_card_class(c) for c in cards],
    )


@app.callback(
    Output("graph-pr-connected", "figure"),
    Output("graph-box-loss", "figure"),
    Output("graph-cls-loss", "figure"),
    Output("graph-dfl-loss", "figure"),
    Input("interval-refresh", "n_intervals"),
)
def update_live_charts(n_intervals):
    df, _ = load_training_csv(CSV_PATH, n_intervals)
    return (
        make_pr_chart(df),
        make_band_chart(df, "train/box_loss", "val/box_loss"),
        make_band_chart(df, "train/cls_loss", "val/cls_loss"),
        make_band_chart(df, "train/dfl_loss", "val/dfl_loss"),
    )

@app.callback(
    Output("container-time", "children"),
    Output("btn-toggle-time", "children"),
    Output("store-time-view", "data"),
    Input("btn-toggle-time", "n_clicks"),
    Input("interval-refresh", "n_intervals"),
    State("store-time-view", "data"),
)
def update_time_view(_, n_intervals, current_view):
    df, _ = load_training_csv(CSV_PATH, n_intervals)
    new_view = ("table" if current_view == "chart" else "chart") if ctx.triggered_id == "btn-toggle-time" else current_view

    if new_view == "table":
        return make_time_table(df), "Gráfica", new_view
    return dcc.Graph(figure=make_time_chart(df), config={"displayModeBar": False}), "Tabla", new_view


@app.callback(
    Output("container-error", "children"),
    Output("btn-toggle-error", "children"),
    Output("store-error-view", "data"),
    Input("btn-toggle-error", "n_clicks"),
    State("store-error-view", "data"),
)
def toggle_error_view(n_clicks, current_view):
    new_view = ("table" if current_view == "matrix" else "matrix") if (ctx.triggered_id == "btn-toggle-error" and n_clicks) else current_view

    if new_view == "table":
        return make_error_freq_table(df_freq), "Ver matriz de coincidencia", new_view
    return dcc.Graph(figure=make_confusion_matrix(CONF_MATRIX, CONF_X, CONF_Y), config={"displayModeBar": False}), "Ver tabla de frecuencia", new_view

@app.callback(
    Output("graph-class-balance", "figure"),
    Output("store-sort-asc", "data"),
    Input("chk-symbols", "value"),
    Input("btn-sort-classes", "n_clicks"),
    State("store-sort-asc", "data"),
)
def update_class_balance(selected_symbols, _, sort_asc):
    if ctx.triggered_id == "btn-sort-classes":
        sort_asc = not sort_asc
    return make_class_balance_chart(df_classes, selected_symbols, sort_asc), sort_asc

@app.callback(
    Output("modal-pr", "is_open"),
    Input("btn-pr-details", "n_clicks"),
    State("modal-pr", "is_open"),
    prevent_initial_call=True,
)
def toggle_pr_modal(_, is_open):
    return not is_open

@app.callback(
    Output("container-pr-modal-charts", "children"),
    Input("chk-pr-metrics", "value"),
    Input("interval-refresh", "n_intervals"),
)
def update_pr_modal_charts(selected_metrics, n_intervals):
    df, _ = load_training_csv(CSV_PATH, n_intervals)
    labels = {
        "metrics/precision(B)": "Precisión",
        "metrics/recall(B)": "Sensibilidad",
        "metrics/mAP50(B)": "mAP50",
        "metrics/mAP50-95(B)": "mAP50-95",
    }
    cols = [
        dbc.Col(md=6, className="mb-3", children=[
            html.Strong(labels.get(m, m)),
            dcc.Graph(figure=make_metric_line_chart(df, m), config={"displayModeBar": False}),
        ])
        for m in (selected_metrics or []) if m in df.columns
    ]
    return dbc.Row(cols)

@app.callback(
    Output("modal-expand", "is_open"),
    Output("modal-expand-title", "children"),
    Output("graph-expanded", "figure"),
    Input("btn-expand-box", "n_clicks"),
    Input("btn-expand-cls", "n_clicks"),
    Input("btn-expand-dfl", "n_clicks"),
    State("interval-refresh", "n_intervals"),
    prevent_initial_call=True,
)
def expand_loss_chart(_b, _c, _d, n_intervals):
    df, _ = load_training_csv(CSV_PATH, n_intervals)
    mapping = {
        "btn-expand-box": ("Detalle: Box-loss", "train/box_loss", "val/box_loss"),
        "btn-expand-cls": ("Detalle: Cls-loss", "train/cls_loss", "val/cls_loss"),
        "btn-expand-dfl": ("Detalle: Dfl-loss", "train/dfl_loss", "val/dfl_loss"),
    }
    title, tr, va = mapping[ctx.triggered_id]
    return True, title, make_band_chart(df, tr, va, height=450)

@app.callback(
    Output("modal-loss-details", "is_open"),
    Output("container-loss-summary", "children"),
    Input("btn-loss-details", "n_clicks"),
    State("modal-loss-details", "is_open"),
    State("interval-refresh", "n_intervals"),
    prevent_initial_call=True,
)

def toggle_loss_details(_, is_open, n_intervals):
    df, _ = load_training_csv(CSV_PATH, n_intervals)
    return not is_open, make_loss_gap_table(df)

app.clientside_callback(
    """
    function(nAll, n1, n2, n3) {
        const triggered = dash_clientside.callback_context.triggered;
        if (!triggered || triggered.length === 0) {
            return window.dash_clientside.no_update;
        }
        const btnId = triggered[0].prop_id.split('.')[0];
        const targetMap = {
            'btn-task-1': 'card-pr',
            'btn-task-2': 'card-loss',
            'btn-task-3': 'card-error'
        };
        if (btnId === 'btn-task-all') {
            window.scrollTo({ top: 0, behavior: 'smooth' });
        } else if (targetMap[btnId]) {
            const element = document.getElementById(targetMap[btnId]);
            if (element) {
                element.scrollIntoView({ behavior: 'smooth', block: 'center' });
            }
        }
        return "";
    }
    """,
    Output("dummy-scroll", "children"),
    Input("btn-task-all", "n_clicks"),
    Input("btn-task-1", "n_clicks"),
    Input("btn-task-2", "n_clicks"),
    Input("btn-task-3", "n_clicks"),
    prevent_initial_call=True,
)

if __name__ == "__main__":
    app.run(debug=True)