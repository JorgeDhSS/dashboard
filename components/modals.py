from dash import html, dcc
import dash_bootstrap_components as dbc


def create_modals() -> html.Div:
    """Retorna el contenedor con los modales interactivos del dashboard."""
    return html.Div([
        # Modal 1: Detalles de Precisión, Sensibilidad, mAP50 y mAP50-95
        dbc.Modal(
            id="modal-pr",
            size="lg",
            is_open=False,
            children=[
                dbc.ModalHeader(dbc.ModalTitle("Detalles: Precisión, Sensibilidad y mAP")),
                dbc.ModalBody([
                    dbc.Checklist(
                        id="chk-pr-metrics",
                        options=[
                            {"label": "Precisión", "value": "metrics/precision(B)"},
                            {"label": "Sensibilidad", "value": "metrics/recall(B)"},
                            {"label": "mAP50", "value": "metrics/mAP50(B)"},
                            {"label": "mAP50-95", "value": "metrics/mAP50-95(B)"},
                        ],
                        value=[
                            "metrics/precision(B)",
                            "metrics/recall(B)",
                            "metrics/mAP50(B)",
                            "metrics/mAP50-95(B)",
                        ],
                        inline=True,
                        className="mb-3",
                    ),
                    html.Div(id="container-pr-modal-charts"),
                ]),
            ],
        ),

        # Modal 2: Expansión de cualquiera de las 3 gráficas de pérdida
        dbc.Modal(
            id="modal-expand",
            size="lg",
            is_open=False,
            children=[
                dbc.ModalHeader(dbc.ModalTitle(id="modal-expand-title")),
                dbc.ModalBody(dcc.Graph(id="graph-expanded")),
            ],
        ),

        # Modal 3: Tabla comparativa de brechas (Validación - Entrenamiento)
        dbc.Modal(
            id="modal-loss-details",
            size="lg",
            is_open=False,
            children=[
                dbc.ModalHeader(dbc.ModalTitle("Resumen de brechas (Entrenamiento vs. Validación)")),
                dbc.ModalBody(html.Div(id="container-loss-summary")),
            ],
        ),
    ])