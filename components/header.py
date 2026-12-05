from dash import html
import dash_bootstrap_components as dbc


def create_header(
    title: str = "OMR Monitor",
    subtitle: str = "Visualización de Entrenamiento",
    user_name: str = "Jorge Domínguez Herrera",
    user_role: str = "Investigador ML / OMR",
    logo_src: str | None = None,
):
    """Retorna el encabezado principal del dashboard con contraste WCAG AAA."""
    logo_element = (
        html.Img(src=logo_src, className="omr-header-logo-img")
        if logo_src
        else html.Div("𝄞", className="omr-header-logo-icon")
    )

    return html.Header(
        className="omr-header",
        children=dbc.Row(
            align="center",
            children=[
                # Izquierda: Logo + Título (recarga la página al hacer clic)
                dbc.Col(
                    html.A(
                        href="/",
                        className="omr-header-brand",
                        children=[
                            logo_element,
                            html.Div([
                                html.Div(title, className="omr-header-title"),
                                html.Div(subtitle, className="omr-header-subtitle"),
                            ]),
                        ],
                    ),
                    md=6,
                ),
                # Derecha: Enlace de recarga (Inicio) + Usuario
                dbc.Col(
                    className="d-flex justify-content-md-end align-items-center gap-3 mt-2 mt-md-0",
                    children=[
                        html.A("↻ Inicio", href="/", className="omr-header-link"),
                        html.Div(
                            className="omr-header-user",
                            children=[
                                html.Div(user_name, className="omr-header-user-name"),
                                html.Div(user_role, className="omr-header-user-role"),
                            ],
                        ),
                    ],
                    md=6,
                ),
            ],
        ),
    )