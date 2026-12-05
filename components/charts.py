
import pandas as pd
import plotly.graph_objects as go
from config import COLORS

# --- FUNCIONES DE VISUALIZACIÓN ---
def base_layout(fig, x_title="", y_title="", height=210):
    fig.update_layout(
        height=height,
        margin=dict(l=45, r=15, t=15, b=35),
        plot_bgcolor=COLORS["bg_main"],
        paper_bgcolor=COLORS["bg_card"],
        font=dict(color=COLORS["text"], size=11),
        xaxis=dict(title=x_title, gridcolor=COLORS["grid"]),
        yaxis=dict(title=y_title, gridcolor=COLORS["grid"]),
        showlegend=False,
    )
    return fig


def make_band_chart(df, train_col, val_col, height=190):
    fig = go.Figure()
    if train_col in df.columns and val_col in df.columns:
        fig.add_trace(go.Scatter(
            x=df["epoch"], y=df[train_col],
            mode="lines", name="Entrenamiento",
            line=dict(color=COLORS["primary"], width=2.2),
        ))
        fig.add_trace(go.Scatter(
            x=df["epoch"], y=df[val_col],
            mode="lines", name="Validación",
            line=dict(color=COLORS["accent"], width=2.2, dash="dash"),
            fill="tonexty", fillcolor="rgba(140, 45, 4, 0.12)",
        ))
    return base_layout(fig, x_title="Etapa", y_title="Valor", height=height)


def make_time_chart(df):
    fig = go.Figure(go.Scatter(
        x=df["epoch"], y=df["time"],
        mode="lines+markers",
        line=dict(color=COLORS["primary"], width=2.5),
        marker=dict(size=6),
    ))
    return base_layout(fig, x_title="Época", y_title="Minutos", height=180)


def make_pr_chart(df):
    fig = go.Figure()
    p_col, r_col = "metrics/precision(B)", "metrics/recall(B)"
    if p_col in df.columns and r_col in df.columns and not df.empty:
        fig.add_trace(go.Scatter(
            x=df[r_col], y=df[p_col],
            mode="lines+markers",
            line=dict(color=COLORS["primary"], width=2.5),
            marker=dict(size=6, color=COLORS["accent"]),
            text=[f"Época {int(e)}" for e in df["epoch"]],
            hovertemplate="%{text}<br>Sensibilidad: %{x:.3f}<br>Precisión: %{y:.3f}<extra></extra>",
        ))
        fig.add_annotation(
            x=df[r_col].iloc[0], y=df[p_col].iloc[0],
            text="Etapa 1", showarrow=True, arrowhead=2, ax=20, ay=-25,
            font=dict(color=COLORS["text"], size=11),
        )
        if len(df) > 1:
            fig.add_annotation(
                x=df[r_col].iloc[-1], y=df[p_col].iloc[-1],
                text="Última etapa", showarrow=True, arrowhead=2, ax=-30, ay=25,
                font=dict(color=COLORS["text"], size=11),
            )
    return base_layout(fig, x_title="Sensibilidad", y_title="Precisión", height=230)

def make_confusion_matrix(
    matrix: list[list[int]],
    x_labels: list[str],
    y_labels: list[str],
    height: int = 360,
) -> go.Figure:
    """Mapa de calor para la matriz de confusión (patrones de error)."""
    fig = go.Figure(go.Heatmap(
        z=matrix, x=x_labels, y=y_labels,
        text=matrix, texttemplate="%{text}",
        textfont={"size": 10},
        colorscale=[[0, COLORS["bg_card"]], [1, COLORS["primary"]]],
        showscale=False,
    ))
    fig = base_layout(
        fig,
        x_title="Valores de predicción",
        y_title="Valores reales",
        height=height,
    )
    fig.update_xaxes(
        automargin=True,
        tickangle=-35,
        dtick=1,
        tickfont=dict(size=10),
    )
    fig.update_yaxes(
        automargin=True,
        dtick=1,
        tickfont=dict(size=10),
        autorange="reversed",  # Opcional: deja la diagonal de arriba-izquierda a abajo-derecha
    )
    return fig
def make_class_balance_chart(
    df_classes: pd.DataFrame,
    selected_symbols: list[str] | None,
    sort_asc: bool = False,
    height: int = 230,
) -> go.Figure:
    """Gráfico de barras horizontales ordenable y filtrable para balance de clases."""
    dff = df_classes[df_classes["simbolo"].isin(selected_symbols or [])]
    dff = dff.sort_values("cantidad", ascending=not sort_asc)
    fig = go.Figure(go.Bar(
        x=dff["cantidad"], y=dff["simbolo"], orientation="h",
        marker_color=COLORS["primary"],
    ))
    return base_layout(fig, x_title="Cantidad de muestras", height=height)


def make_metric_line_chart(df: pd.DataFrame, metric_col: str, height: int = 200) -> go.Figure:
    """Gráfico de líneas individual para las métricas dentro del modal de detalles."""
    fig = go.Figure(go.Scatter(
        x=df["epoch"], y=df[metric_col],
        mode="lines+markers",
        line=dict(color=COLORS["primary"], width=2),
    ))
    return base_layout(fig, x_title="Etapa", y_title="Valor", height=height)
