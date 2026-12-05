import pandas as pd
import dash_ag_grid as dag


def _base_grid(row_data: list[dict], column_defs: list[dict], height: str = "180px") -> dag.AgGrid:
    """Configuración base reutilizable para las tablas de Dash AG Grid."""
    return dag.AgGrid(
        rowData=row_data,
        columnDefs=column_defs,
        defaultColDef={
            "sortable": True,
            "filter": True,
            "resizable": True,
            "flex": 1,
        },
        dashGridOptions={"animateRows": False},
        style={"height": height, "width": "100%"},
    )


def make_time_table(df: pd.DataFrame, height: str = "180px") -> dag.AgGrid:
    """Tabla alternativa para el KPI de Avance cronológico (tiempo por época)."""
    cols = [c for c in ["epoch", "time"] if c in df.columns]
    column_defs = [
        {"field": "epoch", "headerName": "Época"},
        {"field": "time", "headerName": "Minutos CPU"},
    ]
    return _base_grid(df[cols].to_dict("records"), column_defs, height=height)


def make_error_freq_table(df_freq: pd.DataFrame, height: str = "180px") -> dag.AgGrid:
    """Tabla de frecuencias alternativa para el KPI de Patrones de error."""
    column_defs = [{"field": col} for col in df_freq.columns]
    return _base_grid(df_freq.to_dict("records"), column_defs, height=height)


def make_loss_gap_table(df: pd.DataFrame, height: str = "300px") -> dag.AgGrid:
    """Tabla comparativa de brechas (Validación - Entrenamiento) para el modal de pérdidas."""
    data = {"Época": df["epoch"]}

    loss_pairs = [
        ("Brecha Box (val-train)", "val/box_loss", "train/box_loss"),
        ("Brecha Cls (val-train)", "val/cls_loss", "train/cls_loss"),
        ("Brecha Dfl (val-train)", "val/dfl_loss", "train/dfl_loss"),
    ]
    for label, val_col, train_col in loss_pairs:
        if val_col in df.columns and train_col in df.columns:
            data[label] = (df[val_col] - df[train_col]).round(4)

    summary = pd.DataFrame(data)
    column_defs = [{"field": col} for col in summary.columns]
    return _base_grid(summary.to_dict("records"), column_defs, height=height)