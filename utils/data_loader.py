import os
import pandas as pd

REQUIRED_COLS = [
    "epoch", "time",
    "train/box_loss", "train/cls_loss", "train/dfl_loss",
    "val/box_loss", "val/cls_loss", "val/dfl_loss",
    "metrics/precision(B)", "metrics/recall(B)",
    "metrics/mAP50(B)", "metrics/mAP50-95(B)"
]

def load_training_csv(csv_path: str, n_intervals: int | None = None) -> tuple[pd.DataFrame, bool]:
    """
    Carga y limpia results.csv.
    Si se pasa n_intervals, devuelve una fila adicional en cada intervalo (en bucle).
    """
    is_real = False
    df = None

    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
        try:
            df = pd.read_csv(csv_path)
            df.columns = df.columns.str.strip()
            if "val/zls_loss" in df.columns and "val/cls_loss" not in df.columns:
                df = df.rename(columns={"val/zls_loss": "val/cls_loss"})
            df = df.dropna(subset=["epoch"]).sort_values("epoch").reset_index(drop=True)
            is_real = True
        except Exception:
            df = None

    if df is None or df.empty:
        df = pd.DataFrame({
            "epoch": [1, 2, 3, 4, 5, 6, 7],
            "time": [5.2, 7.1, 8.4, 6.0, 7.5, 9.2, 8.0],
            "metrics/precision(B)": [0.55, 0.62, 0.78, 0.65, 0.72, 0.85, 0.81],
            "metrics/recall(B)": [0.40, 0.48, 0.55, 0.62, 0.70, 0.78, 0.84],
            "metrics/mAP50(B)": [0.50, 0.58, 0.69, 0.66, 0.74, 0.82, 0.81],
            "metrics/mAP50-95(B)": [0.30, 0.35, 0.42, 0.44, 0.49, 0.55, 0.54],
            "train/box_loss": [1.8, 1.5, 1.2, 1.0, 0.85, 0.70, 0.60],
            "val/box_loss":   [1.9, 1.6, 1.35, 1.2, 1.15, 1.18, 1.25],
            "train/cls_loss": [1.5, 1.3, 1.0, 0.8, 0.65, 0.55, 0.45],
            "val/cls_loss":   [1.6, 1.4, 1.15, 1.1, 1.05, 1.10, 1.18],
            "train/dfl_loss": [1.4, 1.2, 1.0, 0.9, 0.80, 0.72, 0.65],
            "val/dfl_loss":   [1.5, 1.3, 1.1, 1.05, 1.12, 1.25, 1.38],
        })

    # Simulación en vivo: muestra 1 fila más por cada intervalo y reinicia al terminar
    if n_intervals is not None and len(df) > 0:
        n_rows = min(n_intervals + 1, len(df))
        df = df.iloc[:n_rows]

    return df, is_real

def check_training_alerts(df: pd.DataFrame, patience: int = 8) -> dict:
    """
    Evalúa estancamiento (Early Stopping) y divergencia (Sobreajuste).
    """
    if len(df) < 3:
        return {"level": "ok", "message": "Entrenamiento iniciando: recolectando métricas iniciales."}

    alerts = []

    # 1. Revisión de paciencia en mAP50(B)
    if "metrics/mAP50(B)" in df.columns:
        best_idx = df["metrics/mAP50(B)"].idxmax()
        best_epoch = int(df.loc[best_idx, "epoch"])
        current_epoch = int(df["epoch"].iloc[-1])
        epochs_without_improvement = current_epoch - best_epoch

        if epochs_without_improvement >= patience:
            alerts.append(
                f"Early Stopping sugerido: mAP50 lleva {epochs_without_improvement} épocas sin superar "
                f"el máximo de la época {best_epoch} (umbral: {patience})."
            )

    # 2. Revisión de divergencia (train baja, val sube en las últimas 3 épocas)
    tail = df.tail(3)
    for loss_type in ["box_loss", "cls_loss", "dfl_loss"]:
        tr_col, va_col = f"train/{loss_type}", f"val/{loss_type}"
        if tr_col in tail.columns and va_col in tail.columns:
            train_down = tail[tr_col].iloc[-1] < tail[tr_col].iloc[0]
            val_up = tail[va_col].iloc[-1] > tail[va_col].iloc[0]
            if train_down and val_up:
                alerts.append(f"Posible sobreajuste en {loss_type}: pérdida de entrenamiento baja mientras validación sube.")

    if alerts:
        return {"level": "warning", "message": " | ".join(alerts)}

    return {
        "level": "ok",
        "message": f"Entrenamiento estable — Época actual: {int(df['epoch'].iloc[-1])}."
    }