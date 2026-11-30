"""Общее оформление карт и графиков; расчёты модели сюда не входят."""

from pathlib import Path

import matplotlib.pyplot as plt

from .chart_style import (AMBER, BACKGROUND, BLUE, BORDER, GREEN, MUTED, PANEL, PURPLE,
                          RED, SELECTED, SURFACE, TEXT)


def save_figure(fig, path: Path, *, dpi: int = 180, tight: bool = True) -> None:
    """Сохранить рисунок и закрыть его даже при ошибке записи."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight" if tight else None, pad_inches=0.18,
                    facecolor=BACKGROUND, edgecolor=BACKGROUND, transparent=False)
    finally:
        plt.close(fig)
