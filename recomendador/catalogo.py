"""Gráficas del catálogo para la pestaña de análisis."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .motor import NOMBRE_GENERO

# Colores de Movie Sensei (tema oscuro)
MORADO, NARANJA = "#9775f5", "#e5782f"
FONDO = "#252833"
TEXTO, TEXTO_2, REJILLA = "#eef0f6", "#a7abbd", "#3a3f52"

plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10.5, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 24, "axes.edgecolor": REJILLA,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": REJILLA, "xtick.color": TEXTO_2, "ytick.color": TEXTO_2,
    "axes.labelcolor": TEXTO_2, "legend.frameon": False, "text.color": TEXTO,
    "figure.facecolor": FONDO, "axes.facecolor": FONDO, "savefig.facecolor": FONDO,
    "axes.titlecolor": TEXTO,
})


def _subtitulo(ax, texto):
    ax.text(0, 1.02, texto, transform=ax.transAxes, color=TEXTO_2, fontsize=9.5, va="bottom")


def resumen(df: pd.DataFrame) -> dict:
    paises = df["country"].dropna().str.split(", ").explode().str.strip()
    return {
        "titulos": len(df),
        "peliculas": int((df["tipo"] == "Película").sum()),
        "series": int((df["tipo"] == "Serie").sum()),
        "paises": paises.nunique(),
        "desde": int(df["release_year"].min()),
    }


def agregados_por_anio(df: pd.DataFrame):
    agregado = pd.to_datetime(df["date_added"].str.strip(), format="%B %d, %Y", errors="coerce")
    tabla = (df.assign(anio=agregado.dt.year).dropna(subset=["anio"])
             .groupby(["anio", "tipo"]).size().unstack(fill_value=0))
    tabla = tabla.loc[tabla.index >= 2015]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for tipo, color in [("Película", MORADO), ("Serie", NARANJA)]:
        ax.plot(tabla.index, tabla[tipo], color=color, lw=2, marker="o", ms=5)
        ax.text(tabla.index[-1] + 0.15, tabla[tipo].iloc[-1], f"{tipo}s", color=TEXTO,
                va="center", fontsize=10)
    ax.set_xticks(tabla.index, [str(int(a)) + ("*" if a == 2021 else "") for a in tabla.index])
    ax.set_xlim(tabla.index[0] - 0.3, tabla.index[-1] + 1.1)
    ax.set_ylabel("Títulos agregados")
    ax.set_title("Títulos agregados a Netflix por año")
    _subtitulo(ax, "* 2021 llega solo hasta septiembre")
    fig.tight_layout()
    return fig


def _barras(serie: pd.Series, titulo: str, subtitulo: str):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    serie = serie.sort_values()
    barras = ax.barh(serie.index, serie.values, color=MORADO, height=0.6)
    for b, v in zip(barras, serie.values):
        ax.text(v + serie.max() * 0.01, b.get_y() + b.get_height() / 2, f"{v:,}".replace(",", "."),
                va="center", fontsize=9.5, color=TEXTO)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, serie.max() * 1.12)
    ax.set_title(titulo)
    _subtitulo(ax, subtitulo)
    fig.tight_layout()
    return fig


def generos(df: pd.DataFrame, n: int = 10):
    conteo = df["generos"].explode().dropna().map(lambda g: NOMBRE_GENERO.get(g, g)).value_counts()
    return _barras(conteo.head(n), "Géneros más frecuentes",
                   "Un título puede tener varios géneros; películas y series juntas")


def paises(df: pd.DataFrame, n: int = 10):
    conteo = df["country"].dropna().str.split(", ").explode().str.strip().value_counts()
    return _barras(conteo.head(n), "Países con más títulos",
                   "Un título puede tener varios países de producción")
