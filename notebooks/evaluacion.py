# %% [markdown]
# # ¿Recomienda mejor la versión 2?
#
# El catálogo no trae calificaciones de usuarios, así que no se puede medir si a alguien "le
# gustó" una recomendación. Uso una **medida indirecta** que cualquiera puede verificar:
#
# > Para cada título, tomo sus 10 recomendaciones más cercanas y mido qué parte **comparte al
# > menos un género** con él.
#
# Para que la comparación sea justa, **ningún modelo ve los géneros**: solo la descripción y,
# en la versión 2, el director, el reparto y el país. Los géneros se usan únicamente para
# calificar.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from recomendador import motor

IMG = Path.cwd().parent / "docs" / "img"
IMG.mkdir(parents=True, exist_ok=True)
df = motor.cargar_catalogo()
print(f"{len(df):,} títulos: {df.tipo.value_counts().to_dict()}")
G = df["generos"].map(set).tolist()


def calificar(vecinos):
    """Proporción de vecinos con al menos un género en común, y Jaccard promedio de géneros."""
    comparte = np.mean([np.mean([bool(G[i] & G[j]) for j in fila]) for i, fila in enumerate(vecinos)])
    jaccard = np.mean([np.mean([len(G[i] & G[j]) / len(G[i] | G[j]) if G[i] | G[j] else 0
                                for j in fila]) for i, fila in enumerate(vecinos)])
    return comparte, jaccard


def vecinos_densos(M, k=10):
    S = M @ M.T
    np.fill_diagonal(S, -1)
    return np.argpartition(-S, k, axis=1)[:, :k]

# %% [markdown]
# ## Las variantes

# %%
resultados = {}
rng = np.random.default_rng(0)
resultados["Al azar"] = calificar(rng.integers(0, len(df), (len(df), 10)))

v1 = motor.Recomendador(usar_metadatos=False).entrenar(df)
resultados["Versión 1: solo descripción"] = calificar(v1.vecinos())

lsa = normalize(TruncatedSVD(300, random_state=42).fit_transform(v1.vectores)).astype(np.float32)
resultados["Descripción + LSA (descartada)"] = calificar(vecinos_densos(lsa))

# Primer intento: pegar director, reparto y país al final de la descripción, en un solo texto.
pegado = df["description"].map(motor.limpiar) + " " + motor.Recomendador.metadatos(df)
v2_pegado = motor.Recomendador(usar_metadatos=False)
v2_pegado.df = df
v2_pegado.tfidf = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_df=0.8)
v2_pegado.vectores = normalize(v2_pegado.tfidf.fit_transform(pegado)).tocsr()
v2_pegado._preparar_explicaciones()
resultados["Metadatos pegados al texto (descartada)"] = calificar(v2_pegado.vecinos())

# Versión final: descripción y metadatos como dos bloques separados (metadatos con peso 0,7).
v2 = motor.Recomendador().entrenar(df)
resultados["Versión 2: + director, reparto y país"] = calificar(v2.vecinos())

tabla = pd.DataFrame(resultados, index=["Comparten género", "Jaccard de géneros"]).T
tabla.style.format("{:.1%}")

# %% [markdown]
# - La versión 1 (el método original de la app, TF-IDF sobre la descripción) ya es claramente
#   mejor que el azar.
# - Probé reducir dimensiones con **LSA** para captar sinónimos: **no mejoró**, así que la descarté.
# - Agregar **director, reparto y país** sí mejora: actores y directores tienden a repetir
#   géneros, y el país separa, por ejemplo, telenovelas de series coreanas.
# - El primer intento **pegaba los metadatos al texto**. La medida subía, pero al revisar ejemplos
#   aparecieron frases sin sentido como `dean_norris united_states` (un actor de *Breaking Bad*
#   pegado al país), que el modelo trataba como una pista. Separar descripción y metadatos en
#   **dos bloques** deja la medida prácticamente igual y corrige los ejemplos: *Breaking Bad*
#   pasa a recomendar *El Camino: A Breaking Bad Movie*. Una métrica indirecta sirve para
#   comparar, no para optimizar a ciegas.

# %%
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "axes.axisbelow": True, "grid.color": "#e6e6e6", "axes.edgecolor": "#e6e6e6",
                     "xtick.color": "#666666", "ytick.color": "#666666", "font.size": 10.5,
                     "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.titlepad": 24, "savefig.dpi": 200, "savefig.bbox": "tight"})
orden = ["Al azar", "Versión 1: solo descripción", "Descripción + LSA (descartada)",
         "Metadatos pegados al texto (descartada)", "Versión 2: + director, reparto y país"]
valores = tabla.loc[orden, "Comparten género"]
colores = ["#b8b8b8", "#257de0", "#b8b8b8", "#b8b8b8", "#f47230"]
fig, ax = plt.subplots(figsize=(8.5, 4.2))
barras = ax.barh(orden[::-1], valores[::-1], color=colores[::-1], height=0.55)
for b, v in zip(barras, valores[::-1]):
    ax.text(v + 0.008, b.get_y() + b.get_height() / 2, f"{v:.1%}", va="center", fontsize=10)
ax.set_xlim(0, 0.7)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.grid(axis="y", visible=False)
ax.set_title("Recomendaciones que comparten género con el título original")
ax.text(0, 1.02, "Promedio sobre los 8.807 títulos, 10 recomendaciones cada uno. Ningún modelo ve los géneros.",
        transform=ax.transAxes, color="#666666", fontsize=9.5, va="bottom")
fig.savefig(IMG / "evaluacion.png")
plt.show()

# %% [markdown]
# ## Más variedad sin perder parecido
#
# Con *The Great British Baking Show*, las recomendaciones más parecidas son otras temporadas del
# mismo programa. La app reordena con **Maximal Marginal Relevance**: en cada paso elige el
# título que mejor equilibra parecido con la consulta y diferencia con lo ya elegido. Mido el
# efecto en 800 títulos al azar.

# %%
muestra = np.random.default_rng(1).choice(len(df), 800, replace=False)
todos = np.ones(len(df), dtype=bool)
filas = []
for d in [0.0, 0.2, 0.3, 0.5]:
    comparte, casi = [], []
    for i in muestra:
        puntajes = (v2.vectores @ v2.vectores[i].T).toarray().ravel()
        idx = v2._top(puntajes, todos, 10, excluir=i, diversidad=d).index.to_numpy()
        comparte.append(np.mean([bool(G[i] & G[j]) for j in idx]))
        S = (v2.vectores[idx] @ v2.vectores[idx].T).toarray()
        casi.append((S[np.triu_indices(len(idx), 1)] > 0.4).sum())
    filas.append({"Diversidad": d, "Comparten género": np.mean(comparte),
                  "Pares casi repetidos por lista": np.mean(casi)})
pd.DataFrame(filas).set_index("Diversidad").round(3)

# %% [markdown]
# Con diversidad **0,3**, la proporción que comparte género no cambia y los pares de
# recomendaciones casi repetidas bajan casi a la mitad. Es el valor por defecto de la app
# (casilla "Más variedad").
#
# ## Ejemplos

# %%
for titulo in ["Narcos", "Breaking Bad", "Stranger Things", "The Great British Baking Show"]:
    print(f"\n{titulo}")
    for nombre, modelo in [("  v1", v1), ("  pegado", v2_pegado), ("  v2", v2)]:
        recs = modelo.similares(titulo, n=5, diversidad=0)["title"].tolist()
        print(f"{nombre}: {', '.join(recs)}")

# %% [markdown]
# ## Perfil de gustos
#
# La pestaña "Tu perfil" recibe varios títulos. Promediarlos diluye gustos variados, así que
# cada candidato se puntúa por su parecido con el título elegido **más cercano** (70 %) y con
# todos en **promedio** (30 %).

# %%
res = v2.por_perfil(["Narcos", "Breaking Bad", "Ozark"], n=8)
res[["title", "parecido_a", "porque"]]

# %% [markdown]
# La versión 2 no gana en cada caso: con *Stranger Things* ninguna variante acierta, porque
# la descripción es corta y genérica. Con *Ozark*, la palabra "Chicago" pesa más de la cuenta. Por eso la medida importa más que los ejemplos sueltos,
# y los ejemplos importan para detectar cuándo la medida engaña.
#
# ## Límites
#
# - Compartir género es una **aproximación**: dos títulos del mismo género pueden no parecerse,
#   y una buena recomendación puede cruzar géneros.
# - El modelo compara **palabras**, no significado: "spy" no encuentra "espionage" si la
#   descripción no comparte otras palabras. El siguiente paso natural son los **embeddings
#   semánticos multilingües**, que además permitirían buscar en español.
# - El catálogo llega hasta 2021.
