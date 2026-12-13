"""Motor de recomendación por contenido para el catálogo de Netflix.

Cada título se representa con dos bloques TF-IDF unidos: su descripción (frases de hasta 3
palabras) y sus metadatos (director, reparto principal y país, cada nombre como una sola
palabra). Separarlos evita frases sin sentido que mezclan un actor con un país. Los géneros NO entran al vector: se usan como filtros y como
referencia para evaluar las recomendaciones sin hacer trampa.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

RUTA_DATOS = Path(__file__).resolve().parent.parent / "data" / "netflix_titles.csv"
PALABRAS_VACIAS = frozenset(ENGLISH_STOP_WORDS | {"movie", "film", "story"})

# Los géneros de Netflix repiten el tipo ("TV Dramas" / "Dramas"); se unifican para filtrar.
GENERO_BASE = {
    "TV Dramas": "Dramas", "TV Comedies": "Comedies", "TV Action & Adventure": "Action & Adventure",
    "TV Horror": "Horror Movies", "TV Thrillers": "Thrillers", "TV Mysteries": "Mysteries",
    "TV Sci-Fi & Fantasy": "Sci-Fi & Fantasy", "Romantic TV Shows": "Romantic Movies",
    "Crime TV Shows": "Crime", "Kids' TV": "Children & Family Movies", "Docuseries": "Documentaries",
    "Anime Series": "Anime Features", "Stand-Up Comedy & Talk Shows": "Stand-Up Comedy",
    "Spanish-Language TV Shows": "Spanish-Language", "Korean TV Shows": "Korean",
    "British TV Shows": "British", "Teen TV Shows": "Teen", "Reality TV": "Reality TV",
    "Science & Nature TV": "Science & Nature", "Classic & Cult TV": "Classic Movies",
    "TV Shows": None, "Movies": None, "International TV Shows": None, "International Movies": None,
}
NOMBRE_GENERO = {
    "Dramas": "Drama", "Comedies": "Comedia", "Action & Adventure": "Acción y aventura",
    "Documentaries": "Documental", "Horror Movies": "Terror", "Thrillers": "Suspenso",
    "Mysteries": "Misterio", "Sci-Fi & Fantasy": "Ciencia ficción y fantasía",
    "Romantic Movies": "Romance", "Crime": "Crimen", "Children & Family Movies": "Infantil y familiar",
    "Anime Features": "Anime", "Stand-Up Comedy": "Stand-up", "Independent Movies": "Independiente",
    "Music & Musicals": "Música y musicales", "Sports Movies": "Deportes",
    "Reality TV": "Reality", "Teen": "Adolescentes", "Classic Movies": "Clásicos",
    "LGBTQ Movies": "LGBTQ", "Faith & Spirituality": "Fe y espiritualidad",
    "Science & Nature": "Ciencia y naturaleza", "Spanish-Language": "En español",
    "Korean": "Coreano", "British": "Británico", "Cult Movies": "De culto",
}


def generos_base(listed_in: str) -> list[str]:
    salida = []
    for g in str(listed_in).split(", "):
        g = g.strip()
        base = GENERO_BASE.get(g, g)
        if base and base not in salida:
            salida.append(base)
    return salida


def limpiar(texto) -> str:
    """Minúsculas, sin signos ni números, sin palabras vacías ni palabras de 1-2 letras."""
    if pd.isna(texto):
        return ""
    texto = re.sub(r"\d+", "", re.sub(r"[^\w\s]", "", str(texto).lower()))
    return " ".join(t for t in texto.split() if len(t) > 2 and t not in PALABRAS_VACIAS)


def lista_a_tokens(valor, maximo=None) -> str:
    """'Tom Hanks, Meg Ryan' -> 'tom_hanks meg_ryan' para que un nombre sea una sola palabra."""
    if pd.isna(valor):
        return ""
    partes = [p.strip() for p in str(valor).split(",") if p.strip()]
    return " ".join(re.sub(r"\W+", "_", p.lower()) for p in partes[:maximo])


def cargar_catalogo(ruta: str | Path | None = None) -> pd.DataFrame:
    """Lee el CSV local o, si no existe, el enlace de la variable NETFLIX_CSV_URL."""
    ruta = Path(ruta or RUTA_DATOS)
    fuente = ruta if ruta.exists() else os.environ.get("NETFLIX_CSV_URL")
    if not fuente:
        raise FileNotFoundError(f"No encuentro {ruta}. Ver data/LEEME.md.")
    df = pd.read_csv(fuente)
    df = df.dropna(subset=["title", "description"]).drop_duplicates("show_id").reset_index(drop=True)
    df["generos"] = df["listed_in"].map(generos_base)
    df["tipo"] = df["type"].map({"Movie": "Película", "TV Show": "Serie"})
    df["release_year"] = df["release_year"].astype(int)
    return df


@dataclass
class Recomendador:
    """Descripción (TF-IDF 1-3 palabras) + metadatos (TF-IDF de nombres), con peso ajustable.

    usar_metadatos=False reproduce el método de la versión 1 (solo descripción).
    """
    usar_metadatos: bool = True
    peso_metadatos: float = 0.7
    diversidad: float = 0.3
    df: pd.DataFrame = field(init=False, repr=False)

    @staticmethod
    def metadatos(df: pd.DataFrame) -> pd.Series:
        return (df["director"].map(lista_a_tokens)
                + " " + df["cast"].map(lambda c: lista_a_tokens(c, maximo=4))
                + " " + df["country"].map(lambda c: lista_a_tokens(c, maximo=2)))

    def entrenar(self, df: pd.DataFrame) -> "Recomendador":
        self.df = df.reset_index(drop=True)
        self.tfidf = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_df=0.8,
                                     max_features=None if self.usar_metadatos else 15000)
        bloques = [normalize(self.tfidf.fit_transform(self.df["description"].map(limpiar)))]
        if self.usar_metadatos:
            self.tfidf_meta = TfidfVectorizer(token_pattern=r"\S+", min_df=2)
            bloques.append(self.peso_metadatos
                           * normalize(self.tfidf_meta.fit_transform(self.metadatos(self.df))))
        self.vectores = normalize(sp.hstack(bloques)).tocsr()
        self._preparar_explicaciones()
        return self

    # --- explicaciones ---------------------------------------------------------------
    def _preparar_explicaciones(self):
        """Nombre legible y tipo (palabra, director, actor, país) de cada rasgo del vector."""
        palabras = list(self.tfidf.get_feature_names_out())
        self._nombres, self._clase = palabras, ["palabra"] * len(palabras)
        if not self.usar_metadatos:
            return
        legible = {}
        for columna, clase, maximo in [("director", "director", None), ("cast", "actor", 4),
                                       ("country", "país", 2)]:
            for valor in self.df[columna].dropna():
                for nombre in [x.strip() for x in str(valor).split(",") if x.strip()][:maximo]:
                    legible.setdefault(re.sub(r"\W+", "_", nombre.lower()), (nombre, clase))
        for token in self.tfidf_meta.get_feature_names_out():
            nombre, clase = legible.get(token, (token.replace("_", " ").title(), "actor"))
            self._nombres.append(nombre)
            self._clase.append(clase)

    def explicar(self, i: int, j: int, maximo: int = 4) -> str:
        """Qué tienen en común dos títulos, según lo que más pesó en su similitud."""
        aporte = self.vectores[i].multiply(self.vectores[j]).tocoo()
        orden = np.argsort(-aporte.data)
        grupos = {"actor": [], "director": [], "país": [], "palabra": []}
        vistas = set()
        for k in orden:
            rasgo = int(aporte.col[k])
            clase, nombre = self._clase[rasgo], self._nombres[rasgo]
            if clase == "palabra":
                partes = set(nombre.split())
                if partes <= vistas:  # "drug" ya está dentro de "drug cartel"
                    continue
                vistas |= partes
            if nombre not in grupos[clase] and len(grupos[clase]) < maximo:
                grupos[clase].append(nombre)
        etiquetas = [("actor", "Reparto"), ("director", "Dirección"), ("país", "País"),
                     ("palabra", "Temas")]
        return " · ".join(f"{t}: {', '.join(grupos[c])}" for c, t in etiquetas if grupos[c])

    # --- consultas -----------------------------------------------------------------
    def _vector_texto(self, texto: str):
        """Una búsqueda libre solo se compara con el bloque de descripción."""
        v = normalize(self.tfidf.transform([limpiar(texto)]))
        if self.usar_metadatos:
            v = sp.hstack([v, sp.csr_matrix((1, len(self.tfidf_meta.vocabulary_)))])
        return v.tocsr()

    def _mascara(self, tipo=None, generos=None, anio_min=None, anio_max=None):
        m = np.ones(len(self.df), dtype=bool)
        if tipo in ("Película", "Serie"):
            m &= (self.df["tipo"] == tipo).to_numpy()
        if generos:
            pedidos = set(generos)
            m &= self.df["generos"].map(lambda gs: bool(pedidos & set(gs))).to_numpy()
        if anio_min:
            m &= (self.df["release_year"] >= anio_min).to_numpy()
        if anio_max:
            m &= (self.df["release_year"] <= anio_max).to_numpy()
        return m

    def _top(self, puntajes, mascara, n, excluir=None, diversidad=None):
        diversidad = self.diversidad if diversidad is None else diversidad
        puntajes = np.where(mascara, puntajes, -np.inf)
        if excluir is not None:
            puntajes[excluir] = -np.inf
        candidatos = [i for i in np.argsort(-puntajes)[:max(n * 5, 40)]
                      if np.isfinite(puntajes[i]) and puntajes[i] > 0]
        orden = self._diversificar(candidatos, puntajes, n, diversidad) if diversidad > 0 else candidatos[:n]
        res = self.df.iloc[orden].copy()
        res["similitud"] = puntajes[orden]
        return res

    def _diversificar(self, candidatos, puntajes, n, diversidad):
        """Maximal Marginal Relevance: en cada paso elige el candidato que mejor equilibra
        parecido con la consulta y diferencia con lo ya elegido. Evita, por ejemplo, cinco
        temporadas del mismo programa."""
        if not candidatos:
            return []
        entre = (self.vectores[candidatos] @ self.vectores[candidatos].T).toarray()
        relevancia = puntajes[candidatos] / puntajes[candidatos[0]]
        elegidos = [0]
        while len(elegidos) < min(n, len(candidatos)):
            resto = [c for c in range(len(candidatos)) if c not in elegidos]
            redundancia = entre[np.ix_(resto, elegidos)].max(axis=1)
            valor = (1 - diversidad) * relevancia[resto] - diversidad * redundancia
            elegidos.append(resto[int(np.argmax(valor))])
        return [candidatos[c] for c in elegidos]

    def buscar(self, texto: str, n: int = 8, minimo: float = 0.05, diversidad=None,
               **filtros) -> pd.DataFrame:
        """Títulos cuya descripción y metadatos se parecen a un texto libre (en inglés)."""
        if not limpiar(texto):
            return self.df.iloc[0:0].assign(similitud=[])
        puntajes = (self.vectores @ self._vector_texto(texto).T).toarray().ravel()
        res = self._top(puntajes, self._mascara(**filtros), n, diversidad=diversidad)
        res = res[res["similitud"] >= minimo]
        res["coincidencias"] = res["description"].map(lambda d: coincidencias(texto, d))
        return res

    def similares(self, titulo: str, n: int = 8, diversidad=None, **filtros) -> pd.DataFrame:
        """Títulos más parecidos a uno del catálogo."""
        idx = self.indice(titulo)
        puntajes = (self.vectores @ self.vectores[idx].T).toarray().ravel()
        res = self._top(puntajes, self._mascara(**filtros), n, excluir=idx, diversidad=diversidad)
        base = set(self.df.at[idx, "generos"])
        res["en_comun"] = res["generos"].map(lambda gs: [g for g in gs if g in base])
        res["porque"] = [self.explicar(idx, i) for i in res.index]
        return res

    def por_perfil(self, me_gustan: list[str], no_me_gustan: list[str] | None = None,
                   n: int = 8, peso_negativo: float = 0.25, diversidad=None,
                   **filtros) -> pd.DataFrame:
        """Recomienda a partir de varios títulos.

        Cada candidato se puntúa por su parecido con el título elegido más cercano (70 %) y con
        todos en promedio (30 %). Así, gustos variados no se diluyen en un promedio sin sentido.
        Los títulos que no gustaron restan según su parecido con el candidato.
        """
        if not me_gustan:
            raise ValueError("Elige al menos un título que te haya gustado.")
        positivos = [self.indice(t) for t in me_gustan]
        negativos = [self.indice(t) for t in (no_me_gustan or [])]
        sims = (self.vectores[positivos] @ self.vectores.T).toarray()
        puntajes = 0.7 * sims.max(axis=0) + 0.3 * sims.mean(axis=0)
        if negativos:
            puntajes -= peso_negativo * (self.vectores[negativos] @ self.vectores.T).toarray().max(axis=0)
        res = self._top(puntajes, self._mascara(**filtros), n, excluir=positivos + negativos,
                        diversidad=diversidad)
        elegidos = [set(self.df.at[i, "generos"]) for i in positivos]
        res["en_comun"] = res["generos"].map(
            lambda gs: [g for g in gs if any(g in e for e in elegidos)])
        cercano = {i: positivos[int(np.argmax(sims[:, i]))] for i in res.index}
        res["parecido_a"] = [self.df.at[cercano[i], "title"] for i in res.index]
        res["porque"] = [self.explicar(cercano[i], i) for i in res.index]
        return res

    def indice(self, titulo: str) -> int:
        exacto = self.df.index[self.df["title"].str.lower() == titulo.strip().lower()]
        if len(exacto):
            return int(exacto[0])
        parcial = self.df.index[self.df["title"].str.lower().str.contains(re.escape(titulo.strip().lower()))]
        if len(parcial):
            return int(parcial[0])
        raise KeyError(f"No encuentro '{titulo}' en el catálogo.")

    def vecinos(self, k: int = 10, bloque: int = 1000) -> np.ndarray:
        """k vecinos más cercanos de cada título (para evaluar), calculado por bloques."""
        salida = np.zeros((len(self.df), k), dtype=int)
        for ini in range(0, len(self.df), bloque):
            sims = (self.vectores[ini:ini + bloque] @ self.vectores.T).toarray()
            sims[np.arange(sims.shape[0]), np.arange(ini, ini + sims.shape[0])] = -1
            salida[ini:ini + bloque] = np.argpartition(-sims, k, axis=1)[:, :k]
        return salida

def coincidencias(consulta: str, descripcion: str) -> list[str]:
    """Palabras de la consulta que aparecen literalmente en la descripción."""
    return sorted(set(limpiar(consulta).split()) & set(limpiar(descripcion).split()))
