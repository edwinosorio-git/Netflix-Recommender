"""Pósters, calificaciones y sinopsis en español (opcional).

Dos fuentes, según la llave que se configure como variable de entorno (nunca en el código):

- TMDB_API_KEY: The Movie Database. Pósters de mejor calidad, títulos y sinopsis en español.
  Acepta la "API Key" (v3) o el "API Read Access Token" (v4).
- OMDB_API_KEY: OMDb. Pósters y calificaciones de IMDb y Rotten Tomatoes.

Si están las dos, se usa TMDB. Sin ninguna, la app funciona igual, sin imágenes.
Las consultas se hacen en paralelo y se guardan en memoria para no repetirlas.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import requests

OMDB_URL = "https://www.omdbapi.com/"
TMDB_URL = "https://api.themoviedb.org/3"
TMDB_IMAGEN = "https://image.tmdb.org/t/p/w342"


def fuente() -> str | None:
    if os.environ.get("TMDB_API_KEY"):
        return "tmdb"
    if os.environ.get("OMDB_API_KEY"):
        return "omdb"
    return None


def llave() -> str | None:  # se conserva por compatibilidad
    return os.environ.get("TMDB_API_KEY") or os.environ.get("OMDB_API_KEY") or None


def _sin_vacios(v):
    return None if v in (None, "", "N/A") else v


# --- TMDB -------------------------------------------------------------------------------
def _tmdb_get(ruta: str, params: dict) -> dict:
    clave = os.environ["TMDB_API_KEY"]
    headers = {"accept": "application/json"}
    if clave.startswith("eyJ"):  # token de lectura v4
        headers["Authorization"] = f"Bearer {clave}"
    else:
        params = {**params, "api_key": clave}
    return requests.get(f"{TMDB_URL}{ruta}", params=params, headers=headers, timeout=4).json()


def _tmdb(titulo: str, anio: int | None, tipo: str | None) -> dict:
    es_serie = tipo == "Serie"
    ruta = "/search/tv" if es_serie else "/search/movie"
    base = {"query": titulo, "language": "es-ES", "include_adult": "false"}
    intentos = [base]
    if anio:  # en series, Netflix anota el año de la última temporada: se prueba con y sin año
        intentos.insert(0, {**base, ("first_air_date_year" if es_serie else "year"): anio})
    for params in intentos:
        resultados = _tmdb_get(ruta, params).get("results") or []
        if resultados:
            r = resultados[0]
            poster = r.get("poster_path")
            nota = r.get("vote_average")
            return {"poster": f"{TMDB_IMAGEN}{poster}" if poster else None,
                    "titulo_es": _sin_vacios(r.get("name") if es_serie else r.get("title")),
                    "sinopsis_es": _sin_vacios(r.get("overview")),
                    "tmdb": f"{nota:.1f}" if nota else None}
    return {}


# --- OMDb -------------------------------------------------------------------------------
def _omdb(titulo: str, anio: int | None, tipo: str | None) -> dict:
    params = {"t": titulo, "apikey": os.environ["OMDB_API_KEY"]}
    if anio:
        params["y"] = anio
    if tipo:
        params["type"] = "series" if tipo == "Serie" else "movie"
    r = requests.get(OMDB_URL, params=params, timeout=4).json()
    if r.get("Response") != "True":
        return {}
    rotten = next((x["Value"] for x in r.get("Ratings", []) if x.get("Source") == "Rotten Tomatoes"), None)
    return {"poster": _sin_vacios(r.get("Poster")), "imdb": _sin_vacios(r.get("imdbRating")),
            "metascore": _sin_vacios(r.get("Metascore")), "rotten": rotten}


@lru_cache(maxsize=4096)
def info(titulo: str, anio: int | None = None, tipo: str | None = None) -> dict:
    """Datos del título según la fuente configurada, o {} si no hay llave o falla la consulta."""
    origen = fuente()
    if not origen:
        return {}
    try:
        return (_tmdb if origen == "tmdb" else _omdb)(titulo, anio, tipo)
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return {}


def info_varios(titulos: list[tuple[str, int, str]]) -> list[dict]:
    """Consulta varios títulos a la vez (máximo 8 en paralelo)."""
    if not fuente() or not titulos:
        return [{} for _ in titulos]
    with ThreadPoolExecutor(max_workers=8) as ex:
        return list(ex.map(lambda t: info(*t), titulos))
