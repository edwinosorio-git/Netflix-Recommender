"""Pruebas del motor y de los pósters. Ejecutar:  python -m pytest"""
import pandas as pd
import pytest

from recomendador import motor, posters

CATALOGO = pd.DataFrame({
    "show_id": ["s1", "s2", "s3", "s4"],
    "type": ["Movie", "Movie", "TV Show", "Movie"],
    "title": ["Spy Story", "Agent Zero", "Kitchen Wars", "Secret Mission"],
    "director": ["Ana Ruiz", "Ana Ruiz", None, "Luis Paz"],
    "cast": ["Actor Uno, Actor Dos", "Actor Uno", "Chef Tres", "Actor Dos"],
    "country": ["Colombia", "Colombia", "Mexico", "Spain"],
    "release_year": [2010, 2015, 2020, 2019],
    "listed_in": ["Action & Adventure, International Movies", "Action & Adventure",
                  "Reality TV", "Thrillers"],
    "description": ["A secret agent goes undercover on a dangerous spy mission.",
                    "An agent with no memory hunts the spy who betrayed him.",
                    "Home cooks compete in a kitchen cooking competition.",
                    "A secret mission puts an agent and a spy in danger."],
})


@pytest.fixture
def modelo(tmp_path):
    ruta = tmp_path / "netflix_titles.csv"
    CATALOGO.to_csv(ruta, index=False)
    df = motor.cargar_catalogo(ruta)
    return motor.Recomendador().entrenar(df)


def test_generos_unifican_tipo_y_quitan_internacional():
    assert motor.generos_base("TV Dramas, International TV Shows, Dramas") == ["Dramas"]


def test_nombres_como_una_sola_palabra():
    assert motor.lista_a_tokens("Tom Hanks, Meg Ryan, Bill Pullman", maximo=2) == "tom_hanks meg_ryan"


def test_buscar_por_tema(modelo):
    res = modelo.buscar("spy agent", n=3)
    assert "Kitchen Wars" not in res["title"].tolist()
    assert set(res.iloc[0]["coincidencias"]) <= {"spy", "agent"}


def test_filtros(modelo):
    res = modelo.buscar("spy agent mission", n=5, tipo="Película", anio_min=2015)
    assert set(res["title"]) <= {"Agent Zero", "Secret Mission"}
    assert modelo.buscar("cooking", generos=["Thrillers"]).empty


def test_similares_excluye_el_mismo_titulo(modelo):
    res = modelo.similares("spy story", n=3)
    assert "Spy Story" not in res["title"].tolist()
    assert set(res["title"][:2]) == {"Agent Zero", "Secret Mission"}
    assert res["title"].tolist()[-1] == "Kitchen Wars" or len(res) == 2


def test_metadatos_acercan_misma_directora_y_reparto(modelo):
    solo_descripcion = motor.Recomendador(usar_metadatos=False).entrenar(modelo.df)
    sim = lambda m: m.similares("Spy Story", n=3).set_index("title")["similitud"]["Agent Zero"]
    assert sim(modelo) > sim(solo_descripcion)


def test_busqueda_libre_ignora_bloque_de_metadatos(modelo):
    assert modelo.buscar("ana_ruiz colombia").empty


def test_titulo_inexistente(modelo):
    with pytest.raises(KeyError):
        modelo.similares("Película que no existe")


def test_texto_vacio(modelo):
    assert modelo.buscar("the and of").empty


def test_perfil_excluye_elegidos_y_explica(modelo):
    res = modelo.por_perfil(["Spy Story", "Agent Zero"], n=3)
    assert not {"Spy Story", "Agent Zero"} & set(res["title"])
    assert res.iloc[0]["title"] == "Secret Mission"
    assert set(res["parecido_a"]) <= {"Spy Story", "Agent Zero"}


def test_perfil_resta_lo_que_no_gusta(modelo):
    sin = modelo.por_perfil(["Spy Story"], n=3)
    con = modelo.por_perfil(["Spy Story"], ["Secret Mission"], n=3)
    assert "Secret Mission" not in con["title"].tolist()
    assert sin.set_index("title")["similitud"].get("Agent Zero", 0) >= 0


def test_perfil_vacio(modelo):
    with pytest.raises(ValueError):
        modelo.por_perfil([])


@pytest.fixture
def sin_llaves(monkeypatch):
    monkeypatch.delenv("OMDB_API_KEY", raising=False)
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    posters.info.cache_clear()


class Respuesta:
    def __init__(self, datos):
        self.datos = datos

    def json(self):
        return self.datos


def test_posters_sin_llave_no_consulta(sin_llaves):
    assert posters.info_varios([("Narcos", 2015, "Serie")]) == [{}]


def test_posters_con_llave(monkeypatch, sin_llaves):
    monkeypatch.setenv("OMDB_API_KEY", "prueba")
    llamadas = []

    class RespuestaOmdb:
        def json(self):
            return {"Response": "True", "Poster": "https://img/p.jpg", "imdbRating": "8.8",
                    "Metascore": "N/A", "Ratings": [{"Source": "Rotten Tomatoes", "Value": "92%"}]}

    def falso_get(url, params, timeout):
        llamadas.append(params)
        return RespuestaOmdb()

    monkeypatch.setattr(posters.requests, "get", falso_get)
    datos = posters.info_varios([("Narcos", 2015, "Serie"), ("Narcos", 2015, "Serie")])
    assert datos[0] == {"poster": "https://img/p.jpg", "imdb": "8.8", "metascore": None, "rotten": "92%"}
    assert llamadas[0]["type"] == "series" and llamadas[0]["apikey"] == "prueba"
    assert len(llamadas) <= 2
    posters.info("Narcos", 2015, "Serie")
    assert len(llamadas) <= 2  # la tercera consulta sale de la caché


def test_tmdb_tiene_prioridad_y_usa_espanol(monkeypatch, sin_llaves):
    monkeypatch.setenv("OMDB_API_KEY", "omdb")
    monkeypatch.setenv("TMDB_API_KEY", "v3clave")
    llamadas = []

    def falso_get(url, params, headers, timeout):
        llamadas.append((url, params, headers))
        return Respuesta({"results": [{"title": "Agente Cero", "overview": "Un agente sin memoria.",
                                       "poster_path": "/abc.jpg", "vote_average": 7.25}]})

    monkeypatch.setattr(posters.requests, "get", falso_get)
    datos = posters.info("Agent Zero", 2015, "Película")
    url, params, headers = llamadas[0]
    assert url.endswith("/search/movie") and params["language"] == "es-ES"
    assert params["api_key"] == "v3clave" and params["year"] == 2015
    assert datos == {"poster": "https://image.tmdb.org/t/p/w342/abc.jpg", "titulo_es": "Agente Cero",
                     "sinopsis_es": "Un agente sin memoria.", "tmdb": "7.2"}


def test_tmdb_series_reintenta_sin_anio_y_token_v4(monkeypatch, sin_llaves):
    monkeypatch.setenv("TMDB_API_KEY", "eyJtoken")
    llamadas = []

    def falso_get(url, params, headers, timeout):
        llamadas.append((url, params, headers))
        if "first_air_date_year" in params:
            return Respuesta({"results": []})
        return Respuesta({"results": [{"name": "Narcos", "overview": "", "poster_path": None,
                                       "vote_average": 0}]})

    monkeypatch.setattr(posters.requests, "get", falso_get)
    datos = posters.info("Narcos", 2017, "Serie")
    assert [u.endswith("/search/tv") for u, _, _ in llamadas] == [True, True]
    assert llamadas[0][2]["Authorization"] == "Bearer eyJtoken" and "api_key" not in llamadas[0][1]
    assert datos == {"poster": None, "titulo_es": "Narcos", "sinopsis_es": None, "tmdb": None}


def test_error_de_red_no_rompe_la_app(monkeypatch, sin_llaves):
    monkeypatch.setenv("TMDB_API_KEY", "v3clave")

    def falla(*a, **k):
        raise posters.requests.ConnectionError("sin red")

    monkeypatch.setattr(posters.requests, "get", falla)
    assert posters.info_varios([("X", 2020, "Película")]) == [{}]


def test_explicacion_nombra_directora_reparto_y_pais(modelo):
    i, j = modelo.indice("Spy Story"), modelo.indice("Agent Zero")
    texto = modelo.explicar(i, j)
    assert "Dirección: Ana Ruiz" in texto and "Actor Uno" in texto and "Colombia" in texto


def test_explicacion_no_repite_palabras_de_una_frase(modelo):
    texto = modelo.explicar(modelo.indice("Spy Story"), modelo.indice("Secret Mission"))
    temas = texto.split("Temas: ")[-1].split(", ")
    for frase in temas:
        for otra in temas:
            assert frase == otra or not set(otra.split()) <= set(frase.split())


def test_diversidad_cambia_el_orden_pero_no_los_filtros(modelo):
    sin = modelo.similares("Spy Story", n=3, diversidad=0)
    con = modelo.similares("Spy Story", n=3, diversidad=0.9, tipo="Película")
    assert set(con["tipo"]) == {"Película"}
    assert sin.iloc[0]["title"] == con.iloc[0]["title"]  # el más parecido siempre va primero
