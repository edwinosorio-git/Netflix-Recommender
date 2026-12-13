"""Recomendador de películas y series de Netflix (Gradio).

Ejecutar:  python app.py
Variables opcionales: TMDB_API_KEY u OMDB_API_KEY (pósters, calificaciones y, con TMDB,
sinopsis en español), NETFLIX_CSV_URL (si el CSV no está en data/).
"""
from html import escape

import gradio as gr

from recomendador import motor, posters
from recomendador.motor import NOMBRE_GENERO

catalogo = motor.cargar_catalogo()
modelo = motor.Recomendador().entrenar(catalogo)

GENEROS = sorted({g for gs in catalogo["generos"] for g in gs},
                 key=lambda g: NOMBRE_GENERO.get(g, g))
OPCIONES_GENERO = [(NOMBRE_GENERO.get(g, g), g) for g in GENEROS]
TITULOS = sorted(catalogo["title"].unique(), key=str.lower)
ANIO_MIN, ANIO_MAX = int(catalogo["release_year"].min()), int(catalogo["release_year"].max())
TIPOS = ["Todo", "Película", "Serie"]

CSS = """
.tarjetas {display:grid; grid-template-columns:repeat(auto-fill,minmax(220px,1fr)); gap:16px;}
.tarjeta {border:1px solid var(--border-color-primary); border-radius:10px; overflow:hidden;
          background:var(--background-fill-primary); display:flex; flex-direction:column;}
.tarjeta img {width:100%; aspect-ratio:2/3; object-fit:cover; background:var(--background-fill-secondary);}
.tarjeta .cuerpo {padding:12px 14px; display:flex; flex-direction:column; gap:6px;}
.tarjeta h3 {margin:0; font-size:1.05rem; line-height:1.25;}
.tarjeta .meta {color:var(--body-text-color-subdued); font-size:.85rem;}
.tarjeta p {margin:0; font-size:.9rem;}
.etiqueta {display:inline-block; font-size:.75rem; padding:2px 8px; border-radius:99px;
           border:1px solid var(--border-color-primary); margin:2px 4px 0 0;}
.porque {font-size:.82rem; color:var(--body-text-color-subdued);}
.vacio {padding:24px; border:1px dashed var(--border-color-primary); border-radius:10px;}
"""


def filtros(tipo, generos, anio_min, anio_max):
    return {"tipo": None if tipo == "Todo" else tipo, "generos": generos or None,
            "anio_min": int(anio_min), "anio_max": int(anio_max)}


def tarjetas(res, columna_razon):
    if res.empty:
        return ("<div class='vacio'>No encontré títulos con esos criterios. Prueba con otras "
                "palabras o quita algún filtro.</div>")
    datos = posters.info_varios(list(zip(res["title"], res["release_year"], res["tipo"])))
    html = ["<div class='tarjetas'>"]
    for (_, fila), extra in zip(res.iterrows(), datos):
        poster = (f"<img src='{escape(extra['poster'])}' alt='Póster de {escape(fila['title'])}'>"
                  if extra.get("poster") else "")
        notas = " · ".join(x for x in [
            f"TMDB {extra['tmdb']}" if extra.get("tmdb") else "",
            f"IMDb {extra['imdb']}" if extra.get("imdb") else "",
            f"Rotten {extra['rotten']}" if extra.get("rotten") else ""] if x)
        sinopsis = extra.get("sinopsis_es") or fila["description"]
        titulo_es = extra.get("titulo_es")
        subtitulo = (f"<div class='meta'>{escape(titulo_es)}</div>"
                     if titulo_es and titulo_es.lower() != fila["title"].lower() else "")
        generos = "".join(f"<span class='etiqueta'>{escape(NOMBRE_GENERO.get(g, g))}</span>"
                          for g in fila["generos"])
        if columna_razon == "parecido_a":
            porque = f"<div class='porque'>Porque te gustó: {escape(fila['parecido_a'])}</div>"
        else:
            razon = fila.get(columna_razon) or []
            if columna_razon == "en_comun":
                razon = [NOMBRE_GENERO.get(g, g) for g in razon]
            etiqueta = "Coincide con" if columna_razon == "coincidencias" else "En común"
            porque = (f"<div class='porque'>{etiqueta}: {escape(', '.join(razon))}</div>"
                      if razon else "")
        pais = fila["country"] if isinstance(fila["country"], str) else "País sin dato"
        html.append(f"""
        <div class='tarjeta'>{poster}
          <div class='cuerpo'>
            <h3>{escape(fila['title'])}</h3>{subtitulo}
            <div class='meta'>{fila['tipo']} · {fila['release_year']} · {escape(pais.split(',')[0])}
              {'· ' + notas if notas else ''}</div>
            <div>{generos}</div>
            <p>{escape(sinopsis)}</p>
            {porque}
          </div>
        </div>""")
    html.append("</div>")
    return "".join(html)


def por_tema(texto, tipo, generos, anio_min, anio_max, n):
    if not texto or not motor.limpiar(texto):
        return "<div class='vacio'>Escribe de qué quieres que trate, en inglés. Ejemplo: <i>heist bank robbery</i>.</div>"
    res = modelo.buscar(texto, n=int(n), **filtros(tipo, generos, anio_min, anio_max))
    return tarjetas(res, "coincidencias")


def por_titulo(titulo, tipo, generos, anio_min, anio_max, n):
    if not titulo:
        return "<div class='vacio'>Elige un título de la lista.</div>"
    try:
        res = modelo.similares(titulo, n=int(n), **filtros(tipo, generos, anio_min, anio_max))
    except KeyError as e:
        return f"<div class='vacio'>{escape(str(e))}</div>"
    return tarjetas(res, "en_comun")


def por_perfil(me_gustan, no_me_gustan, tipo, generos, anio_min, anio_max, n):
    if not me_gustan:
        return "<div class='vacio'>Elige al menos un título que te haya gustado (mejor si son 3 a 5).</div>"
    res = modelo.por_perfil(me_gustan, no_me_gustan or [], n=int(n),
                            **filtros(tipo, generos, anio_min, anio_max))
    return tarjetas(res, "parecido_a")


with gr.Blocks(title="Recomendador Netflix") as app:
    gr.Markdown(
        "# Recomendador de películas y series\n"
        f"Busca en {len(catalogo):,} títulos del catálogo de Netflix (hasta 2021) por tema o a "
        "partir de lo que ya te gustó.".replace(",", "."))
    with gr.Row():
        with gr.Column(scale=3):
            with gr.Tabs():
                with gr.Tab("Por tema"):
                    texto = gr.Textbox(label="¿De qué quieres que trate? (en inglés)",
                                       placeholder="Ejemplo: spy secret agent mission")
                    gr.Examples([["heist bank robbery"], ["friendship road trip"],
                                 ["haunted house family"], ["cooking competition"]],
                                inputs=texto, label="Ideas")
                    boton_tema = gr.Button("Recomendar", variant="primary")
                with gr.Tab("Parecidas a…"):
                    titulo = gr.Dropdown(TITULOS, value=None, filterable=True,
                                         label="Una película o serie que te gustó")
                    boton_titulo = gr.Button("Recomendar parecidas", variant="primary")
                with gr.Tab("Tu perfil"):
                    me_gustan = gr.Dropdown(TITULOS, multiselect=True, max_choices=8, filterable=True,
                                            label="Títulos que te gustaron (3 a 5 funciona mejor)")
                    no_me_gustan = gr.Dropdown(TITULOS, multiselect=True, max_choices=4, filterable=True,
                                               label="Títulos que no te gustaron (opcional)")
                    boton_perfil = gr.Button("Recomendar para mí", variant="primary")
            salida = gr.HTML()
        with gr.Column(scale=1, min_width=260):
            gr.Markdown("### Filtros")
            tipo = gr.Radio(TIPOS, value="Todo", label="Tipo")
            generos = gr.Dropdown(OPCIONES_GENERO, multiselect=True, label="Géneros (opcional)")
            anio_min = gr.Slider(ANIO_MIN, ANIO_MAX, value=1990, step=1, label="Desde el año")
            anio_max = gr.Slider(ANIO_MIN, ANIO_MAX, value=ANIO_MAX, step=1, label="Hasta el año")
            n = gr.Slider(4, 16, value=8, step=1, label="Cuántas recomendaciones")
    entradas = [tipo, generos, anio_min, anio_max, n]
    boton_tema.click(por_tema, [texto, *entradas], salida)
    texto.submit(por_tema, [texto, *entradas], salida)
    boton_titulo.click(por_titulo, [titulo, *entradas], salida)
    boton_perfil.click(por_perfil, [me_gustan, no_me_gustan, *entradas], salida)
    gr.Markdown(
        "<small>Recomendación por contenido: compara la descripción, el director, el reparto y el "
        "país de cada título. Datos: Netflix Movies and TV Shows (Kaggle). Pósters y sinopsis: "
        "TMDB u OMDb. Este producto usa la API de TMDB, pero TMDB no lo respalda ni lo certifica.</small>")

if __name__ == "__main__":
    app.launch(css=CSS, theme=gr.themes.Soft())
