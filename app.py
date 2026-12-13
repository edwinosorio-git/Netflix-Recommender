"""Movie Sensei: recomendador de películas y series de Netflix (Gradio).

Ejecutar:  python app.py
Variables opcionales: TMDB_API_KEY u OMDB_API_KEY (pósters, calificaciones y, con TMDB,
sinopsis en español), NETFLIX_CSV_URL (si el CSV no está en data/).
"""
from html import escape

import gradio as gr

from recomendador import catalogo as analisis
from recomendador import estilo, motor, posters
from recomendador.motor import NOMBRE_GENERO

# Hugging Face solo permite a las cuentas gratuitas Spaces con hardware ZeroGPU, y exige que la app
# declare al menos una función @spaces.GPU. Esta app no usa GPU: la función existe para cumplir el
# requisito y nunca se llama, así que no consume la cuota de GPU. Fuera de Hugging Face no hace nada.
try:
    import spaces

    @spaces.GPU
    def _requisito_zerogpu():
        return None
except ImportError:
    pass

catalogo = motor.cargar_catalogo()
modelo = motor.Recomendador().entrenar(catalogo)

GENEROS = sorted({g for gs in catalogo["generos"] for g in gs},
                 key=lambda g: NOMBRE_GENERO.get(g, g))
OPCIONES_GENERO = [(NOMBRE_GENERO.get(g, g), g) for g in GENEROS]
TITULOS = sorted(catalogo["title"].unique(), key=str.lower)
ANIO_MIN, ANIO_MAX = int(catalogo["release_year"].min()), int(catalogo["release_year"].max())
TIPOS = ["Todo", "Película", "Serie"]


def miles(n: int) -> str:
    return f"{n:,}".replace(",", ".")

def filtros(tipo, generos, anio_min, anio_max, variedad):
    return {"tipo": None if tipo == "Todo" else tipo, "generos": generos or None,
            "anio_min": int(anio_min), "anio_max": int(anio_max),
            "diversidad": 0.3 if variedad else 0.0}


def tarjetas(res, columna_razon):
    if res.empty:
        return ("<div class='vacio'>No encontré títulos con esos criterios. Prueba con otras "
                "palabras o quita algún filtro.</div>")
    datos = posters.info_varios(list(zip(res["title"], res["release_year"], res["tipo"])))
    mejor = float(res["similitud"].max()) or 1.0
    html = ["<div class='tarjetas'>"]
    for i, ((_, fila), extra) in enumerate(zip(res.iterrows(), datos)):
        titulo = escape(fila["title"])
        titulo_es = extra.get("titulo_es")
        con_poster = bool(extra.get("poster"))
        portada = (f"<img src='{escape(extra['poster'])}' alt='Póster de {titulo}' loading='lazy'>"
                   if con_poster else "")
        nota = extra.get("tmdb") or extra.get("imdb")
        nota_html = f"<span class='nota' title='Calificación'>★ {escape(nota)}</span>" if nota else ""
        sinopsis = extra.get("sinopsis_es") or fila["description"]
        subtitulo = (f"<div class='meta'>{escape(titulo_es)}</div>"
                     if titulo_es and titulo_es.lower() != fila["title"].lower() else "")
        generos = "".join(f"<span class='etiqueta'>{escape(NOMBRE_GENERO.get(g, g))}</span>"
                          for g in fila["generos"][:3])
        if columna_razon == "coincidencias":
            razon = fila.get("coincidencias") or []
            porque = (f"<div class='porque'>Coincide con: <b>{escape(', '.join(razon))}</b></div>"
                      if razon else "")
        else:
            lineas = []
            if columna_razon == "parecido_a":
                lineas.append(f"Porque te gustó <b>{escape(fila['parecido_a'])}</b>")
            if fila.get("porque"):
                lineas.append(escape(fila["porque"]))
            porque = "".join(f"<div class='porque'>{x}</div>" for x in lineas)
        pais = fila["country"] if isinstance(fila["country"], str) else "País sin dato"
        afinidad = round(100 * float(fila["similitud"]) / mejor)
        html.append(f"""
        <article class='tarjeta' style='--i:{i}'>
          <div class='portada{"" if con_poster else " sin"}'>{portada}<span class='insignia'>{fila['tipo']}</span>{nota_html}</div>
          <div class='cuerpo'>
            <h3>{titulo}</h3>{subtitulo}
            <div class='meta'>{fila['release_year']} · {escape(pais.split(',')[0])}</div>
            <div>{generos}</div>
            <p>{escape(sinopsis)}</p>
            {porque}
            <div class='afinidad' title='Afinidad comparada con la mejor recomendación de esta lista'>
              <span>Afinidad</span><span class='barra'><i style='--a:{afinidad}%'></i></span>
              <span>{afinidad}%</span></div>
          </div>
        </article>""")
    html.append("</div>")
    return "".join(html)


def por_tema(texto, tipo, generos, anio_min, anio_max, variedad, n):
    if not texto or not motor.limpiar(texto):
        return "<div class='vacio'>Escribe de qué quieres que trate, en inglés. Ejemplo: <i>heist bank robbery</i>.</div>"
    res = modelo.buscar(texto, n=int(n), **filtros(tipo, generos, anio_min, anio_max, variedad))
    return tarjetas(res, "coincidencias")


def por_titulo(titulo, tipo, generos, anio_min, anio_max, variedad, n):
    if not titulo:
        return "<div class='vacio'>Elige un título de la lista.</div>"
    try:
        res = modelo.similares(titulo, n=int(n), **filtros(tipo, generos, anio_min, anio_max, variedad))
    except KeyError as e:
        return f"<div class='vacio'>{escape(str(e))}</div>"
    return tarjetas(res, "porque")


def por_perfil(me_gustan, no_me_gustan, tipo, generos, anio_min, anio_max, variedad, n):
    if not me_gustan:
        return "<div class='vacio'>Elige al menos un título que te haya gustado (mejor si son 3 a 5).</div>"
    res = modelo.por_perfil(me_gustan, no_me_gustan or [], n=int(n),
                            **filtros(tipo, generos, anio_min, anio_max, variedad))
    return tarjetas(res, "parecido_a")


with gr.Blocks(title="Movie Sensei · Recomendador de películas y series") as app:
    gr.HTML(estilo.encabezado(miles(len(catalogo))))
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
                with gr.Tab("Parecidas"):
                    titulo = gr.Dropdown(TITULOS, value=None, filterable=True,
                                         label="Una película o serie que te gustó")
                    boton_titulo = gr.Button("Recomendar parecidas", variant="primary")
                with gr.Tab("Tu perfil"):
                    me_gustan = gr.Dropdown(TITULOS, multiselect=True, max_choices=8, filterable=True,
                                            label="Títulos que te gustaron (3 a 5 funciona mejor)")
                    no_me_gustan = gr.Dropdown(TITULOS, multiselect=True, max_choices=4, filterable=True,
                                               label="Títulos que no te gustaron (opcional)")
                    boton_perfil = gr.Button("Recomendar para mí", variant="primary")
                with gr.Tab("Catálogo"):
                    r = analisis.resumen(catalogo)
                    gr.Markdown(
                        f"**{miles(r['titulos'])}** títulos: **{miles(r['peliculas'])}** películas y "
                        f"**{miles(r['series'])}** series de **{r['paises']}** países, estrenados "
                        f"desde {r['desde']}.")
                    gr.Plot(analisis.agregados_por_anio(catalogo), show_label=False)
                    gr.Plot(analisis.generos(catalogo), show_label=False)
                    gr.Plot(analisis.paises(catalogo), show_label=False)
            salida = gr.HTML()
        with gr.Column(scale=1, min_width=260):
            gr.Markdown("### Filtros")
            tipo = gr.Radio(TIPOS, value="Todo", label="Tipo")
            generos = gr.Dropdown(OPCIONES_GENERO, multiselect=True, label="Géneros (opcional)")
            anio_min = gr.Slider(ANIO_MIN, ANIO_MAX, value=1990, step=1, label="Desde el año")
            anio_max = gr.Slider(ANIO_MIN, ANIO_MAX, value=ANIO_MAX, step=1, label="Hasta el año")
            n = gr.Slider(4, 16, value=8, step=1, label="Cuántas recomendaciones")
            variedad = gr.Checkbox(value=True, label="Más variedad",
                                   info="Evita varias temporadas o secuelas de lo mismo")
    entradas = [tipo, generos, anio_min, anio_max, variedad, n]
    boton_tema.click(por_tema, [texto, *entradas], salida)
    texto.submit(por_tema, [texto, *entradas], salida)
    boton_titulo.click(por_titulo, [titulo, *entradas], salida)
    boton_perfil.click(por_perfil, [me_gustan, no_me_gustan, *entradas], salida)
    gr.Markdown(
        "<small>Movie Sensei · Recomendación por contenido: compara la descripción, el director, el reparto y el "
        "país de cada título. Datos: Netflix Movies and TV Shows (Kaggle). Pósters y sinopsis: "
        "TMDB u OMDb. Este producto usa la API de TMDB, pero TMDB no lo respalda ni lo certifica.</small>")

if __name__ == "__main__":
    # ssr_mode=False: Hugging Face activa por defecto el render con Node.js, que falla en Spaces gratuitos
    app.launch(css=estilo.CSS, theme=estilo.tema(), favicon_path=str(estilo.ICONO), ssr_mode=False)
