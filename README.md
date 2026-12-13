<p align="center"><img src="assets/movie_sensei_logo.png" alt="Movie Sensei" width="300"></p>

# Movie Sensei: recomendador de películas y series de Netflix

*Tu camino hacia la película perfecta.* App web que recomienda títulos del catálogo de Netflix de tres formas: **por tema** ("heist bank robbery"), **parecidos a un título** ("Narcos") o **según tu perfil** (varios títulos que te gustaron y, si quieres, alguno que no). Cada recomendación explica por qué aparece, y una pestaña de análisis resume el catálogo.

**[Probar la app](https://huggingface.co/spaces/EDWINBYKER/Recomendador-netflix)** · Python · scikit-learn · Gradio

![Recomendaciones según un perfil de gustos](docs/img/app-perfil.png)

## Qué hace

- **Por tema:** escribes de qué quieres que trate y te muestra los títulos cuya descripción más se parece, con las palabras que coincidieron.
- **Parecidas:** eliges una película o serie del catálogo y te recomienda otras con descripción, director, reparto o país similares, indicando qué géneros comparten.
- **Tu perfil:** eliges de 3 a 5 títulos que te gustaron y, si quieres, alguno que no. Cada recomendación dice a cuál de tus títulos se parece ("Porque te gustó: Narcos").
- **Explicaciones:** cada tarjeta dice qué comparte con lo que elegiste: reparto, dirección, país y temas. Por ejemplo, *Breaking Bad* → *El Camino*: "Reparto: Aaron Paul".
- **Más variedad:** evita que la lista se llene de temporadas o secuelas de lo mismo, sin perder parecido (ver evaluación).
- **Catálogo:** gráficas de títulos agregados por año, géneros y países.
- **Filtros:** película o serie, géneros (en español) y rango de años.
- **Pósters, calificaciones y sinopsis en español** vía TMDB, o pósters y calificaciones de IMDb y Rotten Tomatoes vía OMDb, según la llave que se configure.

## Cómo funciona

Es un **recomendador por contenido**: no necesita historial de usuarios.

1. Cada título se convierte en dos bloques **TF-IDF**: su descripción (palabras y frases de hasta 3 palabras) y sus metadatos (director, 4 primeros actores y país, cada nombre como una sola palabra). Los metadatos pesan 0,7 frente a la descripción.
2. Una búsqueda, un título o un perfil se compara con todo el catálogo por **similitud coseno**, después de aplicar los filtros.
3. Para explicar cada recomendación se suman los aportes de cada palabra o nombre a la similitud y se muestran los que más pesaron.
4. Para dar **variedad**, se reordenan los mejores candidatos con *Maximal Marginal Relevance*: en cada paso se elige el que mejor equilibra parecido con la consulta y diferencia con lo ya elegido.
5. En el perfil, cada candidato se puntúa por su parecido con **el título elegido más cercano** (70 %) y con **todos en promedio** (30 %), para que gustos variados no se diluyan. Los títulos que no gustaron restan según su parecido.

## ¿Recomienda bien? La evaluación

El catálogo no trae calificaciones de usuarios, así que uso una medida indirecta: **de las 10 recomendaciones de cada título, ¿qué parte comparte al menos un género con él?** Ningún modelo ve los géneros, para que la comparación sea justa.

![Evaluación](docs/img/evaluacion.png)

| Variante | Comparten género |
|---|--:|
| Al azar | 26,5 % |
| Versión 1 (2025): solo descripción | 48,7 % |
| Descripción + LSA | 47,3 % (descartada) |
| Metadatos pegados al texto | 52,9 % (descartada) |
| **Versión 2: descripción y metadatos en bloques separados** | **52,5 %** |

Dos decisiones que muestra la evaluación:

- **LSA no ayudó.** Reducir dimensiones para captar sinónimos empeoró ligeramente el resultado, así que lo descarté.
- **No elegí la variante con el número más alto.** Pegar los metadatos al final de la descripción daba 52,9 %, pero el modelo armaba frases sin sentido como `dean_norris united_states` (un actor de *Breaking Bad* pegado al país) y las usaba como pista. Con dos bloques separados la medida queda prácticamente igual y los ejemplos mejoran: *Breaking Bad* pasa a recomendar *El Camino: A Breaking Bad Movie*. Una métrica indirecta sirve para comparar, no para optimizar a ciegas.

**Más variedad sin perder parecido.** Medido en 800 títulos al azar:

| Variedad | Comparten género | Pares casi repetidos por lista |
|---|--:|--:|
| Sin variedad | 53,0 % | 0,84 |
| **0,3 (valor de la app)** | **53,2 %** | **0,47** |
| 0,5 | 52,4 % | 0,25 |

Con 0,3, las recomendaciones casi repetidas bajan a la mitad y la proporción con género en común se mantiene.

Detalle completo en [notebooks/evaluacion.ipynb](notebooks/evaluacion.ipynb).

![Recomendaciones parecidas a Breaking Bad, con su explicación](docs/img/app-parecidas.png)

## De la versión 1 a la 2

La [versión 1](original/app_v1.py) fue *Movie Sensei*, proyecto del curso de inteligencia artificial (2025) que hice con **Edwin Monsalve**. La versión 2 conserva el nombre y el logo, y rehace el motor, la interfaz y la evaluación.

| | Versión 1 | Versión 2 |
|---|---|---|
| Modos | Solo por palabras clave | Por tema, "parecidas a…" y perfil de gustos |
| Explicaciones | Palabras coincidentes | Reparto, dirección, país y temas en común |
| Variedad | No | Reordenamiento MMR, medido |
| Análisis | No | Pestaña con gráficas del catálogo |
| Diseño | Interfaz básica | Identidad Movie Sensei: tema oscuro, tarjetas animadas, barra de afinidad, adaptable a celular |
| Catálogo | Solo películas | Películas y series |
| Filtros | Ninguno | Tipo, género y año |
| Datos personales | Pedía nombre, edad y país (sin usarlos) | Ninguno |
| Velocidad | Esperaba 1 segundo por póster | Pósters en paralelo y en caché |
| Pósters | OMDb | TMDB (con sinopsis en español) u OMDb |
| Llave de la API | Escrita en el código | Variable de entorno; la app funciona sin ella |
| Dependencias | Descargaba datos de NLTK al arrancar | Solo scikit-learn |
| Evaluación | Ninguna | Comparación medida contra el azar y la versión 1 |
| Pruebas | Ninguna | 20 pruebas automáticas |

## Límites y siguiente paso

- **Busca por palabras, no por significado.** "Spy" no encuentra "espionage" si no hay otras palabras en común, y una palabra rara puede pesar de más: *Ozark* se acerca a *Chicago Med* solo porque ambas mencionan Chicago. Por eso la búsqueda por tema es en inglés, el idioma de las descripciones.
- **El siguiente paso** es usar embeddings semánticos multilingües, que permitirían buscar por significado y en español.
- El catálogo llega hasta septiembre de 2021.

## Estructura

| Ruta | Contenido |
|---|---|
| `app.py` | Interfaz web (Gradio) |
| `recomendador/motor.py` | Limpieza de texto, vectores TF-IDF, búsqueda, títulos similares, perfil, explicaciones, variedad y filtros |
| `recomendador/catalogo.py` | Gráficas de la pestaña "Catálogo" |
| `recomendador/estilo.py` | Tema visual, encabezado con el logo y animaciones |
| `assets/` | Logo e ícono de Movie Sensei |
| `recomendador/posters.py` | Pósters, calificaciones y sinopsis de TMDB u OMDb, en paralelo y con caché |
| `notebooks/evaluacion.ipynb` | Evaluación de las variantes |
| `tests/` | Pruebas automáticas |
| `original/app_v1.py` | Versión 1, como referencia |

## Ejecutar

```bash
pip install -r requirements-dev.txt
# Descarga netflix_titles.csv en data/ (ver data/LEEME.md)
python app.py           # abre http://127.0.0.1:7860
python -m pytest        # pruebas
```

Para ver pósters, define una de estas variables de entorno:

- `TMDB_API_KEY`: llave gratuita de [TMDB](https://www.themoviedb.org/settings/api) (recomendada: pósters, títulos y sinopsis en español). Sirve la "API Key" o el "API Read Access Token".
- `OMDB_API_KEY`: llave gratuita de [OMDb](https://www.omdbapi.com/apikey.aspx) (pósters y calificaciones de IMDb y Rotten Tomatoes).

## Datos

[Netflix Movies and TV Shows](https://www.kaggle.com/datasets/shivamb/netflix-shows), Shivam Bansal, Kaggle. 8.807 títulos hasta 2021. Pósters y sinopsis: [TMDB](https://www.themoviedb.org/) u [OMDb](https://www.omdbapi.com/). Este producto usa la API de TMDB, pero TMDB no lo respalda ni lo certifica.

---

Versión original (2025): Edwin Osorio y Edwin Monsalve. Versión 2: Edwin Osorio.

**Edwin Osorio** · Administrador de empresas y especialista en analítica de datos · [LinkedIn](https://www.linkedin.com/in/edwin-osorio-672405288) · [GitHub](https://github.com/edwinosorio-git)
