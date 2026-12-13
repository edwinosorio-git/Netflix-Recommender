# Versión 1 (mayo de 2025), conservada como referencia. La versión actual es app.py.
import gradio as gr
import pandas as pd
import re
import requests
import io
import os
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from time import sleep

nltk.download('stopwords')
nltk.download('wordnet')

# --- CONFIGURACIÓN ---
OMDB_API_KEY = os.environ.get("OMDB_API_KEY")  # (en la versión original la llave estaba escrita aquí)
url_drive = "https://drive.google.com/uc?id=1bZvPu2TmVGVMMWRVURZMD_TiDpmEbo3t"  # ID correcto del CSV en Google Drive

# --- CARGAR DATOS ---
response = requests.get(url_drive)
df = pd.read_csv(io.StringIO(response.text))
df_movies = df[df["type"] == "Movie"].copy()

# --- PREPROCESAMIENTO ---
lemmatizer = WordNetLemmatizer()
english_stop_words = stopwords.words('english')
custom_stopwords = set(english_stop_words + ['movie', 'film', 'story'])

def advanced_text_processing(text):
    if pd.isna(text):
        return ""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(token) for token in tokens if token not in custom_stopwords and len(token) > 2]
    return ' '.join(tokens)

df_movies["processed_description"] = df_movies["description"].apply(advanced_text_processing)

# --- VECTORIZACIÓN ---
tfidf = TfidfVectorizer(
    ngram_range=(1, 3),
    min_df=2,
    max_df=0.8,
    max_features=15000
)
tfidf_matrix = tfidf.fit_transform(df_movies["processed_description"])

# --- FUNCIONES DE UTILIDAD ---
def get_movie_ratings_and_poster(title, year=None):
    """Obtiene calificaciones y poster desde OMDb API"""
    try:
        params = {
            't': title,
            'apikey': OMDB_API_KEY,
            'type': 'movie',
            'r': 'json'
        }
        if year:
            params['y'] = year
        response = requests.get("http://www.omdbapi.com/", params=params, timeout=5).json()
        if response.get('Response') == 'True':
            return {
                'IMDb': response.get('imdbRating', 'N/A'),
                'Metascore': response.get('Metascore', 'N/A'),
                'RottenTomatoes': next((rating['Value'] for rating in response.get('Ratings', [])
                                       if rating['Source'] == 'Rotten Tomatoes'), 'N/A'),
                'Poster': response.get('Poster') if response.get('Poster') != 'N/A' else None
            }
        return {'Error': response.get('Error', 'Película no encontrada')}
    except Exception as e:
        return {'Error': f"Error de conexión: {str(e)}"}

def get_matching_terms(search_phrase, description):
    search_terms = set(search_phrase.split())
    desc_terms = set(description.split())
    return list(search_terms.intersection(desc_terms))

def multi_word_recommendation(search_phrase, n=5, threshold=0.1):
    processed_phrase = advanced_text_processing(search_phrase)
    if not processed_phrase:
        return [], "The search contains no valid terms after processing."
    phrase_vector = tfidf.transform([processed_phrase])
    sim_scores = cosine_similarity(phrase_vector, tfidf_matrix)
    sorted_indices = sim_scores.argsort()[0][::-1]
    results = []
    for idx in sorted_indices[:n*3]:
        score = sim_scores[0, idx]
        if score < threshold:
            continue
        movie = df_movies.iloc[idx]
        sleep(1)  # Control de llamadas a OMDb
        ratings = get_movie_ratings_and_poster(movie['title'], movie.get('release_year'))
        results.append({
            'title': movie['title'],
            'country': movie.get('country', 'Unknown'),
            'year': movie.get('release_year', 'Unknown'),
            'score': score,
            'genres': movie.get('listed_in', 'Unknown'),
            'match_terms': get_matching_terms(processed_phrase, movie['processed_description']),
            'ratings': ratings
        })
        if len(results) >= n:
            break
    return results if results else [], "No significant matches found."

# --- INTERFAZ GRADIO ---
def chatbot(nombre, edad, nacionalidad, palabras_clave):
    search_phrase = palabras_clave  # Asumiendo que todo se procesará en inglés

    recomendaciones, mensaje = multi_word_recommendation(search_phrase)

    if not recomendaciones:
        return mensaje

    # Construir respuesta
    cards = ""
    for rec in recomendaciones:
        ratings = rec.get('ratings', {})
        poster_url = ratings.get('Poster', None)
        cards += f"🎬 **{rec['title']}** ({rec['year']}, {rec['country']})\n\n"
        if poster_url:
            cards += f"![]({poster_url})\n\n"
        cards += f"- 🏷️ Genres: {rec['genres']}\n"
        cards += f"- ⭐ IMDb: {ratings.get('IMDb', 'N/A')} | 🥇 Metascore: {ratings.get('Metascore', 'N/A')} | 🍅 Rotten Tomatoes: {ratings.get('RottenTomatoes', 'N/A')}\n"
        cards += f"- 🔍 Matching terms: {', '.join(rec['match_terms'])}\n\n---\n"

    saludo = f"Hello {nombre} 👋, here are your movie recommendations based on the keywords: *{palabras_clave}*.\n\n"

    return saludo + cards

# --- CONSTRUIR APP ---
with gr.Blocks(theme=gr.themes.Base(), css="footer {display:none;}") as app:
    gr.Markdown("# 🎥 EdwinOx Netflix Recommender")
    with gr.Row():
        with gr.Column():
            nombre = gr.Textbox(label="Your name", placeholder="Enter your name...")
            edad = gr.Number(label="Your age")
            nacionalidad = gr.Textbox(label="Your country")
            palabras_clave = gr.Textbox(label="Keywords (3-5 words)", placeholder="E.g.: comedy friendship travel")
            boton = gr.Button("🎬 Search Recommendations")

        with gr.Column():
            output = gr.Markdown()

    boton.click(fn=chatbot, inputs=[nombre, edad, nacionalidad, palabras_clave], outputs=output)

# --- INICIAR ---
app.launch(share=True)
