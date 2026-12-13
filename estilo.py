"""Identidad visual de Movie Sensei: tema oscuro, encabezado con logo y efectos."""
from __future__ import annotations

import base64
from pathlib import Path

import gradio as gr

ASSETS = Path(__file__).resolve().parent.parent / "assets"
LOGO = ASSETS / "movie_sensei_logo.png"
ICONO = ASSETS / "movie_sensei_icono.png"

# Colores tomados del logo
FONDO = "#1d1f29"        # página
SUPERFICIE = "#252833"   # fondo original del logo
TARJETA = "#2c3040"
BORDE = "#3a3f52"
MORADO = "#8b5cf6"
MORADO_CLARO = "#b49bff"
TEXTO = "#eef0f6"
TEXTO_2 = "#a7abbd"


def tema() -> gr.themes.Base:
    """Tema siempre oscuro: los valores claros se igualan a los oscuros."""
    t = gr.themes.Base(primary_hue=gr.themes.colors.violet, neutral_hue=gr.themes.colors.slate,
                       font=[gr.themes.GoogleFont("Poppins"), "system-ui", "sans-serif"])
    valores = {
        "body_background_fill": FONDO, "body_text_color": TEXTO, "body_text_color_subdued": TEXTO_2,
        "background_fill_primary": SUPERFICIE, "background_fill_secondary": FONDO,
        "block_background_fill": SUPERFICIE, "block_border_color": BORDE, "border_color_primary": BORDE,
        "block_label_background_fill": "transparent", "block_label_text_color": TEXTO_2,
        "block_title_text_color": TEXTO, "block_title_background_fill": "transparent",
        "input_background_fill": TARJETA, "input_border_color": BORDE, "input_border_color_focus": MORADO,
        "button_primary_background_fill": f"linear-gradient(135deg, {MORADO}, #6d3df0)",
        "button_primary_background_fill_hover": f"linear-gradient(135deg, {MORADO_CLARO}, {MORADO})",
        "button_primary_text_color": "#ffffff", "button_primary_border_color": "transparent",
        "button_secondary_background_fill": TARJETA, "button_secondary_text_color": TEXTO,
        "checkbox_background_color": TARJETA, "checkbox_background_color_selected": MORADO,
        "checkbox_border_color": BORDE, "checkbox_label_background_fill": TARJETA,
        "checkbox_label_background_fill_selected": "#3b2f6b", "checkbox_label_text_color": TEXTO,
        "checkbox_label_text_color_selected": "#ffffff", "slider_color": MORADO,
        "color_accent": MORADO, "color_accent_soft": "#3b2f6b", "link_text_color": MORADO_CLARO,
        "panel_background_fill": SUPERFICIE, "table_even_background_fill": SUPERFICIE,
        "table_odd_background_fill": TARJETA, "shadow_drop": "none", "block_shadow": "none",
    }
    # Un solo set(): en Gradio 6 cada llamada a set() devuelve a su valor por defecto algunas
    # claves que no recibe (p. ej. background_fill_primary, el fondo de las listas desplegables).
    ajustes = {}
    for clave, valor in valores.items():
        ajustes[clave] = valor
        if hasattr(t, f"{clave}_dark"):
            ajustes[f"{clave}_dark"] = valor
    t.set(**ajustes)
    return t


def _logo_base64() -> str:
    return base64.b64encode(LOGO.read_bytes()).decode() if LOGO.exists() else ""


def encabezado(n_titulos: str) -> str:
    logo = _logo_base64()
    img = (f"<img src='data:image/png;base64,{logo}' alt='Movie Sensei: tu camino hacia la "
           f"película perfecta' class='ms-logo'>" if logo else "<h1>Movie Sensei</h1>")
    return f"""
    <header class='ms-hero'>
      <div class='ms-halo' aria-hidden='true'></div>
      {img}
      <p class='ms-intro'>Encuentra qué ver entre <b>{n_titulos}</b> películas y series de Netflix:
      por tema, parecidas a una que te encantó o según tu perfil.</p>
    </header>"""


CSS = f"""
@media (min-width: 1100px) {{.gradio-container {{max-width: 1280px !important; margin: 0 auto;}}}}
footer {{opacity: .6;}}

/* --- Encabezado ------------------------------------------------------------------- */
.ms-hero {{position: relative; display: flex !important; flex-direction: column; align-items: center;
           justify-content: center; text-align: center; padding: 24px 16px 6px; overflow: hidden;
           width: 100%; max-width: 100%; box-sizing: border-box;}}
.ms-halo {{position: absolute; left: 50%; top: 42%; width: min(420px, 82vw); aspect-ratio: 1;
          transform: translate(-50%, -50%); border-radius: 50%; pointer-events: none;
          background: radial-gradient(circle, rgba(139,92,246,.38) 0%, rgba(139,92,246,.10) 40%,
                      transparent 68%);
          animation: ms-respira 6s ease-in-out infinite;}}
.ms-logo {{position: relative; display: block; margin: 0 auto; width: min(260px, 64vw); height: auto;
          filter: drop-shadow(0 10px 30px rgba(139,92,246,.35));}}
.ms-intro {{position: relative; color: {TEXTO_2}; max-width: 60ch; margin: 10px auto 0;
           font-size: .98rem;}}
.ms-intro b {{color: {TEXTO};}}
@keyframes ms-respira {{
  0%, 100% {{opacity: .65; transform: translate(-50%, -50%) scale(.92);}}
  50% {{opacity: 1; transform: translate(-50%, -50%) scale(1.06);}}
}}

/* --- Pestañas --------------------------------------------------------------------- */
button[role=tab] {{font-weight: 500; white-space: nowrap;}}
/* Listas desplegables: fondo oscuro, texto claro y opción activa en morado */
.options {{background: {TARJETA} !important; border: 1px solid {BORDE} !important;
           box-shadow: 0 12px 32px rgba(0,0,0,.45) !important;}}
.options .item {{color: {TEXTO} !important;}}
.options .item:hover, .options .item.active, .options .item[aria-selected=true] {{background: #3b2f6b !important; color: #fff !important;}}
[role=tablist] {{overflow-x: auto; scrollbar-width: none; min-width: 0; max-width: 100%;}}
.gradio-container, .gradio-container .column, .gradio-container .row {{min-width: 0;}}
button[role=tab][aria-selected=true] {{color: {MORADO_CLARO} !important;}}

/* --- Tarjetas --------------------------------------------------------------------- */
.tarjetas {{display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 18px;
           margin-top: 6px;}}
.tarjeta {{position: relative; border: 1px solid {BORDE}; border-radius: 14px; overflow: hidden;
          background: {TARJETA}; display: flex; flex-direction: column;
          opacity: 0; animation: ms-entra .55s cubic-bezier(.2,.7,.2,1) forwards;
          animation-delay: calc(var(--i) * 70ms);
          transition: transform .25s ease, box-shadow .25s ease, border-color .25s ease;}}
.tarjeta:hover {{transform: translateY(-6px); border-color: {MORADO};
                box-shadow: 0 14px 34px rgba(0,0,0,.45), 0 0 0 1px {MORADO}, 0 0 28px rgba(139,92,246,.35);}}
@keyframes ms-entra {{from {{opacity: 0; transform: translateY(16px);}} to {{opacity: 1; transform: none;}}}}

.portada {{position: relative; aspect-ratio: 2/3; overflow: hidden;
          background: linear-gradient(160deg, #3b2f6b 0%, {SUPERFICIE} 70%);}}
.portada img {{width: 100%; height: 100%; object-fit: cover; transition: transform .5s ease;}}
.tarjeta:hover .portada img {{transform: scale(1.06);}}
.portada.sin {{aspect-ratio: auto; height: 74px;
               background: linear-gradient(120deg, #4b33a8 0%, #2f2660 45%, {TARJETA} 100%);}}
.portada.sin::after {{content: 'M'; position: absolute; right: 14px; bottom: -14px; font-size: 4.2rem;
                     font-weight: 700; color: rgba(255,255,255,.10); line-height: 1;}}
.insignia {{position: absolute; top: 10px; left: 10px; font-size: .72rem; font-weight: 600;
           padding: 3px 9px; border-radius: 99px; background: rgba(29,31,41,.82); color: {TEXTO};
           backdrop-filter: blur(4px);}}
.nota {{position: absolute; top: 10px; right: 10px; font-size: .75rem; font-weight: 600;
       padding: 3px 9px; border-radius: 99px; background: {MORADO}; color: #fff;}}

.tarjeta .cuerpo {{padding: 12px 14px 14px; display: flex; flex-direction: column; gap: 7px;}}
.tarjeta h3 {{margin: 0; font-size: 1.02rem; line-height: 1.25; color: {TEXTO};}}
.tarjeta .meta {{color: {TEXTO_2}; font-size: .8rem;}}
.tarjeta p {{margin: 0; font-size: .86rem; color: #cfd2de; display: -webkit-box; -webkit-line-clamp: 5;
            -webkit-box-orient: vertical; overflow: hidden;}}
.etiqueta {{display: inline-block; font-size: .72rem; padding: 2px 9px; border-radius: 99px;
           border: 1px solid {BORDE}; color: {TEXTO_2}; margin: 2px 4px 0 0;}}
.porque {{font-size: .78rem; color: {TEXTO_2}; border-left: 2px solid {MORADO}; padding-left: 8px;}}
.porque b {{color: {MORADO_CLARO}; font-weight: 600;}}

.afinidad {{display: flex; align-items: center; gap: 8px; font-size: .74rem; color: {TEXTO_2};}}
.afinidad .barra {{flex: 1; height: 5px; border-radius: 99px; background: {BORDE}; overflow: hidden;}}
.afinidad .barra i {{display: block; height: 100%; border-radius: 99px; width: 0;
                    background: linear-gradient(90deg, #6d3df0, {MORADO_CLARO});
                    animation: ms-llena .9s ease-out forwards; animation-delay: calc(var(--i) * 70ms + .2s);}}
@keyframes ms-llena {{to {{width: var(--a);}}}}

.vacio {{padding: 28px; border: 1px dashed {BORDE}; border-radius: 14px; color: {TEXTO_2};
        text-align: center;}}

@media (prefers-reduced-motion: reduce) {{
  .ms-halo, .tarjeta, .afinidad .barra i {{animation: none !important;}}
  .tarjeta {{opacity: 1;}}
  .afinidad .barra i {{width: var(--a);}}
  .tarjeta, .portada img {{transition: none;}}
}}
"""
