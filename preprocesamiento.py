import re
import unicodedata

# Abreviaciones comunes en WhatsApp.
# OJO: no se usan abreviaciones de una sola letra que choquen con productos
# (c, d, m, t -> pilas tipo C/D, talla M, metros, etc.)
ABREVIACIONES = {
    "q":    "que",
    "k":    "que",
    "khe" : "que",
    "xq": "porque",
    "pq": "porque",
    "x": "por",
    "xfa":   "por favor",
    "porfa": "por favor",
    "pf":    "por favor",
    "pls":   "por favor",
    "plis":  "por favor",
    "xfix" : "por favor",
    "xfis" : "por favor",
    "tb":   "tambien",
    "tmb":  "tambien",
    "tanbien": "tambien",
    "bn": "bien",
    "pa": "para",
    "hrs": "horas",
    "hr": "hora",
    "info": "informacion",
    "cel": "celular",
    "ntp": "no te preocupes",
    "tons": "entonces",
    "grax": "gracias",
    "salu2": "saludos",
    "inprimir": "imprimir",
    "disculoa": "disculpa",
    "tdo": "todo",
    "orita": "ahorita",
    "kiero": "quiero"


    }

# \b = limite de palabra, para no reemplazar la "q" dentro de "queso"
PATRON_ABREV = re.compile(
    r"\b(" + "|".join(map(re.escape, ABREVIACIONES.keys())) + r")\b"
)
PATRON_PUNTUACION = re.compile(r"[^\w\s]")   # todo lo que no sea letra, numero o espacio (incluye emojis)
PATRON_REPETIDAS = re.compile(r"(\w)\1{2,}")  # 3 o mas letras iguales seguidas
PATRON_ESPACIOS = re.compile(r"\s+")


def quitar_acentos(texto: str) -> str:
    # NFD separa "á" en "a" + acento; luego descartamos los acentos (categoria Mn).
    # Nota: tambien convierte "ñ" en "n". Aplica esta MISMA funcion a la BD.
    return "".join(
        c for c in unicodedata.normalize("NFD", texto)
        if unicodedata.category(c) != "Mn"
    )


def normalizar(texto: str) -> str:
    texto = texto.lower()                                   # 1. minusculas
    texto = quitar_acentos(texto)                           # 2. acentos
    texto = PATRON_PUNTUACION.sub(" ", texto)               # 3. puntuacion y emojis
    texto = texto.replace("_", " ")                         #    (\w incluye "_")
    texto = PATRON_REPETIDAS.sub(r"\1", texto)              # 4. "holaaaa" -> "hola"
    texto = PATRON_ABREV.sub(lambda m: ABREVIACIONES[m.group(0)], texto)  # 5. abreviaciones
    texto = PATRON_ESPACIOS.sub(" ", texto).strip()         # 6. espacios
    return texto
