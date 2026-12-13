import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from preprocesamiento import normalizar
from sklearn.pipeline import Pipeline, FeatureUnion
from pathlib import Path
import joblib

BASE = Path(__file__).parent   # carpeta donde está entrenar.py

# 1. Cargar datos
df = pd.read_csv(BASE / "data" / "dataset.csv")
print(df["intencion"].value_counts())

# 2. Separar entrenamiento / prueba
X_train, X_test, y_train, y_test = train_test_split(
    df["texto"], df["intencion"],
    test_size=0.2,
    stratify=df["intencion"],   # misma proporción de cada intención en ambos lados
    random_state=42,            # para que el resultado sea reproducible
)

# 3. Pipeline:
modelo = Pipeline([
    ("features", FeatureUnion([
        ("chars", TfidfVectorizer(
            preprocessor=normalizar,
            analyzer="char_wb",      # n-gramas de caracteres: aguanta faltas de ortografía
            ngram_range=(2, 5),
        )),
        ("words", TfidfVectorizer(
            preprocessor=normalizar,
            analyzer="word",         # palabras completas: distingue "cual" de "cuanto"
            ngram_range=(1, 2),      # palabras sueltas y pares ("a como", "que hora")
        )),
    ])),
    ("clf", LogisticRegression(max_iter=1000, C=10)),
])


# 4. Entrenar
modelo.fit(X_train, y_train)

# 5. Evaluar sobre el conjunto de prueba
y_pred = modelo.predict(X_test)
print(classification_report(y_test, y_pred, zero_division=0))
print(modelo.classes_)   # orden de filas/columnas de la matriz
print(confusion_matrix(y_test, y_pred, labels=modelo.classes_))


modelo.fit(df["texto"], df["intencion"])   # modelo final con el 100% de los datos

# 6. Probar con frases nuevas que NO están en el dataset
frases = [
    "orita abren?",
    "a como el papel crepe",
    "kiero una curp xfa",
    "me pasas a la señora",
    "tienen pegamento",
    "cuál es la capital de francia",   # fuera de alcance: debería salir con probabilidad baja
]
for frase in frases:
    probs = modelo.predict_proba([frase])[0]
    idx = probs.argmax()                 # posición de la probabilidad más alta
    intencion = modelo.classes_[idx]     # qué intención está en esa posición
    confianza = probs[idx]               # cuál es esa probabilidad
    print(f"{frase!r:35} -> {intencion} ({confianza:.2f})")

# 7. Validación cruzada: métrica más confiable que una sola partición
scores = cross_val_score(modelo, df["texto"], df["intencion"], cv=5, scoring="f1_macro")
print("F1 macro por partición:", scores.round(2))
print(f"F1 macro promedio: {scores.mean():.3f}")


(BASE / "modelo").mkdir(exist_ok=True)
joblib.dump(modelo, BASE / "modelo" / "intenciones.joblib")
print("Modelo guardado")