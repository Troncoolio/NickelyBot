import joblib
from pathlib import Path
UMBRAL = 0.30
BASE = Path(__file__).parent 
path = BASE / "modelo" / "intenciones.joblib"
modelo = joblib.load(path)

def clasificar(texto: str) -> tuple [str, float]:
    probs = modelo.predict_proba([texto])[0]
    idx = probs.argmax()
    intencion = modelo.classes_[idx]
    confianza = probs[idx]
    if(confianza < UMBRAL):
        return "fuera_de_alcance", float(confianza)
    return intencion, float(confianza)

if __name__ == "__main__":
    for frase in ["orita abren?", "kiero una curp xfa", "cuál es la capital de francia"]:
        print(frase, "->", clasificar(frase))