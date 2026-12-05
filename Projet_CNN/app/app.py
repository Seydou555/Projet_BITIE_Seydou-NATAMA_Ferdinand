# Application web de reconnaissance de vêtements (Projet C1 - Fashion-MNIST)
# CNN (2 blocs Conv-BatchNorm-ReLU + MaxPool + Dropout, entraîné avec augmentation) exporté en ONNX.
# Lancement local : python app.py   puis ouvrir http://127.0.0.1:7860
import json
import time
from pathlib import Path

import gradio as gr
import numpy as np
import onnxruntime as ort
from PIL import Image

DOSSIER = Path(__file__).resolve().parent              # l'application marche quel que soit le dossier courant
META = json.load(open(DOSSIER / "meta.json", encoding="utf-8"))
CLASSES = META["classes"]
MOYENNE, ECART = META["moyenne"], META["ecart_type"]   # calculés sur le jeu d'entraînement (notebook)
TAILLE = META["taille"]                                # 28

session = ort.InferenceSession(str(DOSSIER / "modele.onnx"), providers=["CPUExecutionProvider"])


def bordure(a: np.ndarray) -> np.ndarray:
    """Pixels du bord de l'image : ils représentent le fond."""
    return np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])


def mettre_au_format_fashion_mnist(image: Image.Image) -> np.ndarray:
    """Image quelconque -> tableau 28 x 28 (0-255) au format Fashion-MNIST :
    niveaux de gris, vêtement clair sur fond noir, recadré et centré, plus grand côté = 28 pixels."""
    if image.mode in ("RGBA", "LA", "P"):                    # transparence -> fond blanc
        image = image.convert("RGBA")
        fond_blanc = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(fond_blanc, image)
    a = np.asarray(image.convert("L"), dtype=np.float32)

    # 1. Fashion-MNIST = vêtement clair sur fond NOIR : on inverse les photos sur fond clair.
    #    On regarde la bordure (le fond), pas la moyenne de l'image : un vêtement clair qui remplit
    #    le cadre ne doit pas être inversé.
    if bordure(a).mean() > 127:
        a = 255.0 - a

    # Une image déjà en 28 x 28 est supposée au format Fashion-MNIST : aucun autre traitement.
    if a.shape == (TAILLE, TAILLE):
        return a.astype(np.uint8)

    # 2. Le fond devient noir pur (sur une photo il est gris après inversion).
    fond = float(np.median(bordure(a)))
    if fond > 0:
        a = np.clip((a - fond) / max(255.0 - fond, 1.0) * 255.0, 0, 255)

    # 3. Recadrage sur le vêtement (pixels nettement plus clairs que le fond).
    lignes, colonnes = np.where(a > 25)
    if len(lignes) > 0:
        a = a[lignes.min():lignes.max() + 1, colonnes.min():colonnes.max() + 1]

    # 4. Plus grand côté ramené à 28 pixels, puis centrage sur un fond noir 28 x 28.
    h, w = a.shape
    echelle = TAILLE / max(h, w)
    nw, nh = max(1, round(w * echelle)), max(1, round(h * echelle))
    petit = Image.fromarray(a.astype(np.uint8)).resize((nw, nh), Image.LANCZOS)
    carre = Image.new("L", (TAILLE, TAILLE), 0)
    carre.paste(petit, ((TAILLE - nw) // 2, (TAILLE - nh) // 2))
    return np.asarray(carre)


def probabilites(img28: np.ndarray) -> np.ndarray:
    """Tableau 28 x 28 (0-255) -> 10 probabilités, avec la même normalisation que pendant l'entraînement."""
    x = ((img28.astype(np.float32) / 255.0 - MOYENNE) / ECART)[None, None]   # (1, 1, 28, 28)
    logits = session.run(None, {"image": x})[0][0]
    p = np.exp(logits - logits.max())
    return p / p.sum()


def classer(image: Image.Image):
    """Fonction appelée par l'interface : top-3, image vue par le réseau, temps de calcul."""
    if image is None:
        return {}, None, ""
    t = time.perf_counter()
    img28 = mettre_au_format_fashion_mnist(image)
    p = probabilites(img28)
    duree = (time.perf_counter() - t) * 1000
    apercu = Image.fromarray(img28).resize((168, 168), Image.NEAREST)
    return {CLASSES[i]: float(p[i]) for i in range(len(CLASSES))}, apercu, f"Temps de calcul : {duree:.1f} ms"


demo = gr.Interface(
    fn=classer,
    inputs=gr.Image(type="pil", label="Photo du vêtement"),
    outputs=[
        gr.Label(num_top_classes=3, label="3 classes les plus probables"),
        gr.Image(type="pil", label="Image vue par le réseau (28 x 28, niveaux de gris)", height=240),
        gr.Markdown(),
    ],
    examples=[str(DOSSIER / "exemples" / f"{c}.png") for c in CLASSES],
    title="Reconnaissance de vêtements (Fashion-MNIST)",
    description=(
        "Déposez la photo d'un article (t-shirt, pantalon, pull, robe, manteau, sandale, chemise, basket, sac, "
        "bottine). L'image est convertie en 28 x 28 niveaux de gris, comme les images d'entraînement, puis un CNN "
        f"exporté en ONNX donne les 3 classes les plus probables. Précision sur le jeu de test : "
        f"{100 * META['precision_test']:.2f} %."
    ),
    article=(
        "**Conseils :** un seul article par photo, posé à plat ou sur cintre, sur un fond uni et bien contrasté. "
        "Le modèle a été entraîné sur des images de catalogue Zalando : les vraies photos (plis, ombres, fond "
        "chargé, personne qui porte le vêtement) sont plus difficiles. Les confusions les plus fréquentes "
        "concernent chemise, t-shirt, pull et manteau."
    ),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
