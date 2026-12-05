# Application web de détection du port du masque (YOLO11 entraîné sur Face Mask Detection)
# Lancement local : python app.py puis ouvrir http://127.0.0.1:7860
'''import gradio as gr
from ultralytics import YOLO

modele = YOLO("best.pt")
NOMS = {"with_mask": "avec masque", "without_mask": "sans masque",
        "mask_weared_incorrect": "masque mal porté"}

def detector(image, seuil):
    if image is None:
        return None, ""
    # Gradio fournit du RGB ; YOLO (comme OpenCV) attend du BGR : on inverse les canaux
    r = modele.predict(image[:, :, ::-1], conf=seuil, device="cpu", verbose=False)[0]
    annotee = r.plot()[:, :, ::-1]
    noms = [r.names[int(c)] for c in r.boxes.cls]
    if not noms:
        return annotee, "Aucun visage détecté."
    comptes = {n: noms.count(n) for n in sorted(set(noms))}
    resume = ", ".join(f"{NOMS[k]} : {v}" for k, v in comptes.items())
    return annotee, f"{len(noms)} visage(s) -> {resume}"

demo = gr.Interface(
    fn=detector,
    inputs=[gr.Image(type="numpy", label="Image"),
            gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Seuil de confiance")],
    outputs=[gr.Image(label="Détections"), gr.Textbox(label="Résumé")],
    title="Détection du port du masque (YOLO11)",
    description="Déposer une photo : visages encadrés en vert (masque), rouge (sans masque) ou orange (mal porté), avec compteur.",
)
if __name__ == "__main__":
    demo.launch() '''

import gradio as gr
from ultralytics import YOLO

modele = YOLO("best.pt")

NOMS = {
    "with_mask": "avec masque",
    "without_mask": "sans masque",
    "mask_weared_incorrect": "masque mal porté",
}


def detector(image, seuil):
    if image is None:
        return None, ""

    # Gradio fournit une image RGB ; YOLO attend du BGR
    r = modele.predict(image[:, :, ::-1], conf=seuil, device="cpu", verbose=False)[0]
    annotee = r.plot()[:, :, ::-1]

    if r.boxes is None or len(r.boxes.cls) == 0:
        return annotee, "Aucun visage détecté."

    noms = [r.names[int(c)] for c in r.boxes.cls]
    comptes = {n: noms.count(n) for n in sorted(set(noms))}
    resume = ", ".join(f"{NOMS.get(k, k)} : {v}" for k, v in comptes.items())
    return annotee, f"{len(noms)} visage(s) -> {resume}"


demo = gr.Interface(
    fn=detector,
    inputs=[
        gr.Image(type="numpy", label="Image"),
        gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Seuil de confiance"),
    ],
    outputs=[
        gr.Image(label="Détections"),
        gr.Textbox(label="Résumé"),
    ],
    title="Détection du port du masque (YOLO11)",
    description="Déposer une photo : visages encadrés en vert (masque), rouge (sans masque) ou orange (mal porté), avec compteur.",
)

#if __name__ == "__main__":
    #demo.launch(server_name="0.0.0.0", server_port=7860)
if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")