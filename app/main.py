from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse
import cv2
import numpy as np
from app.pipeline import detect_plate_from_image

app = FastAPI()

# --- Formulaire + résultat ---
@app.get("/detect", response_class=HTMLResponse)
async def form_page(plate: str = None):
    html_content = """
    <html>
        <body>
            <h2>Upload une image pour détection</h2>
            <form action="/detect" enctype="multipart/form-data" method="post">
                <input name="file" type="file">
                <input type="submit" value="Upload">
            </form>
    """
    if plate:  # si un résultat est dispo
        html_content += f"<h3>Résultat : {plate}</h3>"

    html_content += "</body></html>"
    return html_content


@app.post("/detect", response_class=HTMLResponse)
async def detect(file: UploadFile = File(...)):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    plate, _ = detect_plate_from_image(img)  # on ignore confidence

    # Réafficher la page avec le résultat
    return await form_page(plate=plate)
