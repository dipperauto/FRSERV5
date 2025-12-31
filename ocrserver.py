import os
import base64
import cv2
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from paddleocr import PaddleOCR

# ======================================================
# VARIÁVEIS DE AMBIENTE (ANTES DO OCR)
# ======================================================
os.environ["DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# ======================================================
# INICIALIZA OCR (API NOVA)
# ======================================================
ocr = PaddleOCR(
    ocr_version="PP-OCRv4",
    lang="en"
)

app = FastAPI(title="OCR Server", version="1.0")


# ======================================================
# MODELOS DE ENTRADA
# ======================================================
class OCRRequest(BaseModel):
    image_base64: str


# ======================================================
# FUNÇÕES AUXILIARES
# ======================================================
def base64_to_image(b64: str):
    data = base64.b64decode(b64)
    npimg = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    return img


def image_to_base64(img):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def normalize_text(txt: str) -> str:
    return "".join(txt.split())


# ======================================================
# ENDPOINT OCR
# ======================================================
@app.post("/ocr")
def ocr_endpoint(req: OCRRequest):
    # -------------------------
    # Decode imagem
    # -------------------------
    frame = base64_to_image(req.image_base64)
    if frame is None:
        return {"ok": False, "error": "Imagem inválida"}

    # -------------------------
    # OCR
    # -------------------------
    results = ocr.predict(frame)

    detected_texts = []
    normalized_concat = ""

    if results:
        for res in results:
            texts = res.get("rec_texts", [])
            scores = res.get("rec_scores", [])
            polys = res.get("dt_polys", [])

            for text, score, poly in zip(texts, scores, polys):
                if score < 0.5:
                    continue

                normalized = normalize_text(text)
                normalized_concat += normalized

                detected_texts.append({
                    "text": text,
                    "normalized": normalized,
                    "confidence": float(score)
                })

                # desenha box
                pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], True, (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    text,
                    tuple(pts[0][0]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

    # -------------------------
    # Encode imagem final
    # -------------------------
    annotated_b64 = image_to_base64(frame)

    return {
        "ok": True,
        "text_normalized": normalized_concat,
        "detections": detected_texts,
        "image_annotated_base64": annotated_b64
    }
