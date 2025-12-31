import os
import cv2
import numpy as np
from paddleocr import PaddleOCR

# ======================================================
# VARIÁVEIS DE AMBIENTE (ANTES DOS IMPORTS)
# ======================================================
os.environ["DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

print("[INFO] Inicializando PaddleOCR...")

# ======================================================
# OCR (API NOVA)
# ======================================================
ocr = PaddleOCR(
    ocr_version="PP-OCRv4",
    lang="en"
)

print("[OK] PaddleOCR inicializado")

# ======================================================
# WEBCAM
# ======================================================
cap = cv2.VideoCapture(3, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    raise RuntimeError("❌ Não foi possível abrir a câmera")

print("[OK] Webcam aberta")

# ======================================================
# LOOP PRINCIPAL
# ======================================================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # OCR
    results = ocr.predict(frame)

    if results:
        for res in results:
            texts = res.get("rec_texts", [])
            scores = res.get("rec_scores", [])
            polys = res.get("dt_polys", [])

            for text, score, poly in zip(texts, scores, polys):
                if score < 0.5:
                    continue

                # 🔧 CORREÇÃO DEFINITIVA AQUI
                pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))

                cv2.polylines(frame, [pts], True, (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"{text} ({score:.2f})",
                    tuple(pts[0][0]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

    cv2.imshow("OCR Camera (ESC para sair)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

# ======================================================
# FINALIZA
# ======================================================
cap.release()
cv2.destroyAllWindows()
print("[OK] Encerrado com sucesso")
