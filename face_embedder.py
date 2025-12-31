import cv2
import numpy as np
from insightface.app import FaceAnalysis

face_app = FaceAnalysis(
    name="buffalo_l",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)
face_app.prepare(ctx_id=0, det_size=(640, 640))


def crop_with_pad(frame, x1, y1, x2, y2, pad_ratio=0.35):
    h, w = frame.shape[:2]
    bw, bh = (x2 - x1), (y2 - y1)
    pad = int(pad_ratio * max(bw, bh))

    x1p = max(0, x1 - pad)
    y1p = max(0, y1 - pad)
    x2p = min(w, x2 + pad)
    y2p = min(h, y2 + pad)
    return frame[y1p:y2p, x1p:x2p]


def _lap_var(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def extract_embedding(face_bgr: np.ndarray):
    """
    Retorna (emb, ok)
    """
    if face_bgr is None or face_bgr.size == 0:
        return None, False

    # gate anti-emb ruim (CCTV)
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    if _lap_var(gray) < 35:
        return None, False

    # normaliza tamanho
    face_bgr = cv2.resize(face_bgr, (256, 256), interpolation=cv2.INTER_LINEAR)

    faces = face_app.get(face_bgr)
    if not faces:
        return None, False

    best = max(
        faces,
        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
    )
    emb = best.embedding
    if emb is None:
        return None, False
    return emb.astype(np.float32), True
