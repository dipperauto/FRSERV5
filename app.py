import cv2
import time
import random
import base64
import numpy as np
import logging
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, JSONResponse
from insightface.app import FaceAnalysis
from sklearn.metrics.pairwise import cosine_similarity

# =========================================================
# LOGGING
# =========================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger("FacialSER")

# =========================================================
# CONFIGURAÇÕES
# =========================================================
VIDEO_SOURCE = 3

TRAIN_TIME_SEC = 5.0
TRACK_LOST_SEC = 1.0
IOU_MIN = 0.3

SIM_THRESHOLD = 0.35
MIN_HITS = 3
HOLD_FRAMES = 15

# =========================================================
# FASTAPI
# =========================================================
app = FastAPI(title="FacialSER – Reconhecimento + API")

# =========================================================
# INSIGHTFACE
# =========================================================
face_app = FaceAnalysis(
    name="buffalo_l",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)
face_app.prepare(ctx_id=0, det_size=(640, 640))

# =========================================================
# ESTADOS GLOBAIS
# =========================================================
known_faces = {}          # pid -> list[embeddings]
identity_memory = {}      # bbox -> {pid, hits, hold}

last_faces_snapshot = []  # retorno da API
last_timestamp = 0.0

# =========================================================
# UTILIDADES
# =========================================================
def normalize(emb):
    return emb / np.linalg.norm(emb)


def gen_id():
    while True:
        pid = str(random.randint(10000, 99999))
        if pid not in known_faces:
            return pid


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1)
    ub = (bx2 - bx1) * (by2 - by1)
    return inter / (ua + ub - inter + 1e-9)


def encode_face(frame, bbox):
    x1, y1, x2, y2 = bbox
    face = frame[y1:y2, x1:x2]
    if face.size == 0:
        return None
    _, buf = cv2.imencode(".jpg", face)
    return base64.b64encode(buf).decode("utf-8")

# =========================================================
# MATCHING
# =========================================================
def recognize_raw(emb):
    best_pid, best_sim = None, -1.0
    for pid, embs in known_faces.items():
        sim = float(np.max(cosine_similarity([emb], embs)))
        if sim > best_sim:
            best_sim, best_pid = sim, pid
    return best_pid if best_sim >= SIM_THRESHOLD else None


def recognize_stable(key, emb):
    mem = identity_memory.get(key, {"pid": None, "hits": 0, "hold": 0})
    pid = recognize_raw(emb)

    if pid:
        mem["hits"] = mem["hits"] + 1 if pid == mem["pid"] else 1
        mem["pid"] = pid
        if mem["hits"] >= MIN_HITS:
            mem["hold"] = HOLD_FRAMES
    else:
        mem["hold"] = max(0, mem["hold"] - 1)
        if mem["hold"] == 0:
            mem["pid"], mem["hits"] = None, 0

    identity_memory[key] = mem
    return mem["pid"]

# =========================================================
# TREINO
# =========================================================
class Candidate:
    def __init__(self, bbox):
        self.bbox = bbox
        self.first = time.time()
        self.last = time.time()

    def age(self):
        return time.time() - self.first

    def lost(self):
        return time.time() - self.last > TRACK_LOST_SEC


class Training:
    def __init__(self, pid, bbox):
        self.pid = pid
        self.bbox = bbox
        self.start = time.time()
        self.last = time.time()
        self.embs = []

    def finished(self):
        return time.time() - self.start >= TRAIN_TIME_SEC

    def lost(self):
        return time.time() - self.last > TRACK_LOST_SEC


training = None
candidates = []

# =========================================================
# STREAM
# =========================================================
def gen_frames():
    global training, candidates, last_faces_snapshot, last_timestamp

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    log.info("[APP] Webcam aberta")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = face_app.get(frame)
        detections = []
        snapshot = []

        # ---------------------------
        # DETECÇÃO + RECONHECIMENTO
        # ---------------------------
        for f in faces:
            bbox = tuple(map(int, f.bbox))
            emb = normalize(f.embedding)

            is_training_face = training and iou(training.bbox, bbox) >= IOU_MIN
            pid = None if is_training_face else recognize_stable(bbox, emb)

            detections.append({
                "bbox": bbox,
                "emb": emb,
                "pid": pid,
                "is_training": is_training_face
            })

            if pid:
                snapshot.append({
                    "person_id": pid,
                    "bbox": bbox,
                    "face_base64": encode_face(frame, bbox)
                })

        # ---------------------------
        # ATUALIZA CANDIDATOS
        # ---------------------------
        for d in detections:
            if d["pid"] or d["is_training"]:
                continue

            matched = False
            for c in candidates:
                if iou(c.bbox, d["bbox"]) >= IOU_MIN:
                    c.bbox = d["bbox"]
                    c.last = time.time()
                    matched = True
                    break

            if not matched:
                candidates.append(Candidate(d["bbox"]))

        candidates = [c for c in candidates if not c.lost()]

        # ---------------------------
        # TREINO ATIVO
        # ---------------------------
        if training:
            best, best_iou = None, 0.0
            for d in detections:
                if d["pid"]:
                    continue
                v = iou(training.bbox, d["bbox"])
                if v > best_iou:
                    best_iou, best = v, d

            if best and best_iou >= IOU_MIN:
                training.bbox = best["bbox"]
                training.last = time.time()
                training.embs.append(best["emb"])

                if training.finished():
                    known_faces[training.pid] = training.embs.copy()
                    identity_memory.clear()
                    candidates.clear()
                    log.info(f"[TRAIN SUCCESS] ID={training.pid}")
                    training = None
                else:
                    x1, y1, x2, y2 = training.bbox
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                    cv2.putText(
                        frame,
                        f"TRAINING {training.pid}",
                        (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2
                    )
            elif training.lost():
                log.warning(f"[TRAIN ABORT] ID={training.pid}")
                training = None

        # ---------------------------
        # INICIA NOVO TREINO
        # ---------------------------
        if training is None and candidates:
            candidates.sort(key=lambda c: c.age(), reverse=True)
            c = candidates.pop(0)
            training = Training(gen_id(), c.bbox)
            log.info(f"[TRAIN START] ID={training.pid}")

        # ---------------------------
        # DESENHA ROSTOS CONHECIDOS (VERDE)
        # ---------------------------
        for d in detections:
            if d["pid"]:
                if training and iou(training.bbox, d["bbox"]) >= IOU_MIN:
                    continue
                x1, y1, x2, y2 = d["bbox"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    d["pid"],
                    (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

        last_faces_snapshot = snapshot
        last_timestamp = time.time()

        ret, buf = cv2.imencode(".jpg", frame)
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            buf.tobytes() +
            b"\r\n"
        )

    cap.release()

# =========================================================
# ENDPOINTS
# =========================================================
@app.get("/video")
def video():
    return StreamingResponse(
        gen_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/faces")
def faces():
    return JSONResponse({
        "timestamp": last_timestamp,
        "faces": last_faces_snapshot
    })
