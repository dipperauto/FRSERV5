import time
import logging
from database import create_person_without_name, add_embedding
from recognizer import FaceRecognizer

# =========================
# CONFIG
# =========================
TRAIN_TIME = 8          # <<< teste com 5s (depois você volta pra 3s)
MIN_SAMPLES = 6
IOU_THRESHOLD = 0.5
PROGRESS_EVERY = 0.5      # log de progresso a cada 0.5s (não spamma demais)

# =========================
# LOGGER (aparece no uvicorn)
# =========================
logger = logging.getLogger("facialser.collect")
if not logger.handlers:
    h = logging.StreamHandler()
    fmt = logging.Formatter("[%(levelname)s] %(message)s")
    h.setFormatter(fmt)
    logger.addHandler(h)
logger.setLevel(logging.INFO)


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)

    inter = iw * ih
    area_a = max(0, (ax2 - ax1)) * max(0, (ay2 - ay1))
    area_b = max(0, (bx2 - bx1)) * max(0, (by2 - by1))

    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


class AutoCollectSession:
    def __init__(self, bbox):
        self.start = time.time()
        self.last_progress = 0.0
        self.bbox = bbox
        self.embeddings = []
        self.frames_seen = 0

    def elapsed(self) -> float:
        return time.time() - self.start

    def remaining(self) -> float:
        return max(0.0, TRAIN_TIME - self.elapsed())

    def expired(self) -> bool:
        return self.elapsed() >= TRAIN_TIME

    def valid(self) -> bool:
        return len(self.embeddings) >= MIN_SAMPLES

    def add(self, emb, bbox):
        self.embeddings.append(emb)
        self.bbox = bbox
        self.frames_seen += 1

    def should_log_progress(self) -> bool:
        e = self.elapsed()
        if (e - self.last_progress) >= PROGRESS_EVERY:
            self.last_progress = e
            return True
        return False


class CollectManager:
    def __init__(self):
        self.active = None
        self.recognizer = FaceRecognizer()

    def _log_state(self, prefix: str, extra: str = ""):
        if self.active is None:
            logger.info(f"{prefix} sem sessão ativa. {extra}")
        else:
            logger.info(
                f"{prefix} t={self.active.elapsed():.2f}s "
                f"rest={self.active.remaining():.2f}s "
                f"amostras={len(self.active.embeddings)} "
                f"frames={self.active.frames_seen} "
                f"{extra}"
            )

    def update(self, faces):
        """
        faces: list of dicts:
          - bbox: (x1,y1,x2,y2)
          - emb: embedding
        Retorna bbox em coleta (laranja) ou None
        """

        # ==========================
        # INÍCIO AUTOMÁTICO
        # ==========================
        if self.active is None:
            if not faces:
                return None

            f0 = faces[0]
            self.active = AutoCollectSession(f0["bbox"])
            self.active.add(f0["emb"], f0["bbox"])

            self._log_state("[TRAIN START]", extra="(iniciou no primeiro rosto detectado)")
            return f0["bbox"]

        # ==========================
        # SESSÃO ATIVA: se não tem faces -> interrompe
        # ==========================
        if not faces:
            self._log_state("[TRAIN ABORT]", extra="motivo=nenhum_rosto_no_frame")
            self.active = None
            return None

        # ==========================
        # SESSÃO ATIVA: achar melhor match por IoU
        # ==========================
        best_face = None
        best_iou = 0.0

        for f in faces:
            v = iou(self.active.bbox, f["bbox"])
            if v > best_iou:
                best_iou = v
                best_face = f

        # ==========================
        # perdeu tracking -> interrompe
        # ==========================
        if best_face is None or best_iou < IOU_THRESHOLD:
            self._log_state("[TRAIN ABORT]", extra=f"motivo=perdeu_tracking best_iou={best_iou:.2f}")
            self.active = None
            return None

        # ==========================
        # continua coleta
        # ==========================
        self.active.add(best_face["emb"], best_face["bbox"])

        if self.active.should_log_progress():
            self._log_state("[TRAIN PROGRESS]", extra=f"best_iou={best_iou:.2f}")

        # ==========================
        # finaliza por tempo
        # ==========================
        if self.active.expired():
            if self.active.valid():
                pid = create_person_without_name()
                saved = 0

                logger.info(f"[TRAIN SAVE] criando ID={pid} e salvando embeddings...")
                for emb in self.active.embeddings:
                    add_embedding(pid, emb)
                    saved += 1

                # recarrega imediatamente para o ID aparecer azul no próximo frame
                self.recognizer.reload()

                logger.info(
                    f"[TRAIN SUCCESS] ID={pid} salvo com sucesso "
                    f"(embeddings={saved}, tempo={self.active.elapsed():.2f}s)"
                )
            else:
                self._log_state("[TRAIN INVALID]", extra="motivo=poucas_amostras")

            self.active = None
            return None

        return best_face["bbox"]

    def is_collecting(self):
        return self.active is not None
