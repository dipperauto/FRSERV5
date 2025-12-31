import time
from dataclasses import dataclass, field
from typing import Optional, List, Dict

from database import get_or_create_person_id, add_embedding
from svm_recognizer import SVMRecognizer

TRACK_TIMEOUT_SEC = 1.5

# probing (quando a pessoa volta)
PROBE_MAX_SEC = 2.5
PROBE_MIN_EMB = 8
PROBE_EVERY = 2
PROBE_MAX_EMB = 20

# coleta manual (quando você nomeia)
COLLECT_MAX_SEC = 10.0
COLLECT_EVERY = 2
COLLECT_MAX_EMB = 60


@dataclass
class TrackState:
    tid: int
    last_seen: float = field(default_factory=lambda: time.time())
    frame_count: int = 0

    locked_name: Optional[str] = None

    probing: bool = True
    probe_start: float = field(default_factory=lambda: time.time())
    probe_embs: List = field(default_factory=list)

    collecting: bool = False
    collect_start: float = 0.0
    collect_name: Optional[str] = None
    collect_embs: List = field(default_factory=list)


class TrackManager:
    def __init__(self):
        self.tracks: Dict[int, TrackState] = {}
        self.rec = SVMRecognizer()   # carrega face_svm.pkl se existir

    def touch(self, tid: int) -> TrackState:
        t = self.tracks.get(tid)
        if t is None:
            t = TrackState(tid=tid)
            self.tracks[tid] = t
        t.last_seen = time.time()
        t.frame_count += 1
        return t

    def label_track(self, tid: int, name: str):
        t = self.tracks.get(tid)
        if t is None:
            return
        name = name.strip()

        # trava imediatamente durante o track (fica perfeito)
        t.locked_name = name

        # coleta
        t.collecting = True
        t.collect_start = time.time()
        t.collect_name = name
        t.collect_embs = []

        # desliga probing
        t.probing = False
        t.probe_embs = []

    def update(self, t: TrackState, emb, ok: bool):
        if emb is None or not ok:
            return

        now = time.time()

        # 🟠 coleta manual
        if t.collecting:
            if (now - t.collect_start) > COLLECT_MAX_SEC:
                t.collecting = False
                return
            if len(t.collect_embs) < COLLECT_MAX_EMB and (t.frame_count % COLLECT_EVERY) == 0:
                t.collect_embs.append(emb)
            return

        # 🔵 travado: não reavalia
        if t.locked_name is not None:
            return

        # 🔍 probing: decide uma vez e trava
        if t.probing:
            if len(t.probe_embs) < PROBE_MAX_EMB and (t.frame_count % PROBE_EVERY) == 0:
                t.probe_embs.append(emb)

            time_up = (now - t.probe_start) >= PROBE_MAX_SEC
            enough = len(t.probe_embs) >= PROBE_MIN_EMB

            if time_up or enough:
                if len(t.probe_embs) > 0 and self.rec.ready():
                    probe_mean = sum(t.probe_embs) / float(len(t.probe_embs))
                    name, _info = self.rec.predict(probe_mean)
                    if name:
                        t.locked_name = name
                t.probing = False

    def finalize_expired(self):
        now = time.time()
        expired = [tid for tid, t in self.tracks.items() if (now - t.last_seen) > TRACK_TIMEOUT_SEC]

        for tid in expired:
            t = self.tracks.pop(tid)

            # salvamento + treino SVM
            if t.collect_name and t.collect_embs:
                pid = get_or_create_person_id(t.collect_name)
                for e in t.collect_embs:
                    add_embedding(pid, e)

                # re-treina o SVM a cada novo cadastro
                self.rec.rebuild_and_save()

    def label_and_color(self, t: TrackState):
        ORANGE = (0, 165, 255)
        BLUE = (255, 0, 0)
        GREEN = (0, 255, 0)

        if t.collecting and t.collect_name:
            return f"{t.collect_name} (coletando)", ORANGE

        if t.locked_name:
            return t.locked_name, BLUE

        # se o modelo não estiver pronto ainda
        if not self.rec.ready():
            return "Desconhecido (sem modelo)", GREEN

        return "Desconhecido", GREEN
