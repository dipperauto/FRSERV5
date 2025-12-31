import os
import numpy as np
import joblib
from database import load_dataset

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline


MODEL_PATH = "face_svm.pkl"

# Regras para "unknown"
MIN_SAMPLES_PER_CLASS = 10     # recomendado p/ estabilidade
SCORE_T = 0.20                 # quanto maior, mais exigente (ajuste fino)
MARGIN_T = 0.08                # separação mínima entre 1º e 2º


class SVMRecognizer:
    def __init__(self):
        self.pipe = None
        self.le = None
        self.ready_flag = False
        self.load_if_exists()

    def load_if_exists(self):
        if os.path.exists(MODEL_PATH):
            obj = joblib.load(MODEL_PATH)
            self.pipe = obj["pipe"]
            self.le = obj["le"]
            self.ready_flag = True

    def ready(self):
        return self.ready_flag and self.pipe is not None and self.le is not None

    def rebuild_and_save(self):
        """
        Re-treina do ZERO usando o banco (supervisionado).
        """
        X, y = load_dataset()
        if X is None or y is None or len(y) < 2:
            self.ready_flag = False
            return False, "Dataset vazio."

        # exige ao menos 2 classes e amostras suficientes
        counts = {}
        for name in y:
            counts[name] = counts.get(name, 0) + 1

        valid = [n for n, c in counts.items() if c >= MIN_SAMPLES_PER_CLASS]
        if len(valid) < 2:
            self.ready_flag = False
            return False, f"Precisa >=2 pessoas com >= {MIN_SAMPLES_PER_CLASS} embeddings cada."

        # filtra dataset para classes válidas
        idx = [i for i, name in enumerate(y) if name in valid]
        Xf = X[idx]
        yf = [y[i] for i in idx]

        le = LabelEncoder()
        y_enc = le.fit_transform(yf)

        # Pipeline: normaliza -> LinearSVC (multi-class)
        pipe = Pipeline([
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("svm", LinearSVC(C=1.0))
        ])

        pipe.fit(Xf, y_enc)

        joblib.dump({"pipe": pipe, "le": le}, MODEL_PATH)

        self.pipe = pipe
        self.le = le
        self.ready_flag = True
        return True, f"Treinado com {len(valid)} pessoas ({sum(counts[n] for n in valid)} embeddings)."

    def predict(self, emb: np.ndarray):
        """
        Retorna (name|None, info_dict)
        """
        if not self.ready():
            return None, {"reason": "model_not_ready"}

        emb = np.asarray(emb, dtype=np.float32).reshape(1, -1)

        # decision_function: maior = mais confiante (LinearSVC)
        scores = self.pipe.decision_function(emb)

        # binary vs multiclass
        if scores.ndim == 1:
            # 2 classes: scores shape (1,) ou (n_samples,)
            scores = np.vstack([-scores, scores]).T  # [neg,pos]

        scores = scores[0]
        best = int(np.argmax(scores))
        best_score = float(scores[best])

        # segundo melhor
        if len(scores) > 1:
            tmp = scores.copy()
            tmp[best] = -1e9
            second = int(np.argmax(tmp))
            second_score = float(tmp[second])
        else:
            second_score = -1e9

        margin = best_score - second_score

        # regra de unknown
        if best_score < SCORE_T or margin < MARGIN_T:
            return None, {"best_score": best_score, "margin": margin}

        name = self.le.inverse_transform([best])[0]
        return name, {"best_score": best_score, "margin": margin}
