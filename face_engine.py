from insightface.app import FaceAnalysis

app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=(640, 640))

def detect_faces(frame):
    faces_out = []
    faces = app.get(frame)

    print(f"[FACE_ENGINE] detect_faces encontrou {len(faces)} rosto(s)")

    for f in faces:
        x1, y1, x2, y2 = map(int, f.bbox)
        emb = f.normed_embedding

        faces_out.append({
            "bbox": (x1, y1, x2, y2),
            "emb": emb
        })

    return faces_out
