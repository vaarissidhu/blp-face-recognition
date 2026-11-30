import cv2
import numpy as np
from insightface.app import FaceAnalysis

app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)
app.prepare(ctx_id=0, det_size=(640, 640))


def get_embedding(path):
    image = cv2.imread(path)
    faces = app.get(image)

    if len(faces) != 1:
        raise ValueError(f"{path}: expected 1 face, found {len(faces)}")

    embedding = faces[0].embedding
    return embedding / np.linalg.norm(embedding)


e1 = get_embedding("person1_a.jpeg")
e2 = get_embedding("person1_b.jpg")
e3 = get_embedding("person2.jpeg")

same_person = np.dot(e1, e2)
different_person = np.dot(e1, e3)

print(f"Same person similarity:      {same_person:.4f}")
print(f"Different person similarity: {different_person:.4f}")