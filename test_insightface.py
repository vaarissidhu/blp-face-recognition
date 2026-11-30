import cv2
import numpy as np
from insightface.app import FaceAnalysis

IMAGE_PATH = "test.jpeg"

print("Loading InsightFace...")

app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

app.prepare(ctx_id=0, det_size=(640, 640))

print("Model loaded.")

# Load image
image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(f"Could not read {IMAGE_PATH}")

# Detect faces and generate embeddings
faces = app.get(image)

print(f"\nFaces detected: {len(faces)}")

for i, face in enumerate(faces):
    print(f"\nFace {i + 1}")

    print("Bounding box:", face.bbox)
    print("Detection score:", face.det_score)

    embedding = face.embedding

    print("Embedding shape:", embedding.shape)
    print("Embedding dimension:", len(embedding))

    # Normalize the embedding
    normalized_embedding = embedding / np.linalg.norm(embedding)

    print(
        "Normalized embedding norm:",
        np.linalg.norm(normalized_embedding)
    )

# Draw detections
output = app.draw_on(image, faces)

cv2.imwrite("output.jpeg", output)

print("\nSaved annotated image as output.jpeg")