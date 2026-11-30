import cv2
import numpy as np
from pathlib import Path
from insightface.app import FaceAnalysis

GALLERY_DIR = "gallery"
GROUP_IMAGE = "group_photo.jpeg"

# Temporary threshold — we will tune this later.
THRESHOLD = 0.50


# Load InsightFace
app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)
app.prepare(ctx_id=0, det_size=(640, 640))


def get_embedding(face):
    embedding = face.embedding
    return embedding / np.linalg.norm(embedding)


def build_gallery():
    gallery = {}

    for image_path in Path(GALLERY_DIR).iterdir():

        if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not read: {image_path.name}")
            continue

        faces = app.get(image)

        if len(faces) != 1:
            print(
                f"Skipping {image_path.name}: "
                f"expected 1 face, found {len(faces)}"
            )
            continue

        name = image_path.stem
        gallery[name] = get_embedding(faces[0])

        print(f"Added: {name}")

    return gallery


def recognize_faces(image, gallery):

    faces = app.get(image)
    results = []

    for face in faces:

        embedding = get_embedding(face)

        best_name = "UNKNOWN"
        best_score = -1

        for name, reference_embedding in gallery.items():

            score = np.dot(embedding, reference_embedding)

            if score > best_score:
                best_score = score
                best_name = name

        if best_score < THRESHOLD:
            best_name = "UNKNOWN"

        results.append({
            "name": best_name,
            "score": best_score,
            "bbox": face.bbox
        })

    return results


# -----------------------------
# Build gallery
# -----------------------------

print("\nBuilding gallery...")
gallery = build_gallery()

print(f"\nGallery contains {len(gallery)} people.")


# -----------------------------
# Process group photo
# -----------------------------

image = cv2.imread(GROUP_IMAGE)

if image is None:
    raise FileNotFoundError(f"Could not read {GROUP_IMAGE}")

results = recognize_faces(image, gallery)


# -----------------------------
# Print results
# -----------------------------

print("\nRecognition results:")

for i, result in enumerate(results, start=1):

    print(
        f"Face {i}: "
        f"{result['name']} "
        f"(similarity: {result['score']:.4f})"
    )


# -----------------------------
# Draw results
# -----------------------------

for result in results:

    x1, y1, x2, y2 = map(int, result["bbox"])

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    label = f"{result['name']} ({result['score']:.2f})"

    cv2.putText(
        image,
        label,
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )


cv2.imwrite("recognition_result.jpg", image)

print("\nSaved result to recognition_result.jpg")