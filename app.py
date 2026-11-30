from pathlib import Path
import streamlit as st
import cv2
import numpy as np
from insightface.app import FaceAnalysis

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_ROOT = PROJECT_ROOT
MODEL_DIR = PROJECT_ROOT / "models" / "buffalo_l"


# ---------------------------------------
# Configuration
# ---------------------------------------

THRESHOLD = 0.50


# ---------------------------------------
# Load InsightFace
# ---------------------------------------

@st.cache_resource
def load_model():

    required_models = [
        "1k3d68.onnx",
        "2d106det.onnx",
        "det_10g.onnx",
        "genderage.onnx",
        "w600k_r50.onnx",
    ]

    missing_models = [
        name
        for name in required_models
        if not (MODEL_DIR / name).exists()
    ]

    if missing_models:
        raise FileNotFoundError(
            "Offline InsightFace model is incomplete.\n\n"
            "Missing files:\n"
            + "\n".join(missing_models)
            + f"\n\nExpected location:\n{MODEL_DIR}"
        )

    app = FaceAnalysis(
        name="buffalo_l",
        root=str(PROJECT_ROOT),
        providers=["CPUExecutionProvider"]
    )

    app.prepare(
        ctx_id=0,
        det_size=(640, 640)
    )

    return app

app = load_model()


# ---------------------------------------
# Helper functions
# ---------------------------------------

def get_embedding(face):

    embedding = face.embedding

    return embedding / np.linalg.norm(embedding)


def build_gallery(uploaded_files):

    gallery = {}
    skipped = []

    for uploaded_file in uploaded_files:

        file_bytes = np.asarray(
            bytearray(uploaded_file.read()),
            dtype=np.uint8
        )

        image = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        if image is None:
            skipped.append(
                f"{uploaded_file.name}: could not read image"
            )
            continue

        faces = app.get(image)

        if len(faces) != 1:

            skipped.append(
                f"{uploaded_file.name}: "
                f"expected 1 face, found {len(faces)}"
            )

            continue

        name = Path(uploaded_file.name).stem

        gallery[name] = get_embedding(faces[0])

    return gallery, skipped


def recognize_faces(image, gallery):

    faces = app.get(image)

    results = []

    for face in faces:

        embedding = get_embedding(face)

        best_name = "UNKNOWN"
        best_score = -1

        for name, reference_embedding in gallery.items():

            score = np.dot(
                embedding,
                reference_embedding
            )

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


def draw_results(image, results):

    output = image.copy()

    for result in results:

        x1, y1, x2, y2 = map(
            int,
            result["bbox"]
        )

        name = result["name"]
        score = result["score"]

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        label = f"{name} ({score:.2f})"

        cv2.putText(
            output,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    return output


# ---------------------------------------
# UI
# ---------------------------------------

st.title("Who Is in the Photo?")

st.write(
    "Upload reference images of known people and "
    "a group photo to identify who is present."
)


# ---------------------------------------
# Reference images
# ---------------------------------------

st.header("1. Reference Folder")

reference_files = st.file_uploader(
    "Select the reference folder",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files="directory",
    help="Select the folder containing one image per known person."
)


# ---------------------------------------
# Group photo
# ---------------------------------------

st.header("2. Group Photo")

group_file = st.file_uploader(
    "Upload the group photo",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=False
)


# ---------------------------------------
# Run recognition
# ---------------------------------------

if st.button("Recognize Faces"):

    if not reference_files:

        st.error(
            "Please upload at least one reference image."
        )

    elif group_file is None:

        st.error(
            "Please upload a group photo."
        )

    else:

        with st.spinner("Building reference gallery..."):

            gallery, skipped = build_gallery(
                reference_files
            )

        if not gallery:

            st.error(
                "No valid reference images were found."
            )

        else:

            st.success(
                f"Reference gallery created with "
                f"{len(gallery)} people."
            )

            if skipped:

                with st.expander(
                    "Reference images skipped"
                ):

                    for message in skipped:
                        st.write(message)

            # Read group photo

            group_bytes = np.asarray(
                bytearray(group_file.read()),
                dtype=np.uint8
            )

            group_image = cv2.imdecode(
                group_bytes,
                cv2.IMREAD_COLOR
            )

            # Recognize

            with st.spinner(
                "Detecting and recognizing faces..."
            ):

                results = recognize_faces(
                    group_image,
                    gallery
                )

            # Draw results

            output_image = draw_results(
                group_image,
                results
            )

            # ---------------------------------------
            # Results
            # ---------------------------------------

            st.header("3. Results")

            if not results:

                st.warning(
                    "No faces were detected in the group photo."
                )

            else:

                st.image(
                    cv2.cvtColor(
                        output_image,
                        cv2.COLOR_BGR2RGB
                    ),
                    caption="Recognition Result",
                    use_container_width=True
                )

                st.subheader(
                    f"Detected Faces: {len(results)}"
                )

                for i, result in enumerate(
                    results,
                    start=1
                ):

                    name = result["name"]
                    score = result["score"]

                    if name == "UNKNOWN":

                        st.warning(
                            f"Face {i}: UNKNOWN "
                            f"(similarity: {score:.4f})"
                        )

                    else:

                        st.success(
                            f"Face {i}: {name} "
                            f"(similarity: {score:.4f})"
                        )