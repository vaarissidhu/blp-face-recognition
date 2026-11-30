# Who Is in the Photo?

Take-home Task A --- offline face identification for a group photo.

## What it does

The application lets a user:

1.  Select a reference folder containing one image per known person.
2.  Use each reference filename as that person's identity.
3.  Upload one group photo.
4.  Detect every face in the group photo.
5.  Match each detected face against the reference gallery.
6.  Label a face with the best matching known identity when its
    similarity is above the configured threshold; otherwise label it
    `UNKNOWN`.
7.  View the annotated photo and a results list with similarity scores.

The intended task input is approximately 50 reference people and a group
photo of approximately 10 people.

## Key design constraints

-   **Offline at runtime:** no web APIs, hosted inference, cloud
    services, or network calls are required during recognition.
-   **Local inference:** InsightFace runs with ONNX Runtime using the
    CPU execution provider.
-   **Open-set recognition:** a detected face is not forced to match a
    reference person; it can be returned as `UNKNOWN`.
-   **Filename-based identities:** `Priya Sharma.jpg` becomes the
    identity `Priya Sharma`.
-   **Simple UI:** Streamlit provides the upload and result interface.

## Architecture at a glance

``` text
Reference folder
      |
      v
Read one image per person
      |
      v
Face detection + embedding
      |
      v
Local reference gallery
      |
      |                         Group photo
      |                              |
      |                              v
      |                       Face detection
      |                              |
      |                              v
      |                       Face embeddings
      |                              |
      +------------------------------+
                                     |
                                     v
                         Cosine similarity search
                                     |
                           +---------+---------+
                           |                   |
                    score >= 0.50        score < 0.50
                           |                   |
                      Known name           UNKNOWN
                           |                   |
                           +---------+---------+
                                     |
                                     v
                         Annotated image + list
```

The required architecture diagram is also provided separately in the
repository as an Archify export/screenshot.

## Project structure

```text
.
├── app.py
├── core_pipeline.py
├── models/
│   └── buffalo_l/
│       ├── 1k3d68.onnx
│       ├── 2d106det.onnx
│       ├── det_10g.onnx
│       ├── genderage.onnx
│       └── w600k_r50.onnx
├── architecture.html
├── AI_CHAT_HISTORY.pdf
├── AI_COLLAB.md
├── ARCHITECTURE.md
├── README.md
├── RESEARCH.md
├── requirements.txt
├── similarity_test.py
├── skills-lock.json
├── test_insightface.py
├── .gitattributes
└── .gitignore

## Requirements

-   Python 3.11
-   Streamlit
-   InsightFace
-   ONNX Runtime
-   OpenCV
-   NumPy

The application is intended to run with the CPU execution provider, so
no GPU is required.

## Installation

Create a clean Python environment:

``` bash
conda create -n blp-face python=3.11 -y
conda activate blp-face
```

Install the Python dependencies:

``` bash
pip install insightface onnxruntime opencv-python numpy streamlit
```

The project includes the required `buffalo_l` model files under
`models/buffalo_l/`.

**Important:** the pretrained InsightFace model files are distributed
under InsightFace's stated non-commercial research-use terms. See
`RESEARCH.md` for provenance and licensing notes.

## Running the application

From the project directory:

``` bash
streamlit run app.py
```

The application opens a local Streamlit page.

### Reference folder

Select a folder containing one image per known person, for example:

``` text
reference/
├── Priya Sharma.jpg
├── Rahul Singh.jpg
├── Vaaris.jpg
└── ...
```

The filename, without the extension, becomes the identity.

### Group photo

Upload the group photo separately and click **Recognize Faces**.

The application shows:

-   the annotated group photo;
-   the number of detected faces;
-   the identity assigned to each face;
-   the cosine similarity score;
-   `UNKNOWN` when the score is below the configured threshold.

## Recognition method

The application uses InsightFace's `buffalo_l` model pack for local face
detection and recognition. Each detected face is represented by a
normalized embedding. Because both the gallery and query embeddings are
normalized, their dot product is cosine similarity.

The current initial decision threshold is:

``` text
0.50
```

This threshold was kept deliberately simple while validating the
end-to-end system. The development test produced a strong separation in
the available real test case: Vaaris matched at 0.8451 while the three
people outside the reference gallery were below the threshold.

The threshold is intentionally configurable in the code rather than
treated as a universal biometric standard.

## Offline verification

The application was tested with Wi-Fi disabled. Recognition continued to
work after the model pack had been made project-local.

A stronger cache-independence check was also performed: the normal
`~/.insightface/models/buffalo_l` cache was temporarily removed from the
runtime path while the project-local model copy was used. The
application continued to detect faces, generate embeddings, and produce
recognition results without internet access.

Runtime inference therefore does not depend on an online API or hosted
service.

## Development validation

The validation used real images rather than synthetic group-photo
construction.

The available real group photo contained:

-   Vaaris, who was present in the reference gallery;
-   people who were not in the reference gallery.

The system correctly recognized Vaaris from a different image with
similarity `0.8451` and rejected the other detected people as `UNKNOWN`.

No synthetic group photos were created solely to manufacture additional
test cases.

## Limitations

-   The current gallery assumes one usable face per reference image.
-   The current implementation uses one reference image per person,
    matching the task brief.
-   Recognition quality can vary with extreme pose, occlusion, blur,
    very small faces, or poor lighting.
-   The threshold is a practical application parameter and would require
    broader evaluation for a production biometric system.
-   The demo is designed for the take-home task rather than production
    deployment.

## Research and design decisions

See:

-   `RESEARCH.md` --- alternatives considered and why the selected
    approach was used.
-   `ARCHITECTURE.md` --- system architecture and trade-offs.
-   `AI_COLLAB.md` --- AI-assisted decisions, steering, and evidence.

## Model provenance

The application uses InsightFace's `buffalo_l` pretrained model pack
locally. The model files are bundled for offline execution. InsightFace
states that its pretrained models are available for non-commercial
research purposes only; the Python package itself is MIT licensed. See
the official links recorded in `RESEARCH.md`.

## Task selected

**Take-home Task A --- Who Is in the Photo?**
