# Architecture

## System overview

The application is a local Streamlit interface around a deterministic
recognition pipeline.

``` text
+-----------------------+
|   Streamlit UI        |
|                       |
| Reference folder      |
| Group photo upload    |
+-----------+-----------+
            |
            v
+-----------------------+
| Reference Gallery     |
|                       |
| Read each image       |
| Detect exactly 1 face |
| Extract embedding     |
| Filename -> identity  |
+-----------+-----------+
            |
            | local embeddings
            |
            v
+-----------------------+       +----------------------+
| Recognition Pipeline  | <-----| Group photo          |
|                       |       | upload               |
| Detect all faces      |       +----------------------+
| Extract embeddings    |
| Normalize embeddings  |
| Compare against       |
| reference gallery     |
+-----------+-----------+
            |
            v
+-----------------------+
| Open-set decision     |
|                       |
| Best score >= 0.50    |
|       -> known name   |
|                       |
| Best score < 0.50     |
|       -> UNKNOWN      |
+-----------+-----------+
            |
            v
+-----------------------+
| Results               |
|                       |
| Annotated photo       |
| Detected-face list    |
| Similarity scores     |
+-----------------------+

All inference components are local:
Streamlit -> InsightFace -> ONNX Runtime CPU -> local ONNX models
```

## Runtime components

### Streamlit

Provides the user-facing workflow:

1.  select the reference folder;
2.  upload the group photo;
3.  run recognition;
4.  view the annotated result and result list.

### Reference gallery builder

Each reference image is read from the selected folder.

The filename without its extension becomes the identity. The current
task-specific assumption is exactly one usable face per reference image.

The resulting gallery is an in-memory mapping:

``` text
identity -> normalized face embedding
```

### InsightFace / buffalo_l

The local `buffalo_l` model pack supplies face detection and recognition
components.

The application uses the CPU execution provider so the demo does not
depend on a GPU.

### Matcher

For each detected group-photo face, the system computes similarity
against every reference embedding and selects the highest score.

### Unknown decision

The matcher does not force an identity. A fixed configurable threshold
is applied after finding the best candidate.

## Data flow

``` text
Reference image
    |
    v
Face detection
    |
    v
512-D embedding
    |
    v
L2 normalization
    |
    v
Gallery: {name: embedding}


Group photo
    |
    v
Multi-face detection
    |
    v
Embedding for each face
    |
    v
L2 normalization
    |
    v
Cosine similarity against gallery
    |
    v
Highest-scoring candidate
    |
    +---- score >= 0.50 ---> known identity
    |
    +---- score < 0.50 ----> UNKNOWN
```

## Offline boundary

There is no runtime network dependency.

``` text
                 OFFLINE APPLICATION
+------------------------------------------------------+
|                                                      |
|  Streamlit UI                                       |
|       |                                              |
|  Python application                                  |
|       |                                              |
|  InsightFace / ONNX Runtime                          |
|       |                                              |
|  models/buffalo_l/*.onnx                             |
|       |                                              |
|  Local images + in-memory embeddings                 |
|                                                      |
+------------------------------------------------------+
                 X No cloud API
                 X No hosted inference
                 X No runtime internet
```

The project-local model directory is deliberate. The application checks
that the required model files exist before initializing the model so a
missing offline dependency is reported explicitly instead of being
silently treated as an opportunity to download a model.

## Trade-offs

### InsightFace instead of DeepFace

**Chosen:** InsightFace.

**Gave up:** some of the convenience of a higher-level face-recognition
API.

**Why:** the assignment is naturally expressed as detection -\>
embedding -\> gallery matching -\> unknown rejection. InsightFace
exposes the embeddings directly and keeps this reasoning visible.

### One embedding per reference image

**Chosen:** one reference image per person.

**Gave up:** robustness that could come from multiple reference images
per identity.

**Why:** the task brief explicitly specifies one photo per person.
Keeping the implementation aligned with the input contract also makes
the system easier to explain.

### Fixed threshold

**Chosen:** configurable threshold starting at `0.50`.

**Gave up:** more elaborate score calibration or a learned decision
rule.

**Why:** the available real validation data is small and the goal was to
avoid manufacturing synthetic tests. The threshold is therefore kept
explicit and easy to revise if unseen demo data exposes an issue.

### CPU inference

**Chosen:** ONNX Runtime CPU execution provider.

**Gave up:** potential GPU acceleration.

**Why:** the application must run on the candidate's own laptop and the
tested CPU pipeline is sufficient for the task scale.

### Local bundled model

**Chosen:** project-local `buffalo_l` model files.

**Gave up:** the convenience of automatic model acquisition through the
default InsightFace cache.

**Why:** a fresh offline runtime must not depend on internet access or a
previously populated user cache.

## Architecture diagram provenance

The task brief specifically asks for the architecture diagram to be made
with Archify.

The repository contains the actual Archify-generated HTML artifact as:

architecture.html

The artifact was generated from the actual project repository/codebase and copied byte-for-byte into the project. It should be treated as the source of truth for the visual architecture diagram.

Archify project:
https://github.com/tt-a1i/archify
