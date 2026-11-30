# Research

## 1. Problem framing

The task is an offline, open-set face identification problem:

-   a folder supplies one reference image for each known person;
-   the filename supplies the person's identity;
-   a separate group photo contains known and potentially unknown
    people;
-   every detected face must receive either a known identity or
    `UNKNOWN`.

The important distinction is that this is not only face detection. The
system must detect multiple faces, represent them in a comparable
feature space, perform 1:N matching against a local gallery, and reject
sufficiently poor matches.

## 2. Options considered

### Option A --- DeepFace

DeepFace was considered because it provides a high-level interface
around face recognition models and because it was already familiar from
previous experimentation.

**Advantages** - familiar Python API; - straightforward verification
experiments; - multiple model/back-end choices.

**Rejected as the primary implementation because** - the task is
naturally a gallery-based 1:N identification pipeline; - explicit
embedding extraction and local gallery management make the system
reasoning clearer; - the team wanted a direct detection + embedding
workflow rather than hiding the core matching step behind a higher-level
verification API.

DeepFace remains a useful fallback/prototyping option.

### Option B --- InsightFace

InsightFace was selected.

**Why** - provides local face detection and recognition models; -
exposes embeddings directly; - supports a clear gallery-to-query
cosine-similarity pipeline; - works with ONNX Runtime locally; -
`buffalo_l` provides the required detection and recognition
components; - the workflow is easy to explain during the live interview.

The selected runtime uses:

``` text
InsightFace FaceAnalysis
        +
buffalo_l
        +
ONNX Runtime CPU
        +
OpenCV
        +
NumPy cosine similarity
```

### Option C --- Cloud/hosted face recognition APIs

Cloud APIs were rejected immediately because the brief explicitly
requires the solution to work fully offline at runtime and prohibits
online APIs/hosted services.

### Option D --- Train a custom face-recognition model

Training a model from the small task-specific gallery would add
unnecessary complexity and would not be a sensible use of the available
data. The task is better addressed by using an established pretrained
face representation model and performing local gallery matching.

## 3. Recognition approach

### Detection

The application first detects every face in an image using the
InsightFace pipeline.

### Embedding

Each detected face is converted into a 512-dimensional embedding.

### Normalization

Embeddings are L2-normalized.

### Matching

For a query embedding `q` and a normalized reference embedding `r`:

``` text
similarity(q, r) = q · r
```

Because both vectors have unit norm, the dot product is cosine
similarity.

For every detected face, the system evaluates all reference embeddings
and keeps the highest score.

### Unknown rejection

The best match is accepted only when:

``` text
best_similarity >= 0.50
```

Otherwise:

``` text
UNKNOWN
```

The threshold is an explicit open-set decision rather than simply
assigning every detected face to the closest reference person.

## 4. Why ArcFace-style embeddings are appropriate

ArcFace describes an additive angular-margin approach for learning
highly discriminative face representations. Its geometric interpretation
is based on angular/geodesic separation on a normalized hypersphere.

The project does not train ArcFace itself. It uses InsightFace's
pretrained recognition model to obtain embeddings and then performs the
application-level gallery matching locally.

Reference:

-   ArcFace paper:
    https://openaccess.thecvf.com/content_CVPR_2019/html/Deng_ArcFace_Additive_Angular_Margin_Loss_for_Deep_Face_Recognition_CVPR_2019_paper.html

## 5. Offline/runtime research

InsightFace's model documentation states that the packaged model files
are stored under a local model root, with the default root being
`~/.insightface`, and that model packs such as `buffalo_l` can be loaded
through `FaceAnalysis`.

For this project, relying on the default cache was not sufficient for
the submission requirement because a fresh installation could trigger
model acquisition.

Therefore the model pack was copied into:

``` text
models/buffalo_l/
```

and the application was changed to load the project-local model root and
fail clearly if required model files are missing.

This separates **installation/setup** from **runtime execution**: the
demo does not need internet access.

References:

-   InsightFace model usage:
    https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md
-   InsightFace model zoo:
    https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md
-   InsightFace model release:
    https://github.com/deepinsight/insightface/releases

## 6. Data used during development

The task brief explicitly permits public data and does not provide a
dataset.

Development validation used:

-   publicly available individual reference images;
-   a real group photo containing the reference person Vaaris and people
    outside the reference gallery.

The test was not constructed by generating synthetic group photographs
solely to obtain additional positive/negative examples.

The final live demo is expected to use the placement team's unseen data.

## 7. Model/licensing note

InsightFace's current documentation distinguishes between the Python
library license and the pretrained model terms.

-   InsightFace Python library: MIT License.
-   Pretrained models provided by InsightFace: non-commercial research
    purposes only.

This distinction is recorded because the pretrained model is a
dependency of the submitted application.

## 8. What was not pursued

### Multiple reference images per identity

The brief specifies one image per known person, so the implementation
keeps one embedding per filename/identity.

### Complex threshold calibration

The available real validation set is intentionally small. Rather than
manufacturing additional group photos, the current implementation keeps
the threshold configurable and records the observed validation result. A
production biometric system would require a much broader evaluation set.

### Cloud inference

Not compatible with the task's offline requirement.

### Custom training

Not justified by the task data or time constraints.

## Sources

1.  InsightFace Model Zoo ---
    https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md
2.  InsightFace model usage ---
    https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md
3.  InsightFace model releases ---
    https://github.com/deepinsight/insightface/releases
4.  Deng et al., *ArcFace: Additive Angular Margin Loss for Deep Face
    Recognition*, CVPR 2019 ---
    https://openaccess.thecvf.com/content_CVPR_2019/html/Deng_ArcFace_Additive_Angular_Margin_Loss_for_Deep_Face_Recognition_CVPR_2019_paper.html
