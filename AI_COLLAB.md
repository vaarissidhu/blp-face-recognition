# AI Collaboration

This project was developed with AI as a collaborator. The important part
of the collaboration was not asking AI to produce a finished solution
blindly; decisions were discussed, tested, and changed based on the task
constraints and observed results.

The following records the main decisions, what AI suggested, what I
decided, and the evidence used.

## Decision 1: Choose Task A

**AI suggested:** Compare Task A (face identification) and Task B
(missing PCB components), including implementation risk and live-demo
risk.

**I decided:** Choose Task A.

**Why:** I had relevant prior face-recognition experience, Task A had a
clearer MVP path, and the live demo risk was lower. Task B would depend
heavily on image registration/alignment and could be more sensitive to
unseen image conditions.

**Evidence:** The assignment brief judges the live demo on unseen data,
system design, research, UI/UX, AI collaboration, and Git history. Task
A allowed these to be addressed without introducing a high-risk
registration pipeline.

## Decision 2: Treat the problem as open-set identification

**AI suggested:** Do not simply use a face-recognition API that always
returns the closest person. Build an explicit gallery -\> embedding -\>
similarity -\> UNKNOWN pipeline.

**I decided:** Use explicit open-set matching.

**Why:** The brief explicitly says people outside the folder must be
marked `unknown`.

**Evidence:** A real group photo contained Vaaris plus people outside
the reference folder. The implementation returned Vaaris at `0.8451` and
rejected the other detected people as `UNKNOWN`.

## Decision 3: Choose InsightFace for the core recognition pipeline

**AI suggested:** InsightFace was a better fit than making DeepFace the
core because the task is 1:N identification and the application needs
explicit embeddings.

**I decided:** Use InsightFace with `buffalo_l`.

**Why:** It exposes a direct detection/embedding workflow and keeps the
matching logic transparent.

**Evidence:** A local test successfully detected a face, produced a
512-dimensional embedding, and normalized it to unit norm.

## Decision 4: Use CPU inference

**AI suggested:** Use the CPU execution provider initially to reduce
variables and keep the application laptop-friendly.

**I decided:** Use `CPUExecutionProvider`.

**Why:** The assignment requires the application to run on the
candidate's laptop and does not require GPU infrastructure.

**Evidence:** The full pipeline ran successfully on the MacBook without
a GPU and later worked with Wi-Fi disabled.

## Decision 5: Validate embeddings before building the application

**AI suggested:** First test detection and embedding extraction, then
compare same-person and different-person embeddings before building the
full application.

**I decided:** Follow this incremental validation approach.

**Evidence:** The pairwise test produced: - same person: `0.6994` -
different person: `-0.0421`

This gave enough evidence to proceed to the gallery and group-photo
pipeline.

## Decision 6: Keep the first threshold simple

**AI suggested:** Start with a temporary threshold rather than spending
the available time on threshold optimization before the end-to-end
system worked.

**I decided:** Start with `THRESHOLD = 0.50`.

**Why:** The threshold could be changed later without changing the
architecture.

**Evidence:** In the real mixed group-photo test, Vaaris scored
`0.8451`, while the three non-gallery people scored `0.1875`, `0.0278`,
and `0.0423`.

## Decision 7: Keep the UI simple

**AI suggested:** Build a minimal Streamlit interface around the
validated core pipeline instead of adding unnecessary frontend
complexity.

**I decided:** Use Streamlit with two inputs and one result area.

**Why:** The brief says the UI is part of the score, but the task does
not require a large frontend stack. The goal was a clean, easy-to-use
workflow.

**Evidence:** The application now has a reference-folder input,
group-photo upload, recognition button, annotated image, and results
list.

## Decision 8: Match the reference-folder requirement

**AI suggested:** Initially use multiple file uploads; later use
Streamlit's directory upload mode to match the wording of the brief more
closely.

**I decided:** Use a directory uploader.

**Why:** The brief specifically says the user should open one folder
from the UI.

**Evidence:** The tested interface accepted the selected reference
folder and created a gallery containing four people.

## Decision 9: Make the model project-local

**AI suggested:** The application working offline from the existing
`~/.insightface` cache was not enough to prove a fresh installation
would be offline-safe. Bundle the model locally and explicitly check for
it.

**I decided:** Copy the `buffalo_l` ONNX files into `models/buffalo_l/`
and configure InsightFace to use the project root.

**Why:** A fresh machine should not depend on a previously populated
user cache.

**Evidence:** The project-local/cache-independent offline test passed
with Wi-Fi disabled.

## Decision 10: Do not manufacture synthetic validation data

**AI suggested:** More testing could be done with additional group
photos or synthetic examples.

**I decided:** Stop recognition validation after the real mixed
known/unknown group-photo test and avoid manufacturing synthetic group
photos.

**Why:** The available real test already exercises the important
behavior: one known person from a different image plus genuine people
outside the reference gallery. Creating artificial group photos solely
to produce additional results would not be representative of the live
demo.

**Evidence:** Vaaris was correctly identified at `0.8451`; three people
not in the reference folder were correctly returned as `UNKNOWN`.

------------------------------------------------------------------------

## Selected chat excerpts

### Excerpt 1 --- choosing the core approach

> **Me:** Let's build the core pipeline next: load the reference folder,
> generate an embedding for each person, detect all faces in a group
> photo, compare them against the reference embeddings, and return the
> best match or UNKNOWN.

> **AI:** Proposed stack: InsightFace `FaceAnalysis`, `buffalo_l`, SCRFD
> detection, ArcFace-style embeddings, ONNX Runtime, OpenCV, local
> gallery embeddings, and cosine similarity.

This shows the transition from task selection to an explicit system
design.

### Excerpt 2 --- steering toward a simple UI

> **Me:** Keep the implementation as simple as possible for now. We can
> add the UI after the core recognition is working.

> **AI:** The core pipeline was implemented first and tested before the
> Streamlit interface was added.

This reflects the decision to validate the riskiest technical component
before adding presentation layers.

### Excerpt 3 --- offline requirement

> **Me:** I actually tested the Streamlit app with Wi-Fi turned off
> completely, and it still built the reference gallery, detected the
> faces, generated embeddings and produced the recognition results
> successfully.

> **AI:** The distinction is between runtime offline operation and a
> fresh installation. The project should use a local model directory so
> the application does not depend on the user's existing InsightFace
> cache.

This led to the project-local model packaging and cache-independent
offline test.

------------------------------------------------------------------------

## Full AI chat history

The assignment asks for the full AI chat history starting from the first
prompt. The excerpts above are the selected evidence for the key
decisions.

**Before submission, add the complete exported AI conversation to the
repository** (for example under an `ai_history/` directory or as an
exported file) so this document does not substitute a partial history
for the required full record.

Do not edit the exported history to remove inconvenient turns; preserve
it as the original conversation export.

## AI's role vs. my role

AI was used for:

-   comparing task options;
-   proposing implementation alternatives;
-   explaining face-recognition architecture;
-   suggesting incremental validation;
-   drafting code;
-   identifying the offline/cache distinction;
-   reviewing implementation decisions;
-   drafting documentation.

I retained control over:

-   choosing Task A;
-   choosing the final recognition approach;
-   deciding the validation scope;
-   deciding not to manufacture synthetic test data;
-   deciding to keep the threshold simple initially;
-   deciding that the reference-folder UI should match the brief;
-   deciding that the model must be project-local for offline
    robustness;
-   deciding which proposed changes were actually implemented.

The resulting system is therefore an AI-assisted implementation rather
than an unreviewed generated solution.
