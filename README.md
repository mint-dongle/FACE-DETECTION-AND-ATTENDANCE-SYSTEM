# Face Detection and Attendance System

An end-to-end computer-vision demo: collect face crops for a few consenting
people, train a small CNN classifier on them, then recognise faces from a
camera and log entry/exit times to a CSV file.

![Illustrative pipeline diagram](docs/pipeline.svg)

*Diagram is illustrative — it contains no real faces or attendance data.*

## How it works

```mermaid
flowchart LR
    A["Collect<br/>Haar-cascade face crops<br/>~100 frames per person"] --> B["Train<br/>100×100 grayscale<br/>LeNet-style CNN (Keras)"]
    B --> C["Recognise<br/>webcam / image / IP camera<br/>confidence threshold"]
    C --> D["Log<br/>entry & exit times<br/>attendance.csv (local only)"]
```

1. **Collect** (`collect`) — OpenCV's Haar cascade finds faces in the camera
   feed and saves crops to `data/images/<person>/`.
2. **Train** (`train`) — crops are converted to 100×100 grayscale, histogram
   equalised, and used to train a LeNet-style CNN. The label order is saved
   to `models/labels.json` alongside the model, so inference can never use a
   stale hard-coded name list.
3. **Recognise & log** (`run`) — each detected face is classified; if the
   softmax confidence is below a threshold (default 0.70) the face is
   labelled **Unknown** instead of being forced into an enrolled class.
   First sighting of a person records their entry time, later sightings
   update the exit time, and the session is appended to `attendance.csv`
   with a header and duplicate protection.

The original exploration notebooks (`COLLECT_DATA.ipynb`,
`CONSOLIDATED_DATA.ipynb`, `Face_Detection.ipynb`, `RECOGNISE.ipynb`,
`attendance system.ipynb`) are kept for provenance; `attendance_system.py`
supersedes them. The notebooks contain machine-specific paths from the
original development machine and should not be run as-is.

## Tech stack

- Python 3.10+
- OpenCV (Haar-cascade face detection, camera capture)
- TensorFlow / Keras (CNN classifier)
- NumPy
- Standard-library `csv` / `json` / `argparse` for logging, labels, and CLI

## Dataset — read this before quoting any number

The original model was trained on a **tiny self-collected dataset: 296 face
crops of 3 people**, captured as consecutive camera frames. The training
notebook reports 100% validation accuracy from the first epoch.

**That number is meaningless as a performance claim, and this README does
not claim "100% accuracy":**

- Consecutive frames of the same person, in the same session, lighting, and
  background, are near-duplicates. A random train/validation split puts
  almost identical images on both sides, so the validation set leaks.
- Three enrolled people is a closed set; the model was never tested on
  unseen people, different lighting, angles, cameras, or days.
- A validation loss around 10⁻⁵ is a symptom of that leakage, not evidence
  of a strong model.

What the project does demonstrate is a working pipeline — detection,
preprocessing, CNN training, real-time inference, and attendance logging —
not a production-grade recogniser. A credible evaluation would need
session-separated splits (train and test on different days), more people,
and per-class / false-accept metrics.

## Model

LeNet-style CNN, same architecture as the original training notebook
(401,798 parameters for 3 classes):

| Layer | Output |
| --- | --- |
| Input | 100×100×1 grayscale |
| Conv2D 30 filters, 5×5, ReLU → MaxPool 2×2 | 48×48×30 |
| Conv2D 15 filters, 3×3, ReLU → MaxPool 2×2 | 23×23×15 |
| Flatten → Dense 50, ReLU | 50 |
| Dense softmax | one unit per enrolled person |

Trained with Adam (lr 0.01) and categorical cross-entropy. Improvements in
the script over the notebooks: per-class stratified validation split
(the notebook's Keras `validation_split` on person-ordered data could skew
validation toward one class), labels persisted with the model, an
Unknown/confidence threshold, and relative/configurable paths throughout
(no hard-coded Windows paths, camera IPs, or people's names).

## Privacy and consent

Face images and face-derived models are sensitive personal data.

- **Only collect images of people who have explicitly consented**, and tell
  them what the data is for and how long you will keep it.
- **Keep everything local.** `data/`, `models/`, and `attendance.csv` are
  git-ignored. Do not commit face images, trained models, or attendance
  logs to a public repository — a model trained on identifiable people is
  itself personal data.
- For that reason this repo intentionally ships **without** the original
  trained model (`final_model.h5`) and attendance log: retrain on your own
  consented data with the commands below. OpenCV's stock Haar cascade XML
  is also no longer committed; the script uses the copy bundled with
  OpenCV (`cv2.data.haarcascades`).
- Attendance logging is surveillance-adjacent: in any real deployment,
  people must know it is happening, and retention/access should be limited.
  Check the law that applies to you before using this beyond a demo.

## Setup

```bash
git clone https://github.com/mint-dongle/FACE-DETECTION-AND-ATTENDANCE-SYSTEM.git
cd FACE-DETECTION-AND-ATTENDANCE-SYSTEM
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# 1. Collect ~100 crops per person (repeat for each consenting person)
python attendance_system.py collect --name alice --count 100
python attendance_system.py collect --name bob --count 100

# 2. Train (writes models/face_model.keras + models/labels.json)
python attendance_system.py train --epochs 10

# 3. Recognise from the webcam and log attendance (q to stop & save)
python attendance_system.py run

# Recognise a single image without logging
python attendance_system.py run --image photo.jpg --output annotated.jpg --no-log
```

Useful options: `--camera <index>` for a non-default webcam, `--url <url>`
(or the `FACE_CAMERA_URL` environment variable, see `.env.example`) for an
IP camera, `--threshold 0.8` to make Unknown rejection stricter,
`--attendance-csv <path>` to change the log location. Run any subcommand
with `--help` for the full list. Missing model/labels/camera produce a
clear error message and exit code 2 rather than a traceback.

Example `attendance.csv` (illustrative values):

```csv
name,date,entry_time,exit_time,duration_hours
alice,2026-12-21,09:00:00,17:02:00,8.03
```

## Tests

The pure logic (path config, label handling, prediction decoding with the
Unknown threshold, attendance CSV logging, dataset discovery, stratified
split) is tested with the standard library only — no TensorFlow/OpenCV
install needed, because heavy imports are lazy:

```bash
python -m unittest discover -s tests -v
```

## Limitations

- **Closed-set classifier, not face recognition.** Adding a person means
  retraining; the confidence threshold only partly mitigates strangers
  being mislabelled, and softmax confidence is poorly calibrated.
- Haar cascades miss profile/tilted/occluded faces and struggle in poor
  light; a modern detector (e.g. MediaPipe, RetinaFace) would be better.
- No liveness/anti-spoofing: a photo of an enrolled person can fool it.
- Entry/exit is "first/last seen in one run", not a real attendance policy
  (no breaks, multiple sessions per day, or identity verification).
- Trained and evaluated on one tiny self-collected set — see the dataset
  section above. Do not deploy this for real attendance decisions.

## Future work

- Replace the from-scratch classifier with face embeddings (FaceNet /
  ArcFace / InsightFace): enrol new people without retraining, match by
  cosine similarity with a proper distance threshold.
- Proper evaluation: session-separated splits, more identities,
  false-accept/false-reject rates, confusion matrix.
- Data augmentation and a pretrained backbone; export to ONNX/TFLite.
- Liveness detection, a small web UI, and a database instead of CSV.
- Clear notebook outputs / remove the legacy notebooks once the script is
  the documented path.

## Repository layout

```
attendance_system.py   collect / train / run CLI (the supported entry point)
tests/                 standard-library unit tests for the pure logic
docs/pipeline.svg      illustrative architecture diagram
*.ipynb                original exploration notebooks (provenance only)
data/  models/  attendance.csv   generated locally, git-ignored, never committed
```
