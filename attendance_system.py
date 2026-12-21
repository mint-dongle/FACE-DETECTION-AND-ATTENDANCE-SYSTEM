"""Face detection and attendance system.

A small, end-to-end computer-vision demo:

    collect  -> capture face crops for one consenting person
    train    -> train a LeNet-style CNN classifier on the collected crops
    run      -> recognise faces from a camera/image and log attendance to CSV

Design notes
------------
* All paths are relative to this file (or given on the command line).
  Nothing is hard-coded to one machine: no Windows Desktop paths, no
  camera IP addresses, and no enrolled people's names in the code.
  Labels are written by ``train`` to ``models/labels.json`` and read
  back by ``run``, so the label order can never drift from the model.
* Heavy dependencies (OpenCV, NumPy, TensorFlow/Keras) are imported
  lazily inside the functions that need them. The pure logic in this
  module (path config, label handling, prediction decoding, and the
  attendance CSV log) therefore imports and tests with the standard
  library alone.
* Face data is sensitive. Only collect images of people who have
  consented, keep them local (``data/`` and ``models/`` are
  git-ignored), and never commit face images, trained models, or
  attendance logs to a public repository.

Examples
--------
    python attendance_system.py collect --name alice --count 100
    python attendance_system.py train --epochs 10
    python attendance_system.py run                 # webcam, logs attendance
    python attendance_system.py run --image photo.jpg --no-log
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IMAGE_SIZE = 100  # crops are resized to 100x100 grayscale, as in the notebooks
UNKNOWN_LABEL = "Unknown"
CSV_HEADER = ["name", "date", "entry_time", "exit_time", "duration_hours"]


@dataclass(frozen=True)
class Paths:
    """Default locations, all relative to the repository root."""

    root: Path = ROOT
    images_dir: Path = ROOT / "data" / "images"
    model_path: Path = ROOT / "models" / "face_model.keras"
    labels_path: Path = ROOT / "models" / "labels.json"
    attendance_csv: Path = ROOT / "attendance.csv"


DEFAULT_PATHS = Paths()


# --------------------------------------------------------------------------
# Pure logic (standard library only, unit-tested)
# --------------------------------------------------------------------------

def sanitise_person_name(name: str) -> str:
    """Return a filesystem-safe folder name for an enrolled person.

    Rejects empty names and anything that could escape the images
    directory (path separators, ``..``).
    """
    cleaned = name.strip()
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError("person name must not be empty")
    if "/" in cleaned or "\\" in cleaned or "\x00" in cleaned:
        raise ValueError("person name must not contain path separators")
    cleaned = re.sub(r"\s+", "_", cleaned)
    if not re.fullmatch(r"[\w.\-]+", cleaned, flags=re.UNICODE):
        raise ValueError("person name may only contain letters, digits, '.', '-' and '_'")
    return cleaned


def save_labels(labels: list[str], path: Path) -> None:
    """Persist the class-label order next to the trained model."""
    if not labels:
        raise ValueError("cannot save an empty label list")
    if len(set(labels)) != len(labels):
        raise ValueError("labels must be unique")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"labels": labels}, indent=2) + "\n", encoding="utf-8")


def load_labels(path: Path) -> list[str]:
    """Load labels written by :func:`save_labels`, with a clear error."""
    if not path.is_file():
        raise FileNotFoundError(
            f"labels file not found: {path}. Train a model first "
            "(python attendance_system.py train) or pass --labels."
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        labels = data["labels"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError(f"invalid labels file {path}: {exc}") from exc
    if not isinstance(labels, list) or not labels or not all(
        isinstance(label, str) and label for label in labels
    ):
        raise ValueError(f"invalid labels file {path}: expected a non-empty list of names")
    return labels


def decode_prediction(probabilities, labels: list[str], threshold: float = 0.70):
    """Turn a softmax vector into ``(label, confidence)``.

    The original notebooks always returned the argmax class, so any
    face -- including a stranger's -- was labelled as an enrolled
    person. Below ``threshold`` this returns ``Unknown`` instead.
    Note a threshold is a mitigation, not real open-set recognition.
    """
    probs = [float(p) for p in probabilities]
    if len(probs) != len(labels):
        raise ValueError(
            f"model produced {len(probs)} scores for {len(labels)} labels; "
            "the labels file does not match this model -- retrain or fix --labels."
        )
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    best = max(range(len(probs)), key=lambda i: probs[i])
    confidence = probs[best]
    if confidence < threshold:
        return UNKNOWN_LABEL, confidence
    return labels[best], confidence


@dataclass
class AttendanceLog:
    """In-memory entry/exit tracking with CSV persistence.

    First sighting of a person sets both entry and exit; later
    sightings move the exit time forward (the original notebook's
    behaviour). ``Unknown`` faces are never logged.
    """

    sessions: dict[str, dict[str, datetime]] = field(default_factory=dict)

    def mark(self, name: str, when: datetime | None = None) -> bool:
        """Record a sighting. Returns False for Unknown/blank names."""
        if not name or name == UNKNOWN_LABEL:
            return False
        now = when or datetime.now()
        if name not in self.sessions:
            self.sessions[name] = {"entry": now, "exit": now}
        else:
            self.sessions[name]["exit"] = now
        return True

    def rows(self) -> list[list[str]]:
        rows = []
        for name in sorted(self.sessions):
            entry = self.sessions[name]["entry"]
            exit_ = self.sessions[name]["exit"]
            duration_hours = (exit_ - entry).total_seconds() / 3600
            rows.append(
                [
                    name,
                    entry.strftime("%Y-%m-%d"),
                    entry.strftime("%H:%M:%S"),
                    exit_.strftime("%H:%M:%S"),
                    f"{duration_hours:.2f}",
                ]
            )
        return rows

    def save_csv(self, path: Path) -> int:
        """Append sessions to ``path``; returns rows actually written.

        Writes a header when creating the file (the original notebook
        wrote headerless rows) and skips exact duplicate rows, so
        re-running the save does not double-log attendance.
        """
        new_rows = self.rows()
        if not new_rows:
            return 0
        existing: set[tuple[str, ...]] = set()
        needs_header = True
        if path.is_file() and path.stat().st_size > 0:
            needs_header = False
            with path.open(newline="", encoding="utf-8") as handle:
                for row in csv.reader(handle):
                    existing.add(tuple(row))
        to_write = [row for row in new_rows if tuple(row) not in existing]
        if not to_write and not needs_header:
            return 0
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if needs_header:
                writer.writerow(CSV_HEADER)
            writer.writerows(to_write)
        return len(to_write)


def discover_classes(images_dir: Path) -> dict[str, list[Path]]:
    """Map each person folder under ``images_dir`` to its image files.

    Layout: ``data/images/<person>/*.jpg``. Sorted names define the
    label order, replacing the notebooks' filename-prefix parsing and
    hard-coded label list.
    """
    if not images_dir.is_dir():
        raise FileNotFoundError(
            f"images directory not found: {images_dir}. Collect data first "
            "(python attendance_system.py collect --name <person>) "
            "or pass --images-dir."
        )
    classes: dict[str, list[Path]] = {}
    for person_dir in sorted(p for p in images_dir.iterdir() if p.is_dir()):
        images = sorted(
            p
            for p in person_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if images:
            classes[person_dir.name] = images
    if len(classes) < 2:
        raise ValueError(
            f"need at least 2 people with images under {images_dir}, "
            f"found {len(classes)}. Collect more data before training."
        )
    return classes


def stratified_split(items_by_class, val_fraction=0.1, seed=42):
    """Deterministic per-class train/validation split.

    The training notebook used Keras ``validation_split`` on data
    ordered by person, so the validation set could be dominated by
    the last class. Splitting per class keeps every person in both
    sets -- though with near-duplicate consecutive frames this still
    does not measure generalisation (see README).
    """
    import random

    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    rng = random.Random(seed)
    train, val = [], []
    for label in sorted(items_by_class):
        items = list(items_by_class[label])
        rng.shuffle(items)
        n_val = max(1, round(len(items) * val_fraction)) if len(items) > 1 else 0
        val.extend((item, label) for item in items[:n_val])
        train.extend((item, label) for item in items[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


# --------------------------------------------------------------------------
# Heavy-dependency helpers (lazy imports, graceful errors)
# --------------------------------------------------------------------------

def _import_cv2():
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required for this command: pip install -r requirements.txt"
        ) from exc
    return cv2


def _import_numpy():
    try:
        import numpy
    except ImportError as exc:
        raise RuntimeError(
            "NumPy is required for this command: pip install -r requirements.txt"
        ) from exc
    return numpy


def _load_cascade(cv2, cascade_path: str | None):
    """Load the Haar cascade; default to the copy bundled with OpenCV.

    The repository previously committed a ~930 KB copy of OpenCV's
    stock ``haarcascade_frontalface_default.xml``; it is not needed.
    """
    if cascade_path:
        path = Path(cascade_path)
        if not path.is_file():
            raise FileNotFoundError(f"cascade file not found: {path}")
        cascade = cv2.CascadeClassifier(str(path))
    else:
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    if cascade.empty():
        raise RuntimeError("could not load the Haar cascade classifier")
    return cascade


def _open_capture(cv2, camera: int, url: str | None):
    source = url or os.environ.get("FACE_CAMERA_URL") or camera
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(
            f"could not open camera source {source!r}. Check the webcam, "
            "or pass --camera <index> / --url <stream-or-snapshot-url>."
        )
    return capture


def preprocess_face(cv2, np, face_bgr):
    """BGR face crop -> (1, 100, 100, 1) float array in [0, 1].

    Same recipe as the notebooks: grayscale, resize, histogram
    equalisation, scale by 255.
    """
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (IMAGE_SIZE, IMAGE_SIZE))
    equalised = cv2.equalizeHist(resized)
    return (equalised.reshape(1, IMAGE_SIZE, IMAGE_SIZE, 1) / 255.0).astype(np.float32)


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

def cmd_collect(args) -> int:
    cv2 = _import_cv2()
    person = sanitise_person_name(args.name)
    out_dir = Path(args.images_dir) / person
    out_dir.mkdir(parents=True, exist_ok=True)
    cascade = _load_cascade(cv2, args.cascade)
    capture = _open_capture(cv2, args.camera, args.url)
    print(
        f"Collecting {args.count} face crops for {person!r} into {out_dir}. "
        "Only collect images of people who have consented. Press q to stop."
    )
    saved = 0
    try:
        while saved < args.count:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("camera stopped returning frames")
            faces = cascade.detectMultiScale(frame, scaleFactor=1.3, minNeighbors=5)
            for x, y, w, h in faces:
                crop = frame[y : y + h, x : x + w]
                cv2.imwrite(str(out_dir / f"{saved:03d}.jpg"), crop)
                saved += 1
                print(f"{saved}/{args.count}")
                break  # one crop per frame, as in the original notebook
            cv2.imshow("collect (q to quit)", frame)
            if cv2.waitKey(30) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
    if saved < args.count:
        print(f"Stopped early: saved {saved} of {args.count} crops.", file=sys.stderr)
        return 1
    print(f"Done. Saved {saved} crops to {out_dir}")
    return 0


def _build_model(num_classes: int):
    try:
        from keras.layers import Conv2D, Dense, Flatten, Input, MaxPooling2D
        from keras.models import Sequential
        from keras.optimizers import Adam
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow/Keras is required for training: "
            "pip install -r requirements.txt"
        ) from exc
    # Same LeNet-style architecture as Face_Detection.ipynb.
    model = Sequential(
        [
            Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1)),
            Conv2D(30, (5, 5), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Conv2D(15, (3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Flatten(),
            Dense(50, activation="relu"),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=Adam(learning_rate=0.01),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def cmd_train(args) -> int:
    cv2 = _import_cv2()
    np = _import_numpy()
    classes = discover_classes(Path(args.images_dir))
    labels = sorted(classes)
    label_index = {label: i for i, label in enumerate(labels)}
    train_items, val_items = stratified_split(classes, val_fraction=args.val_fraction)
    print(
        f"{sum(len(v) for v in classes.values())} images, {len(labels)} people; "
        f"train={len(train_items)} validation={len(val_items)}"
    )

    def load(items):
        features, targets = [], []
        for path, label in items:
            image = cv2.imread(str(path))
            if image is None:
                print(f"warning: skipping unreadable image {path}", file=sys.stderr)
                continue
            features.append(preprocess_face(cv2, np, image)[0])
            one_hot = np.zeros(len(labels), dtype=np.float32)
            one_hot[label_index[label]] = 1.0
            targets.append(one_hot)
        return np.array(features), np.array(targets)

    x_train, y_train = load(train_items)
    x_val, y_val = load(val_items)
    model = _build_model(len(labels))
    model.summary()
    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val) if len(x_val) else None,
        epochs=args.epochs,
    )
    model_path = Path(args.model)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    save_labels(labels, Path(args.labels))
    print(f"Saved model to {model_path} and labels to {args.labels}")
    print(
        "Note: validation accuracy on a small self-collected set of "
        "near-duplicate frames does not measure real-world performance."
    )
    return 0


def _load_model(model_path: Path):
    if not model_path.is_file():
        raise FileNotFoundError(
            f"model not found: {model_path}. Train one first "
            "(python attendance_system.py train) or pass --model. "
            "Trained models are intentionally not committed to this repo."
        )
    try:
        from keras.models import load_model
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow/Keras is required for recognition: "
            "pip install -r requirements.txt"
        ) from exc
    return load_model(model_path)


def cmd_run(args) -> int:
    cv2 = _import_cv2()
    np = _import_numpy()
    labels = load_labels(Path(args.labels))
    model = _load_model(Path(args.model))
    cascade = _load_cascade(cv2, args.cascade)
    log = AttendanceLog()

    def annotate(frame):
        faces = cascade.detectMultiScale(frame, scaleFactor=1.5, minNeighbors=5)
        for x, y, w, h in faces:
            face = frame[y : y + h, x : x + w]
            if face.size == 0:
                continue
            probabilities = model.predict(preprocess_face(cv2, np, face), verbose=0)[0]
            name, confidence = decode_prediction(probabilities, labels, args.threshold)
            colour = (0, 255, 0) if name != UNKNOWN_LABEL else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
            cv2.putText(
                frame,
                f"{name} ({confidence:.0%})",
                (x, max(y - 10, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                colour,
                2,
            )
            if not args.no_log:
                log.mark(name)
        return frame

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise FileNotFoundError(f"could not read image: {args.image}")
        annotated = annotate(frame)
        if args.output:
            cv2.imwrite(args.output, annotated)
            print(f"Wrote annotated image to {args.output}")
        else:
            cv2.imshow("recognition (any key to close)", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    else:
        capture = _open_capture(cv2, args.camera, args.url)
        print("Recognising faces. Press q to stop and save attendance.")
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                cv2.imshow("attendance (q to quit)", annotate(frame))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            capture.release()
            cv2.destroyAllWindows()

    if not args.no_log:
        written = log.save_csv(Path(args.attendance_csv))
        print(f"Attendance: wrote {written} row(s) to {args.attendance_csv}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    collect = sub.add_parser("collect", help="capture face crops for one person")
    collect.add_argument("--name", required=True, help="person's name (folder name)")
    collect.add_argument("--count", type=int, default=100)
    collect.add_argument("--camera", type=int, default=0)
    collect.add_argument("--url", help="IP-camera stream/snapshot URL (or FACE_CAMERA_URL)")
    collect.add_argument("--cascade", help="path to a Haar cascade XML (default: OpenCV's)")
    collect.add_argument("--images-dir", default=str(DEFAULT_PATHS.images_dir))
    collect.set_defaults(func=cmd_collect)

    train = sub.add_parser("train", help="train the CNN on collected crops")
    train.add_argument("--images-dir", default=str(DEFAULT_PATHS.images_dir))
    train.add_argument("--model", default=str(DEFAULT_PATHS.model_path))
    train.add_argument("--labels", default=str(DEFAULT_PATHS.labels_path))
    train.add_argument("--epochs", type=int, default=10)
    train.add_argument("--val-fraction", type=float, default=0.1)
    train.set_defaults(func=cmd_train)

    run = sub.add_parser("run", help="recognise faces and log attendance")
    run.add_argument("--model", default=str(DEFAULT_PATHS.model_path))
    run.add_argument("--labels", default=str(DEFAULT_PATHS.labels_path))
    run.add_argument("--camera", type=int, default=0)
    run.add_argument("--url", help="IP-camera stream/snapshot URL (or FACE_CAMERA_URL)")
    run.add_argument("--cascade", help="path to a Haar cascade XML (default: OpenCV's)")
    run.add_argument("--image", help="recognise faces in a single image instead of a camera")
    run.add_argument("--output", help="with --image, write the annotated image here")
    run.add_argument("--threshold", type=float, default=0.70,
                     help="minimum confidence to name a face (else Unknown)")
    run.add_argument("--attendance-csv", default=str(DEFAULT_PATHS.attendance_csv))
    run.add_argument("--no-log", action="store_true", help="do not write attendance CSV")
    run.set_defaults(func=cmd_run)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
