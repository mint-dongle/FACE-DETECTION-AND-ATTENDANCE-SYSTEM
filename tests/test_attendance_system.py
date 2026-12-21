"""Tests for the pure logic in attendance_system.py.

Standard library only: no OpenCV, NumPy, or TensorFlow needed, because
the module imports those lazily.

Run from the repository root:
    python -m unittest discover -s tests -v
"""

import csv
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attendance_system import (  # noqa: E402
    CSV_HEADER,
    DEFAULT_PATHS,
    ROOT,
    UNKNOWN_LABEL,
    AttendanceLog,
    decode_prediction,
    discover_classes,
    load_labels,
    sanitise_person_name,
    save_labels,
    stratified_split,
)


class TestPaths(unittest.TestCase):
    def test_default_paths_are_relative_to_repo_root(self):
        for path in (
            DEFAULT_PATHS.images_dir,
            DEFAULT_PATHS.model_path,
            DEFAULT_PATHS.labels_path,
            DEFAULT_PATHS.attendance_csv,
        ):
            self.assertTrue(str(path).startswith(str(ROOT)), path)
            self.assertNotIn("Desktop", str(path))
            self.assertNotIn("C:", str(path))


class TestPersonNames(unittest.TestCase):
    def test_spaces_become_underscores(self):
        self.assertEqual(sanitise_person_name("  Ada Lovelace "), "Ada_Lovelace")

    def test_path_traversal_rejected(self):
        for bad in ("../etc", "a/b", "a\\b", "", "  ", ".."):
            with self.assertRaises(ValueError, msg=bad):
                sanitise_person_name(bad)


class TestLabels(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "models" / "labels.json"
            save_labels(["alice", "bob"], path)
            self.assertEqual(load_labels(path), ["alice", "bob"])

    def test_missing_file_error_mentions_training(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            load_labels(Path("/nonexistent/labels.json"))
        self.assertIn("train", str(ctx.exception))

    def test_duplicates_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                save_labels(["alice", "alice"], Path(tmp) / "labels.json")


class TestDecodePrediction(unittest.TestCase):
    labels = ["alice", "bob", "carol"]

    def test_confident_prediction_named(self):
        name, confidence = decode_prediction([0.05, 0.90, 0.05], self.labels)
        self.assertEqual(name, "bob")
        self.assertAlmostEqual(confidence, 0.90)

    def test_low_confidence_is_unknown(self):
        name, _ = decode_prediction([0.40, 0.35, 0.25], self.labels, threshold=0.70)
        self.assertEqual(name, UNKNOWN_LABEL)

    def test_label_count_mismatch_raises(self):
        with self.assertRaises(ValueError):
            decode_prediction([0.5, 0.5], self.labels)


class TestAttendanceLog(unittest.TestCase):
    def test_entry_exit_and_duration(self):
        log = AttendanceLog()
        start = datetime(2026, 12, 21, 9, 0, 0)
        self.assertTrue(log.mark("alice", start))
        self.assertTrue(log.mark("alice", start + timedelta(hours=2, minutes=30)))
        self.assertEqual(
            log.rows(),
            [["alice", "2026-12-21", "09:00:00", "11:30:00", "2.50"]],
        )

    def test_unknown_faces_not_logged(self):
        log = AttendanceLog()
        self.assertFalse(log.mark(UNKNOWN_LABEL))
        self.assertFalse(log.mark(""))
        self.assertEqual(log.rows(), [])

    def test_csv_header_and_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "attendance.csv"
            log = AttendanceLog()
            log.mark("alice", datetime(2026, 12, 21, 9, 0, 0))
            self.assertEqual(log.save_csv(path), 1)
            # Saving the same session again must not duplicate the row.
            self.assertEqual(log.save_csv(path), 0)
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(rows[0], CSV_HEADER)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1][0], "alice")


class TestDatasetDiscovery(unittest.TestCase):
    def test_discovers_person_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for person in ("alice", "bob"):
                folder = root / person
                folder.mkdir()
                (folder / "000.jpg").write_bytes(b"fake")
                (folder / "notes.txt").write_text("ignore me", encoding="utf-8")
            classes = discover_classes(root)
            self.assertEqual(sorted(classes), ["alice", "bob"])
            self.assertEqual(len(classes["alice"]), 1)

    def test_single_person_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "alice"
            folder.mkdir()
            (folder / "000.jpg").write_bytes(b"fake")
            with self.assertRaises(ValueError):
                discover_classes(Path(tmp))


class TestStratifiedSplit(unittest.TestCase):
    def test_every_class_in_both_splits(self):
        items = {"alice": list(range(100)), "bob": list(range(100, 200))}
        train, val = stratified_split(items, val_fraction=0.1, seed=1)
        self.assertEqual(len(train), 180)
        self.assertEqual(len(val), 20)
        self.assertEqual({label for _, label in val}, {"alice", "bob"})
        # No item appears in both splits.
        self.assertFalse({i for i, _ in train} & {i for i, _ in val})


if __name__ == "__main__":
    unittest.main()
