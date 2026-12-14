from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
import threading
import unittest
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from labeling import derive_human_labels, parse_responses
from prepare_bundle import prepare_bundle
from remote_data import (
    chart_image, fetch_bytes, import_progress, index_remote_dataset, match_source,
    load_generation_dataset, parse_manifest, response_bytes, select_remote_image,
)


def fixture(root):
    source = root / "original"
    (source / "images").mkdir(parents=True)
    Image.new("RGB", (80, 40), "blue").save(source / "images" / "chart_it1.png")
    Image.new("RGB", (80, 40), "red").save(source / "images" / "chart_it2.png")
    record = {
        "id": "graph-1", "prefix_id": "prefix-1", "accepted": True,
        "dataset": {"id": 42, "sanitized_description": "Allowed context", "huge_trace": "omit"},
        "graph": {"type": "bar", "code": "# original", "trace": "omit",
                  "questions": [{"question": "Which bar is highest?", "answer": "A", "explanation": "A is highest.",
                                 "data_valid": True, "vlisual_valid": False},
                                {"question": "How many bars?", "answer": "2", "visual_valid": True}]},
        "images": [{"path": "images/chart_it1.png", "selected": True}, {"path": "images/chart_it2.png"}],
        "generation_trace": "omit",
    }
    (source / "metadata.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    output = root / "bundle"
    prepare_bundle(source, output, "sample", "v1")
    manifest_url = "https://file.biolab.si/undecided/location/manifest.json"
    spec = parse_manifest((output / "manifest.json").read_bytes(), manifest_url)[0]
    dataset = index_remote_dataset(spec, (output / "sample" / "metadata.jsonl").read_bytes())
    return source, output, record, dataset


def progress_row(dataset, index=0, annotator="prof", source_hash=None):
    entry = dataset["entries"][index]
    record = dataset["records"][entry["offset"]]
    row = {"question_key": entry["question_key"], "dataset_id": dataset["id"],
           "dataset_version": dataset["version"], "annotator_id": annotator,
           "graph_id": entry["graph_id"], "question_index": entry["question_index"],
           "question": record["graph"]["questions"][entry["question_index"]],
           "human_labels": {"data_valid": True, "visual_valid": "partly"}}
    if source_hash:
        row["relabel_source"] = {"file_sha256": source_hash}
    return row


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


class RemoteTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source, self.output, self.record, self.dataset = fixture(self.root)

    def test_export_is_compact_and_preserves_exact_questions_and_selected_pixels(self):
        compact = self.dataset["records"][0]
        self.assertEqual(compact["graph"]["questions"], self.record["graph"]["questions"])
        self.assertNotIn("generation_trace", compact)
        self.assertNotIn("huge_trace", compact["dataset"])
        self.assertNotIn("trace", compact["graph"])
        image = compact["images"][0]
        pixels = chart_image((self.output / "sample" / image["path"]).read_bytes(), image["sha256"])
        self.assertEqual(pixels.getpixel((0, 0)), (0, 0, 255))
        self.assertEqual((self.source / "metadata.jsonl").read_text().count("generation_trace"), 1)

    def test_generation_loader_streams_original_metadata_and_discards_traces(self):
        from unittest.mock import patch
        from io import BytesIO
        raw = (self.source / "metadata.jsonl").read_bytes()
        spec = {**self.dataset, "metadata_format": "generation-jsonl"}
        spec.pop("metadata_sha256")
        with patch("remote_data.urlopen", return_value=BytesIO(raw)):
            loaded = load_generation_dataset(spec)
        self.assertEqual(loaded["metadata_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(loaded["records"][0]["graph"]["questions"], self.record["graph"]["questions"])
        self.assertNotIn("generation_trace", loaded["records"][0])
        self.assertNotIn("trace", loaded["records"][0]["graph"])
        self.assertNotIn("huge_trace", loaded["records"][0]["dataset"])
        self.assertTrue(loaded["entries"][0]["image_url"].endswith("/images/chart_it1.png"))
        self.assertEqual(loaded["source_bytes"], len(raw))
        self.assertEqual(len(match_source(loaded, [progress_row(self.dataset)])), 1)

    def test_generation_loader_chooses_selected_or_latest_image(self):
        record = copy.deepcopy(self.record)
        self.assertEqual(select_remote_image(record)["path"], "images/chart_it1.png")
        del record["images"][0]["selected"]
        self.assertEqual(select_remote_image(record)["path"], "images/chart_it2.png")

    def test_generation_loader_rejects_missing_images_and_bad_metadata(self):
        from unittest.mock import patch
        from io import BytesIO
        spec = {key: value for key, value in self.dataset.items() if key != "metadata_sha256"}
        record = {**self.record, "images": []}
        for raw in (b'not json\n', json.dumps(record).encode()):
            with self.subTest(raw=raw[:20]), patch("remote_data.urlopen", return_value=BytesIO(raw)):
                with self.assertRaisesRegex(ValueError, "line 1"):
                    load_generation_dataset(spec)

    def test_generation_loader_validates_raw_checksum_and_releases_response(self):
        from unittest.mock import patch
        from io import BytesIO
        raw = (self.source / "metadata.jsonl").read_bytes()
        response = BytesIO(raw)
        with patch("remote_data.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_generation_dataset(self.dataset)
        self.assertTrue(response.closed)

    def test_bundle_works_over_http_end_to_end(self):
        handler = partial(QuietHandler, directory=str(self.output))
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/manifest.json"
            spec = parse_manifest(fetch_bytes(url), url)[0]
            dataset = index_remote_dataset(spec, fetch_bytes(spec["metadata_url"]))
            entry = dataset["entries"][0]
            expected = dataset["records"][0]["images"][0]["sha256"]
            self.assertEqual(chart_image(fetch_bytes(entry["image_url"]), expected).size, (80, 40))
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_moving_bundle_does_not_change_question_keys(self):
        spec = parse_manifest((self.output / "manifest.json").read_bytes(), "https://file.biolab.si/new/manifest.json")[0]
        moved = index_remote_dataset(spec, (self.output / "sample" / "metadata.jsonl").read_bytes())
        self.assertEqual([e["question_key"] for e in moved["entries"]], [e["question_key"] for e in self.dataset["entries"]])
        self.assertNotEqual(moved["entries"][0]["image_url"], self.dataset["entries"][0]["image_url"])

    def test_metadata_and_image_tampering_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "checksum"):
            index_remote_dataset(self.dataset, b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            chart_image(b"changed", self.dataset["records"][0]["images"][0]["sha256"])
        with self.assertRaises(OSError):
            chart_image(b"not an image")

    def test_legacy_source_matches_by_snapshot_and_keeps_source_order_once(self):
        row = progress_row(self.dataset, 1)
        row.pop("dataset_id")
        row.pop("dataset_version")
        row["question_key"] = "old-absolute-path-key"
        first = progress_row(self.dataset)
        matched = match_source(self.dataset, [row, first, row])
        self.assertEqual([e["question_index"] for e in matched], [1, 0])
        self.assertEqual(matched[0]["source_question_key"], "old-absolute-path-key")

    def test_changed_source_blocks_entire_relabel_assignment(self):
        changed = copy.deepcopy(progress_row(self.dataset, 1))
        changed["question"]["answer"] = "changed"
        with self.assertRaisesRegex(ValueError, "unavailable or changed"):
            match_source(self.dataset, [progress_row(self.dataset), changed])

    def test_reused_source_key_with_different_snapshot_is_rejected(self):
        first, second = progress_row(self.dataset), progress_row(self.dataset, 1)
        second["question_key"] = first["question_key"]
        with self.assertRaisesRegex(ValueError, "same source question key"):
            match_source(self.dataset, [first, second])

    def test_progress_download_round_trip_and_deduplication(self):
        row = progress_row(self.dataset)
        rows, malformed = parse_responses(response_bytes([row]))
        self.assertEqual(malformed, 0)
        merged = import_progress(self.dataset, rows, "prof", None, {row["question_key"]}, [])
        self.assertEqual(merged, [row])
        self.assertEqual(import_progress(self.dataset, rows, "prof", None, {row["question_key"]}, merged), merged)

    def test_wrong_progress_cannot_modify_existing_work(self):
        existing = [progress_row(self.dataset)]
        second = progress_row(self.dataset, 1)
        allowed = {entry["question_key"] for entry in self.dataset["entries"]}
        for changes in ({"annotator_id": "other"}, {"dataset_version": "v2"},
                        {"relabel_source": {"file_sha256": "other"}}, {"human_labels": {}}):
            with self.subTest(changes=changes):
                broken = {**second, **changes}
                with self.assertRaises(ValueError):
                    import_progress(self.dataset, [broken], "prof", None, allowed, existing)
                self.assertEqual(existing, [progress_row(self.dataset)])

    def test_relabel_progress_requires_exact_assignment_hash(self):
        row = progress_row(self.dataset, source_hash="original-file-hash")
        allowed = {row["question_key"]}
        self.assertEqual(import_progress(self.dataset, [row], "prof", "original-file-hash", allowed, []), [row])
        with self.assertRaises(ValueError):
            import_progress(self.dataset, [row], "prof", "modified-file-hash", allowed, [])

    def test_conflicting_progress_and_outside_assignment_are_rejected(self):
        row = progress_row(self.dataset)
        conflict = {**row, "notes": "conflicting edit"}
        with self.assertRaisesRegex(ValueError, "conflicts"):
            import_progress(self.dataset, [conflict], "prof", None, {row["question_key"]}, [row])
        with self.assertRaisesRegex(ValueError, "outside this assignment"):
            import_progress(self.dataset, [row], "prof", None, set(), [])

    def test_nonfinite_progress_is_rejected_before_merging(self):
        row = {**progress_row(self.dataset), "duration_seconds": float("nan")}
        existing = []
        with self.assertRaises(ValueError):
            import_progress(self.dataset, [row], "prof", None, {row["question_key"]}, existing)
        self.assertEqual(existing, [])

    def test_invalid_manifest_and_metadata_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "manifest"):
            parse_manifest(b'{}', self.dataset["manifest_url"])
        payload = (self.output / "manifest.json").read_bytes()
        manifest = json.loads(payload)
        manifest["datasets"].append(manifest["datasets"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate dataset"):
            parse_manifest(json.dumps(manifest).encode(), self.dataset["manifest_url"])
        spec = {key: value for key, value in self.dataset.items() if key != "metadata_sha256"}
        with self.assertRaisesRegex(ValueError, "line 1"):
            index_remote_dataset(spec, b'{"id": "broken"}')

    def test_export_missing_selected_image_fails_without_partial_output(self):
        (self.source / "images" / "chart_it1.png").unlink()
        output = self.root / "missing"
        with self.assertRaisesRegex(ValueError, "missing or empty"):
            prepare_bundle(self.source, output, "sample", "v1")
        self.assertFalse(output.exists())

    def test_export_does_not_overwrite_existing_output(self):
        original = (self.output / "manifest.json").read_bytes()
        with self.assertRaises(FileExistsError):
            prepare_bundle(self.source, self.output, "sample", "v1")
        self.assertEqual((self.output / "manifest.json").read_bytes(), original)

    def test_review_aggregation_retains_failure_priority_and_separate_design_rating(self):
        from labeling import REVIEW_QUESTIONS
        choices = {item["key"]: item.get("passing_choice", 1) for item in REVIEW_QUESTIONS}
        self.assertEqual(derive_human_labels(choices), {"data_valid": True, "visual_valid": True})
        choices.update(answer_readable="Unsure", external_knowledge_required="Partly", answer_in_question="Yes")
        self.assertIs(derive_human_labels(choices)["visual_valid"], False)

    def test_not_applicable_value_check_passes_like_yes_and_only_where_offered(self):
        from labeling import NOT_APPLICABLE, REVIEW_QUESTIONS
        choices = {item["key"]: item.get("passing_choice", 1) for item in REVIEW_QUESTIONS}
        for answer_correct, expected in (("Yes", True), ("No", False), ("Partly", "partly"), ("Unsure", None)):
            with_yes = derive_human_labels({**choices, "answer_correct": answer_correct})
            with_na = derive_human_labels({**choices, "answer_correct": answer_correct,
                                           "question_value_correct": NOT_APPLICABLE})
            self.assertEqual(with_na, with_yes)
            self.assertEqual(with_na["data_valid"], expected)
        with self.assertRaises(ValueError):
            derive_human_labels({**choices, "answer_correct": NOT_APPLICABLE})


if __name__ == "__main__":
    unittest.main()
