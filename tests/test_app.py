from __future__ import annotations

import copy
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from labeling import REVIEW_QUESTIONS
from remote_data import response_bytes
from test_remote import fixture, progress_row

APP = Path(__file__).resolve().parents[1] / "app.py"


def widget(elements, label):
    return next(element for element in elements if element.label == label)


class AppHarness(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        _, self.output, self.record, self.dataset = fixture(Path(self.temporary.name))
        st.cache_data.clear()
        self.env = patch.dict(os.environ, {"REMOTE_MANIFEST_URL": self.dataset["manifest_url"]})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.fetch = patch("remote_data.fetch_bytes", side_effect=self.fake_fetch)
        self.fetch.start()
        self.addCleanup(self.fetch.stop)

    def fake_fetch(self, url, limit=None):
        if url.endswith("manifest.json"):
            return (self.output / "manifest.json").read_bytes()
        if url.endswith("metadata.jsonl"):
            return (self.output / "sample" / "metadata.jsonl").read_bytes()
        return next((self.output / "sample" / "images").glob("*.png")).read_bytes()

    def start(self):
        app = AppTest.from_file(str(APP), default_timeout=15).run()
        self.assertFalse(app.exception)
        app.text_input[0].set_value("prof").run()
        widget(app.selectbox, "Dataset").select_index(0).run()
        self.assertFalse(app.exception)
        return app


class AppTests(AppHarness):
    def test_no_configuration_selects_published_dataset_without_fetching_until_annotator_entered(self):
        with patch.dict(os.environ, {"REMOTE_MANIFEST_URL": ""}):
            app = AppTest.from_file(str(APP)).run()
        self.assertFalse(app.exception)
        self.assertEqual(widget(app.selectbox, "Dataset").value["id"], "main_dataset2_subset")
        self.assertFalse(any("Dataset not configured" in message.value for message in app.info))

    def test_default_dataset_loads_through_streaming_loader(self):
        with patch.dict(os.environ, {"REMOTE_MANIFEST_URL": ""}), \
                patch("remote_data.load_generation_dataset", return_value=self.dataset) as streamed:
            app = AppTest.from_file(str(APP), default_timeout=30).run()
            app.text_input[0].set_value("prof").run()
        self.assertFalse(app.exception)
        streamed.assert_called_once()
        self.assertFalse(widget(app.button, "All okay").disabled)

    def test_normal_label_save_and_independent_sessions(self):
        app = self.start()
        self.assertTrue(widget(app.button, "Save and next").disabled)
        widget(app.button, "All okay").click().run()
        self.assertFalse(widget(app.button, "Save and next").disabled)
        widget(app.button, "Display validity").click().run()
        widget(app.button, "Save and next").click().run()
        self.assertFalse(app.exception)
        rows = next(iter(app.session_state["response_streams"].values()))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["dataset_id"], "sample")
        self.assertTrue(rows[0]["model_feedback_displayed"])
        self.assertEqual(len(rows[0]["human_choices"]), 7)
        self.assertEqual(rows[0]["schema_version"], 7)
        self.assertEqual(rows[0]["human_choices"]["question_value_correct"], "Not applicable")
        self.assertEqual(rows[0]["human_labels"], {"data_valid": True, "visual_valid": True})
        self.assertIn("manifest_url", rows[0]["source"])
        self.assertEqual(len(app.get("download_button")), 1)
        second = self.start()
        self.assertEqual(next(iter(second.session_state["response_streams"].values())), [])

    def test_answering_a_review_question_selects_the_next_tab(self):
        # AppTest does not send the selected tab back on later reruns (tabs are blocks, not widgets),
        # so this covers only the wiring from a radio answer to the tab state; the rule is tested below.
        app = self.start()

        def tab_key():
            run = app.session_state["run"]
            return f"{run['session_id']}:{run['queue'][run['position']]['question_key']}:review_tab"

        first_question = tab_key()
        widget(app.radio, REVIEW_QUESTIONS[0]["label"]).set_value("No").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state[tab_key()], "Q2")
        widget(app.button, "All okay").click().run()
        widget(app.button, "Save and next").click().run()
        self.assertFalse(app.exception)
        self.assertNotEqual(tab_key(), first_question)
        self.assertEqual(app.session_state[tab_key()], "Q1")  # A new question opens on Q1.

    def test_next_tab_rule_skips_answered_wraps_and_stays_when_complete(self):
        import app as app_module

        labels = [f"Q{number}" for number in range(1, len(REVIEW_QUESTIONS) + 1)]
        state = {}

        def answer(number):
            state[f"w:{REVIEW_QUESTIONS[number - 1]['key']}"] = "Yes"
            app_module.open_next_unanswered_tab("w", number - 1, labels)
            return state.get("w:review_tab")

        with patch.object(app_module.st, "session_state", state):
            self.assertEqual(answer(1), "Q2")
            self.assertEqual(answer(3), "Q4")  # Next after the answered tab, not the earliest gap.
            for number in (4, 5, 6):
                answer(number)
            self.assertEqual(answer(7), "Q2")  # Wraps to the remaining unanswered question.
            state["w:review_tab"] = "Q2"
            self.assertEqual(answer(2), "Q2")  # All answered: no tab change.
            state["w:review_tab"] = "Q5"
            self.assertEqual(answer(5), "Q5")  # Editing a complete review does not move the view.

    def test_answered_tab_style_targets_only_answered_tabs(self):
        import app as app_module

        style = app_module.answered_tab_style({"a": "No", "b": None, "c": 5})
        self.assertIn(':nth-of-type(1)', style)
        self.assertIn(':nth-of-type(3)', style)
        self.assertNotIn(':nth-of-type(2)', style)
        self.assertEqual(app_module.answered_tab_style({"a": None}), "<style></style>")

    def test_relabel_upload_hides_original_choices_and_resumes_own_progress(self):
        original = progress_row(self.dataset, 1, annotator="original")
        original["notes"] = "SECRET ORIGINAL NOTES"
        source = response_bytes([original])
        import hashlib
        original_hash = hashlib.sha256(source).hexdigest()
        resumed = progress_row(self.dataset, 1, source_hash=original_hash)
        uploads = {"Upload original responses to relabel": SimpleNamespace(name="original.jsonl", getvalue=lambda: source)}

        def upload(label, *args, **kwargs):
            return uploads.get(label)

        with patch("streamlit.file_uploader", side_effect=upload):
            app = self.start()
            widget(app.selectbox, "Mode").select("Relabel a response file").run()
            self.assertFalse(app.exception)
            self.assertTrue(all(radio.value is None for radio in app.radio))
            self.assertTrue(widget(app.button, "Skip question").disabled)
            self.assertTrue(widget(app.button, "Different question from same graph").disabled)
            self.assertFalse(any("SECRET ORIGINAL NOTES" in str(element.value) for element in app.markdown))
            current = app.session_state["run"]["queue"][0]
            self.assertEqual(current["question_index"], 1)
            uploads["Upload your previous progress"] = SimpleNamespace(getvalue=lambda: response_bytes([resumed]))
            app.run()
            widget(app.button, "Import progress").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("All questions" in message.value for message in app.success))
            self.assertEqual(len(app.get("download_button")), 1)

    def test_image_failure_offers_retry_without_saving(self):
        with patch("remote_data.fetch_bytes", side_effect=lambda url, limit=None:
                   self.fake_fetch(url, limit) if not url.endswith(".png") else b"broken image"):
            app = self.start()
        self.assertTrue(any("Cannot load the chart" in message.value for message in app.error))
        self.assertIsNotNone(widget(app.button, "Retry image"))
        self.assertEqual(next(iter(app.session_state["response_streams"].values())), [])

    def test_relabel_save_exports_provenance_and_can_resume_in_fresh_session(self):
        original = progress_row(self.dataset, annotator="original")
        source = response_bytes([original])
        uploads = {"Upload original responses to relabel": SimpleNamespace(name="original.jsonl", getvalue=lambda: source)}
        with patch("streamlit.file_uploader", side_effect=lambda label, *a, **kw: uploads.get(label)):
            app = self.start()
            widget(app.selectbox, "Mode").select("Relabel a response file").run()
            widget(app.button, "All okay").click().run()
            widget(app.button, "Save and next").click().run()
            self.assertFalse(app.exception)
            saved = next(rows for rows in app.session_state["response_streams"].values() if rows)
            self.assertEqual(saved[0]["relabel_source"]["annotator_id"], "original")
            self.assertEqual(saved[0]["relabel_source"]["question_key"], original["question_key"])
            self.assertFalse(saved[0]["model_feedback_displayed"])
            payload = response_bytes(saved)
            uploads["Upload your previous progress"] = SimpleNamespace(getvalue=lambda: payload)
            fresh = self.start()
            widget(fresh.selectbox, "Mode").select("Relabel a response file").run()
            widget(fresh.button, "Import progress").click().run()
            self.assertFalse(fresh.exception)
            self.assertTrue(any("All questions" in message.value for message in fresh.success))

    def test_saved_work_remains_downloadable_during_dataset_outage(self):
        app = self.start()
        widget(app.button, "All okay").click().run()
        widget(app.button, "Save and next").click().run()
        with patch("remote_data.fetch_bytes", side_effect=OSError("Server unavailable")):
            widget(app.button, "Refresh remote dataset").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Server unavailable" in message.value for message in app.error))
        self.assertEqual(len(app.get("download_button")), 1)
        self.assertEqual(app.get("download_button")[0].label, "Download saved responses")


class FakeBrowserStore:
    """Stands in for the IndexedDB component; answers a request in the same run."""

    def __init__(self, error=None):
        self.rows, self.error, self.calls = {}, error, []

    def sync(self, stream, put, restore, forget):
        self.calls.append({"put": len(put), "restore": restore, "forget": forget})
        if not (put or restore or forget):
            return None
        if self.error:
            return {"stream": stream, "stored": [], "restored": None, "forgotten": None, "error": self.error}
        if forget:
            self.rows = {key: row for key, row in self.rows.items() if key[0] != stream}
        for row in put:
            self.rows[(stream, row["question_key"])] = copy.deepcopy(row)
        return {"stream": stream, "stored": [row["question_key"] for row in put],
                "restored": [copy.deepcopy(row) for key, row in self.rows.items() if key[0] == stream] if restore else None,
                "forgotten": forget, "error": None}

    def stored(self):
        return list(self.rows.values())


class BrowserStoreTests(AppHarness):
    def setUp(self):
        super().setUp()
        self.browser = FakeBrowserStore()
        store = patch("browser_store.sync", side_effect=lambda *args, **kwargs: self.browser.sync(*args, **kwargs))
        store.start()
        self.addCleanup(store.stop)

    def label_one(self, app):
        widget(app.button, "All okay").click().run()
        widget(app.button, "Save and next").click().run()
        self.assertFalse(app.exception)

    def session_rows(self, app):
        return next(iter(app.session_state["response_streams"].values()))

    def test_saved_response_is_stored_and_restored_in_a_fresh_session(self):
        first = self.start()
        self.label_one(first)
        self.assertEqual([row["question_key"] for row in self.browser.stored()],
                         [row["question_key"] for row in self.session_rows(first)])

        second = self.start()  # A reload or server restart: new session, same browser.
        self.assertFalse(second.exception)
        self.assertEqual(self.session_rows(second), self.session_rows(first))
        self.assertTrue(any("Restored 1 responses" in caption.value for caption in second.caption))
        self.assertEqual(widget(second.metric, "Labeled in this dataset").value, "1 / 2")
        saved = self.session_rows(first)[0]["question_key"]
        run = second.session_state["run"]
        self.assertNotEqual(run["queue"][run["position"]]["question_key"], saved)  # Restored question is skipped.

    def test_restored_rows_are_not_sent_back_and_new_saves_are_stored(self):
        self.label_one(self.start())
        second = self.start()
        self.assertEqual(self.browser.calls[-1]["put"], 0)
        self.label_one(second)
        self.assertEqual(len(self.browser.stored()), 2)

    def test_forget_needs_confirmation_and_keeps_this_session(self):
        app = self.start()
        self.label_one(app)
        widget(app.button, "Forget responses stored in this browser").click().run()
        self.assertEqual(len(self.browser.stored()), 1)  # Asking does not delete.
        widget(app.button, "Cancel").click().run()
        self.assertEqual(len(self.browser.stored()), 1)
        widget(app.button, "Forget responses stored in this browser").click().run()
        widget(app.button, "Forget").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(self.browser.stored(), [])
        self.assertEqual(len(self.session_rows(app)), 1)  # Session copy stays and is not re-stored.
        app.run()
        self.assertEqual(self.browser.stored(), [])
        self.assertEqual(self.session_rows(self.start()), [])  # A reload no longer restores them.

    def test_storage_error_warns_and_stops_requests(self):
        self.browser.error = "QuotaExceededError"
        app = self.start()
        self.assertFalse(app.exception)
        self.assertTrue(any("QuotaExceededError" in message.value for message in app.warning))
        calls = len(self.browser.calls)
        self.label_one(app)
        self.assertEqual(len(self.browser.calls), calls)
        self.assertEqual(len(self.session_rows(app)), 1)  # Labeling still works.

    def test_invalid_stored_rows_are_reported_not_merged(self):
        app = self.start()
        self.label_one(app)
        for row in self.browser.rows.values():
            row["annotator_id"] = "someone-else"
        second = self.start()
        self.assertFalse(second.exception)
        self.assertEqual(self.session_rows(second), [])
        self.assertTrue(any("could not be restored" in message.value for message in second.warning))


if __name__ == "__main__":
    unittest.main()
