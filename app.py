"""Standalone Streamlit Community Cloud app backed by a remote static dataset."""
from __future__ import annotations

import hashlib
import os
import secrets
import time
from collections import Counter
from datetime import datetime, timezone
from urllib.parse import urlsplit
from uuid import uuid4

import streamlit as st
from PIL import Image

import browser_store

from labeling import (
    REVIEW_CHOICES, REVIEW_QUESTIONS, derive_human_labels,
    annotation_statistics, flag_label, next_question_position, random_queue, validity_flags,
    parse_responses, digest,
)
from remote_data import (
    DEFAULT_DATASET, chart_image, fetch_bytes, import_progress, index_remote_dataset,
    load_generation_dataset, match_source, parse_manifest, response_bytes,
)


def setting(name: str) -> str:
    value = os.environ.get(name, "")
    try:
        value = st.secrets.get(name, value)
    except st.errors.StreamlitSecretNotFoundError:
        pass
    return str(value).strip()


@st.cache_data(show_spinner="Loading dataset manifest…", ttl=300, max_entries=4)
def cached_manifest(url: str) -> list[dict]:
    return parse_manifest(fetch_bytes(url, 1024 * 1024), url)


@st.cache_data(show_spinner="Loading questions from the dataset server. The first load may take a minute…", max_entries=3)
def cached_dataset(spec: dict) -> dict:
    if spec.get("metadata_format") == "generation-jsonl":
        return load_generation_dataset(spec)
    return index_remote_dataset(spec, fetch_bytes(spec["metadata_url"]))


@st.cache_data(show_spinner="Loading chart…", ttl=3600, max_entries=8)
def cached_chart_image(url: str, expected_hash: str | None) -> Image.Image:
    return chart_image(fetch_bytes(url, 32 * 1024 * 1024), expected_hash)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def recovery_downloads() -> None:
    """Keep completed work downloadable even while the dataset server is unavailable."""
    for key, rows in st.session_state.get("response_streams", {}).items():
        if rows:
            st.sidebar.download_button("Download saved responses", response_bytes(rows),
                                       file_name=f"responses-{key[:8]}.jsonl",
                                       mime="application/x-ndjson", on_click="ignore", key=f"recover:{key}")


def open_next_unanswered_tab(widget_key: str, answered: int, tab_labels: list[str]) -> None:
    """After an answer, select the first unanswered review tab after it, wrapping around.

    Stays on the current tab when every question is answered, so editing an earlier answer does not move the view.
    """
    count = len(REVIEW_QUESTIONS)
    for offset in range(1, count):
        index = (answered + offset) % count
        if st.session_state.get(f"{widget_key}:{REVIEW_QUESTIONS[index]['key']}") is None:
            st.session_state[f"{widget_key}:review_tab"] = tab_labels[index]
            return


def answered_tab_style(choices: dict) -> str:
    """CSS that marks answered review tabs green; labels stay Q1..Q7 because tab state is keyed by label."""
    selectors = ", ".join(f'.st-key-review_tabs [role="tab"]:nth-of-type({index})'
                          for index, choice in enumerate(choices.values(), start=1) if choice is not None)
    if not selectors:
        return "<style></style>"
    return f"<style>{selectors} {{ color: #15803d; background-color: #dcfce7; padding: 0 0.4rem; border-radius: 0.25rem; }}</style>"


def sync_browser_store(stream_key: str, dataset: dict, entries: list[dict], annotator: str,
                       source_sha256: str | None) -> None:
    """Mirror this stream's saved responses into browser storage; restore them once per session."""
    streams = st.session_state["response_streams"]
    state = st.session_state.setdefault("browser_store", {}).setdefault(stream_key, {
        "acked": set(), "restored": False, "restored_count": 0, "restore_error": None,
        "forget": None, "confirm_forget": False, "error": None,
    })
    if state["error"]:
        st.warning(f"Responses are not being kept in this browser ({state['error']}). Download them to keep them.")
        return
    pending = [row for row in streams[stream_key] if row["question_key"] not in state["acked"]]
    event = browser_store.sync(stream_key, pending, restore=not state["restored"], forget=state["forget"])
    if isinstance(event, dict) and event.get("stream") == stream_key:
        if event.get("error"):
            state["error"] = event["error"]
            st.rerun()
        if state["forget"] and event.get("forgotten") == state["forget"]:
            state["forget"] = None
            st.toast("The responses stored in this browser were forgotten.")
        state["acked"].update(event.get("stored") or [])
        restored = event.get("restored")
        if isinstance(restored, list) and not state["restored"]:
            state["restored"] = True
            known = {row["question_key"] for row in streams[stream_key]}
            try:
                merged = import_progress(dataset, restored, annotator, source_sha256,
                                         {entry["question_key"] for entry in entries}, streams[stream_key])
            except (ValueError, TypeError, KeyError) as error:
                state["restore_error"] = str(error)
            else:
                state["acked"].update(row["question_key"] for row in restored)  # Only rows that are in storage.
                state["restored_count"] = sum(row["question_key"] not in known for row in merged)
                if state["restored_count"]:
                    # Replace the list only with a rerun: main() still holds the old list in this run.
                    streams[stream_key] = merged
                    st.session_state.pop("context", None)
                    st.rerun()
    if state["restored_count"]:
        st.caption(f"Restored {state['restored_count']} responses saved in this browser.")
    if state["restore_error"]:
        st.warning(f"Responses stored in this browser could not be restored: {state['restore_error']}")
    if state["confirm_forget"]:
        st.warning("Delete the copy of your responses stored in this browser for this annotator and dataset? "
                   "Responses already in this session stay until you reload; download them first if you need them.")
        confirm, cancel = st.columns(2)
        if confirm.button("Forget", type="primary", key=f"forget_confirm:{stream_key}"):
            state.update(confirm_forget=False, forget=str(uuid4()),
                         acked={row["question_key"] for row in streams[stream_key]})
            st.rerun()
        if cancel.button("Cancel", key=f"forget_cancel:{stream_key}"):
            state["confirm_forget"] = False
            st.rerun()
    elif st.button("Forget responses stored in this browser", key=f"forget:{stream_key}"):
        state["confirm_forget"] = True
        st.rerun()


def advance_question(run: dict, *, target: int | None = None, action: str = "next") -> None:
    """Advance without dropping intervening questions when staying on a chart."""
    if run.get("relabeling") and action != "next":
        return
    position = run["position"]
    if action in ("skip_question", "same_graph"):
        run.setdefault("skipped_questions", set()).add(run["queue"][position]["question_key"])
    if target is not None and target != position + 1:
        run["queue"].insert(position + 1, run["queue"].pop(target))
    run.update(
        position=position + 1, revealed=False, labels_before_reveal=None, choices_before_reveal=None,
        validity_displayed_at=None, presented_at=now(), started=time.monotonic(),
        selection_action=action,
        sampling_strategy=("source_file_order" if run.get("relabeling")
                           else "uniform_random_same_graph_without_replacement" if action == "same_graph"
                           else "uniform_random_without_replacement"),
    )


def render_statistics(panel, entries: list[dict], responses: list[dict], annotator: str, dataset_name: str) -> None:
    stats = annotation_statistics(entries, responses)
    with panel:
        st.caption(f"Dataset: {dataset_name} · Annotator: {annotator} · Only saved responses for questions currently in this dataset are included.")
        columns = st.columns(4)
        columns[0].metric("Available questions", stats["total"])
        columns[1].metric("Graphs with questions", stats["graphs"])
        columns[2].metric("Saved reviews", stats["reviewed"])
        columns[3].metric("Review coverage", f"{stats['reviewed'] / stats['total']:.1%}" if stats["total"] else "N/A")
        st.markdown("**Model validity distribution — all available questions**")
        st.dataframe(stats["strata"], hide_index=True, width="stretch")
        st.markdown("**Model vs. human agreement — final saved labels**")
        st.caption("Human labels are the reference; model validator flags are predictions. Data and visual / semantic validity are evaluated separately. Agreement is the fraction of comparable pairs with matching labels.")

        def formatted(rows: list[dict]) -> list[dict]:
            return [{key: ("N/A" if value is None else f"{value:.1%}") if key in {"Agreement", "Precision", "Recall", "F1"} else value
                     for key, value in row.items()} for row in rows]

        st.dataframe(formatted([{key: value for key, value in row.items() if " / Model " not in key}
                                for row in stats["dimensions"]]), hide_index=True, width="stretch")
        st.markdown("**Precision, recall, and F1 — positive class specified per row**")
        st.caption("Precision: among model predictions of the specified class, how many humans labeled that class? Recall: among human labels of that class, how many the model found? F1 is their harmonic mean. Human support counts reference examples. N/A means a zero denominator.")
        st.dataframe(formatted(stats["classes"]), hide_index=True, width="stretch")
        st.markdown("**Confusion counts — human reference / model prediction**")
        st.dataframe([{key: value for key, value in row.items() if key == "Validity" or " / Model " in key}
                      for row in stats["dimensions"]], hide_index=True, width="stretch")
        st.caption("Metrics compare the saved human validity flags with the model flags. In seven-question reviews, Yes fails questions 1 and 7; No fails questions 3–6. Question 2 does not affect flags. Partly and Unsure human flags and missing model flags are excluded from binary metrics per axis; Partly is counted separately. Exclusion reasons can overlap. Metrics include earlier reviews and use final labels, which may have been edited after seeing model feedback.")
        st.caption(f"Reviews marked as having model feedback displayed before saving: {stats['feedback_seen']}. Older records may not track this.")
        if not stats["reviewed"]:
            st.info("Save a review with Save and next to populate agreement, precision, and recall.")


def main() -> None:
    st.set_page_config(page_title="Question labeling", layout="wide")
    stats_panel = st.expander("Dataset statistics and validator agreement", expanded=False)
    st.title("Question labeling")
    st.write("Answer all seven questions to preview the flags that will be saved. Display validity reveals the model judgments. Your choices and notes stay editable. Save and next saves your final response and advances.")
    manifest_url = setting("REMOTE_MANIFEST_URL")
    uploaded_source = None
    with st.sidebar:
        st.header("Labeling session")
        annotator = st.text_input("Annotator ID", help="Use your own stable ID when resuming.").strip()
        relabeling = st.selectbox("Mode", ["Label dataset", "Relabel a response file"]) == "Relabel a response file"
        if relabeling:
            uploaded_source = st.file_uploader("Upload original responses to relabel", type=["jsonl"], key="relabel_source")
            st.caption("Original labels stay hidden. Questions follow file order; skipping is disabled.")
        if st.button("Refresh remote dataset"):
            cached_manifest.clear()
            cached_dataset.clear()
            cached_chart_image.clear()
            st.session_state.pop("context", None)
            st.rerun()
        st.warning("Saved responses are also kept in this browser and restored when you return with the same annotator ID and dataset. That copy stays in this browser only, so download your responses regularly as a backup.")

    try:
        specs = cached_manifest(manifest_url) if manifest_url else [DEFAULT_DATASET.copy()]
    except (OSError, ValueError, TypeError) as error:
        st.error(f"Could not load the dataset manifest: {error}")
        recovery_downloads()
        return
    spec = st.sidebar.selectbox("Dataset", specs, index=0 if len(specs) == 1 else None,
                                placeholder="Select a dataset", format_func=lambda value: value["name"])
    if spec is None or not annotator:
        st.info("Select a dataset and enter your annotator ID to begin.")
        recovery_downloads()
        return
    dataset_name = spec["name"]
    source_sha256, source_name = None, None
    source_by_key = {}
    try:
        dataset = cached_dataset(spec)
        entries = dataset["entries"]
        if relabeling:
            if uploaded_source is None:
                st.info("Upload the original labeler's JSONL file in the sidebar to begin relabeling.")
                recovery_downloads()
                return
            source_payload = uploaded_source.getvalue()
            source_name = uploaded_source.name
            source_sha256 = hashlib.sha256(source_payload).hexdigest()
            source_rows, malformed = parse_responses(source_payload)
            if malformed:
                raise ValueError(f"The original response file has {malformed} malformed rows. Repair it before relabeling.")
            entries = match_source(dataset, source_rows)
            source_by_key = {row["question_key"]: row for row in reversed(source_rows)}
    except (OSError, ValueError, TypeError) as error:
        st.error(f"Could not load this labeling session: {error}")
        recovery_downloads()
        return

    stream_key = digest([spec["id"], spec["version"], annotator, source_sha256])
    streams = st.session_state.setdefault("response_streams", {})
    responses = streams.setdefault(stream_key, [])
    with st.sidebar:
        st.caption("Resume your own saved work (separate from the original relabel source)")
        progress_upload = st.file_uploader("Upload your previous progress", type=["jsonl"], key=f"progress:{stream_key}")
        if st.button("Import progress", disabled=progress_upload is None):
            try:
                imported, malformed = parse_responses(progress_upload.getvalue())
                if malformed:
                    raise ValueError(f"Progress contains {malformed} malformed rows.")
                streams[stream_key] = import_progress(dataset, imported, annotator, source_sha256,
                                                      {entry["question_key"] for entry in entries}, responses)
            except (ValueError, TypeError) as error:
                st.error(f"Progress was not imported: {error}")
            else:
                st.session_state.pop("context", None)
                st.rerun()
        if responses:
            st.download_button("Download responses (JSONL)", response_bytes(responses),
                               file_name=f"{spec['id']}-{'relabels' if relabeling else 'labels'}-{stream_key[:8]}.jsonl",
                               mime="application/x-ndjson", on_click="ignore")
        sync_browser_store(stream_key, dataset, entries, annotator, source_sha256)
        st.caption(f"Dataset version: {spec['version']}")

    completed = {row["question_key"] for row in responses}
    render_statistics(stats_panel, entries, responses, annotator, dataset_name)
    if relabeling:
        stats_panel.caption("Statistics cover only questions in the uploaded source file and your responses.")
    context = (stream_key, dataset["metadata_sha256"])
    if st.session_state.get("context") != context:
        seed = secrets.randbits(64)
        remaining_counts = Counter(entry["stratum"] for entry in entries if entry["question_key"] not in completed)
        st.session_state.context = context
        st.session_state.run = {
            "session_id": str(uuid4()), "seed": seed,
            "queue": ([entry for entry in entries if entry["question_key"] not in completed]
                      if relabeling else random_queue(entries, completed, seed)),
            "relabeling": relabeling,
            "position": 0, "revealed": False, "presented_at": now(),
            "labels_before_reveal": None, "choices_before_reveal": None, "validity_displayed_at": None,
            "skipped_charts": set(), "skipped_questions": set(),
            "selection_action": "initial", "sampling_strategy": "source_file_order" if relabeling else "uniform_random_without_replacement",
            "started": time.monotonic(), "stratum_remaining_at_start": dict(remaining_counts),
        }
    run = st.session_state.run
    while run["position"] < len(run["queue"]) and (
        run["queue"][run["position"]]["question_key"] in completed
        or run["queue"][run["position"]]["offset"] in run["skipped_charts"]
    ):
        advance_question(run)
    total = len(entries)
    completed_count = sum(entry["question_key"] in completed for entry in entries)
    with st.sidebar:
        st.metric("Relabeled from source file" if relabeling else "Labeled in this dataset", f"{completed_count} / {total}")
        if relabeling:
            st.caption(f"Source: {source_name} · {total} unique questions")
        if run["skipped_charts"] or run["skipped_questions"]:
            st.caption("Skipped items are not labels. Refresh the remote dataset to bring them back.")
    if run["position"] >= len(run["queue"]):
        if run["skipped_charts"] or run["skipped_questions"]:
            st.info("No questions remain in this queue. Some were skipped without labels; refresh the remote dataset to review them.")
        else:
            st.success("All questions in this assignment have been reviewed. Download your responses before closing.")
        return

    entry = run["queue"][run["position"]]
    record = dataset["records"][entry["offset"]]
    question = record["graph"]["questions"][entry["question_index"]]
    image = record["images"][0]
    image_url = entry["image_url"]
    try:
        cached_chart_image(image_url, image.get("sha256"))
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        st.error(f"Cannot load the chart for graph {entry['graph_id']}: {error}")
        st.caption("Retry after the server image is restored. Skipping is disabled during relabeling." if relabeling
                   else "Retry, or skip this chart without saving labels.")
        retry, skip = st.columns(2)
        if retry.button("Retry image"):
            cached_chart_image.clear()
            st.rerun()
        if skip.button("Skip chart", disabled=relabeling):
            run["skipped_charts"].add(entry["offset"])
            advance_question(run, action="skip_chart")
            st.rerun()
        return

    chart_col, question_col = st.columns([3, 2], gap="large")
    with chart_col:
        st.image(image_url, width="stretch")
        st.caption(f"Graph {entry['graph_id']} · {urlsplit(image_url).path.rsplit('/', 1)[-1]}")
        with st.expander("Open chart at original resolution"):
            st.image(image_url, width="content")
    with question_col:
        st.subheader("Question")
        st.write(question["question"])
        st.markdown("**Proposed answer**")
        st.write(question.get("answer", "(No answer supplied)"))
        if question.get("explanation"):
            st.markdown("**Explanation to validate**")
            st.write(question["explanation"])
        allowed_context = record.get("dataset", {})
        if allowed_context.get("sanitized_description"):
            with st.expander("Allowed dataset context"):
                st.write(allowed_context["sanitized_description"])
        else:
            st.caption("No sanitized dataset context is available; judge visual validity using the chart and question.")

        random_target = next_question_position(
            run["queue"], run["position"], completed, run.get("skipped_charts", set()),
        )
        graph_target = next_question_position(
            run["queue"], run["position"], completed, run.get("skipped_charts", set()), same_graph=True,
        )
        skip_question, same_graph = st.columns(2)
        if skip_question.button(
            "Skip question", disabled=relabeling or random_target is None,
            help=("Skipping is disabled during relabeling." if relabeling else
                  "Skip without saving and show the next random question. Skipped questions return after reloading."
                  if random_target is not None else "No other unreviewed questions remain in this session."),
        ):
            advance_question(run, target=random_target, action="skip_question")
            st.rerun()
        if same_graph.button(
            "Different question from same graph", disabled=relabeling or graph_target is None,
            help=("Changing questions without saving is disabled during relabeling." if relabeling else
                  "Skip without saving and show another random question from this chart."
                  if graph_target is not None else "No other unreviewed questions from this chart remain in this session."),
        ):
            advance_question(run, target=graph_target, action="same_graph")
            st.rerun()

        with st.expander("Labeling guidelines"):
            st.markdown(
                "Answer each question literally. **Yes** to question 1 (answer leakage) or 7 (required outside knowledge) fails that visual check. **No** to question 3 (readability) or 4 (chart necessity) also fails visual validity. **No** to question 5 (answer correctness) or 6 (values in the question) fails data validity.\n\n"
                "Any definite failure makes its flag **false**, even if another check is Partly or Unsure. Otherwise, any **Partly** yields `partly`, then any **Unsure** yields `null`; all passing checks yield **true**. Rate question 2 from **1** (does not support the task) to **5** (fully supports it); it is saved separately and does not affect flags.\n\n"
                "If the question contains no factual values to check, answer **Not applicable** to question 6; it passes like **Yes**. Judge the answer and explanation together in question 5. Use **Unsure** when evidence is insufficient. Hover over each question's help icon for detailed guidance and examples."
            )
        widget_key = f"{run['session_id']}:{entry['question_key']}"
        if st.button(
            "All okay", key=f"{widget_key}:all_okay",
            help="Set all seven answers to passing values: a chart design rating of 5 and Not applicable for question 6 (no values in the question). You can edit them before saving with Save and next.",
        ):
            for item in REVIEW_QUESTIONS:
                st.session_state[f"{widget_key}:{item['key']}"] = item.get("all_okay_choice", item.get("passing_choice", 5))
        choices = {}
        tab_labels = [f"Q{number}" for number in range(1, len(REVIEW_QUESTIONS) + 1)]
        # Tracked tab state (on_change="rerun") lets the answer callback select the next tab.
        # Every tab's content still runs, so all seven radios keep their values.
        with st.container(key="review_tabs"):
            review_tabs = st.tabs(tab_labels, key=f"{widget_key}:review_tab", on_change="rerun")
        for index, (tab, item) in enumerate(zip(review_tabs, REVIEW_QUESTIONS)):
            with tab:
                choices[item["key"]] = st.radio(
                    item["label"], item.get("choices", REVIEW_CHOICES) if "passing_choice" in item else [1, 2, 3, 4, 5],
                    index=None, horizontal=True, key=f"{widget_key}:{item['key']}", help=item["help"],
                    on_change=open_next_unanswered_tab, args=(widget_key, index, tab_labels),
                )
        st.html(answered_tab_style(choices))
        unanswered = [f"Q{number}" for number, choice in enumerate(choices.values(), start=1) if choice is None]
        st.caption(f"Answered {len(choices) - len(unanswered)} of {len(choices)}" +
                   (f" · Remaining: {', '.join(unanswered)}" if unanswered else " · All questions answered"))
        notes = st.text_area("Notes (optional)", key=f"{widget_key}:notes")
        ready = all(choice is not None for choice in choices.values())
        human_labels = derive_human_labels(choices)
        st.markdown("**Validity flags**")
        human_col, model_col = st.columns(2)
        human_feedback = human_col.empty()
        model_feedback = model_col.empty()
        reveal_action, next_action = st.columns(2)
        if reveal_action.button("Display validity", disabled=not ready or run["revealed"]):
            run.update(revealed=True, validity_displayed_at=now(),
                       labels_before_reveal=human_labels.copy(), choices_before_reveal=choices.copy())
        flags = validity_flags(question)
        with human_feedback.container():
            st.markdown("**Your flags to save**")
            if ready:
                for field in ("data_valid", "visual_valid"):
                    value = human_labels[field]
                    serialized = "true" if value is True else "false" if value is False else '"partly"' if value == "partly" else "null (Unsure)"
                    color = "green" if value is True else "red" if value is False else "orange" if value == "partly" else "gray"
                    st.markdown(f"{field}: :{color}[**{serialized}**]")
            else:
                st.caption("Answer all seven questions to preview your flags.")
        with model_feedback.container():
            st.markdown("**LLM flags**")
            for field in ("data_valid", "visual_valid"):
                if run["revealed"]:
                    color = "green" if flags[field] is True else "red" if flags[field] is False else "gray"
                    reason = flags.get("data_reason" if field == "data_valid" else "visual_reason")
                    st.markdown(f"{field}: :{color}[**Model: {flag_label(flags[field])}**]", help=reason)
                else:
                    st.caption(f"{field}: Model hidden")
        st.caption("Choices stay editable. Save and next saves. Hover over a model judgment for its reason.")
        if next_action.button("Save and next", type="primary", disabled=not ready):
            response = {
                "schema_version": 7, "annotation_id": str(uuid4()),
                "question_key": entry["question_key"], "annotator_id": annotator,
                "session_id": run["session_id"], "presented_at": run["presented_at"],
                "submitted_at": now(), "duration_seconds": round(time.monotonic() - run["started"], 3),
                "dataset_name": dataset_name, "dataset_id": spec["id"], "dataset_version": spec["version"],
                "source": {"manifest_url": manifest_url, "metadata_url": spec["metadata_url"],
                           "metadata_sha256": dataset["metadata_sha256"], "line": entry["line"],
                           "original_record": record.get("source", {})},
                "graph_id": entry["graph_id"], "prefix_id": record.get("prefix_id"),
                "graph_accepted": record.get("accepted"), "source_dataset_id": allowed_context.get("id"),
                "question_index": entry["question_index"], "question_id": question.get("id", question.get("question_id")),
                "question": question, "dataset": allowed_context,
                "graph": {key: value for key, value in record["graph"].items() if key != "questions"},
                "image_url": image_url, "image_metadata_path": image.get("original_path", image["path"]),
                "image_selected": bool(image.get("selected")),
                "model_labels": validity_flags(question),
                "model_feedback_displayed": run["revealed"],
                "validity_displayed_at": run["validity_displayed_at"],
                "labels_before_reveal": run["labels_before_reveal"],
                "choices_before_reveal": run["choices_before_reveal"],
                "labels_changed_after_reveal": run["revealed"] and run["labels_before_reveal"] != human_labels,
                "choices_changed_after_reveal": run["revealed"] and run["choices_before_reveal"] != choices,
                "human_labels": human_labels,
                "human_choices": choices, "notes": notes,
                "sampling": {"strategy": run.get("sampling_strategy", "uniform_random_without_replacement"),
                             "selection_action": run.get("selection_action", "initial"),
                             "skipped_questions_in_session": len(run.get("skipped_questions", set())),
                             "skipped_charts_in_session": len(run.get("skipped_charts", set())),
                             "stratum": entry["stratum"], "seed": run["seed"], "draw_index": run["position"],
                             "stratum_population": dict(Counter(item["stratum"] for item in entries)),
                             "stratum_remaining_at_start": run["stratum_remaining_at_start"]},
            }
            if relabeling:
                original = source_by_key[entry["source_question_key"]]
                response["relabel_source"] = {
                    "file_name": source_name, "file_sha256": source_sha256,
                    "question_key": original["question_key"],
                    "annotation_id": original.get("annotation_id"),
                    "annotator_id": original.get("annotator_id"),
                }
            try:
                response_bytes([response])  # Validate serialization before changing progress.
                if entry["question_key"] not in {row["question_key"] for row in responses}:
                    responses.append(response)
            except (OSError, ValueError, TimeoutError) as error:
                st.error(f"Labels were not saved. Stay on this question and retry Save and next: {error}")
            else:
                advance_question(run)
                st.rerun()


if __name__ == "__main__":
    main()
