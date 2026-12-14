"""Shared review rubric, sampling, statistics, and local bundle preparation helpers."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from io import BytesIO, StringIO
from pathlib import Path

from PIL import Image


REVIEW_CHOICES = ["Yes", "No", "Unsure", "Partly"]
NOT_APPLICABLE = "Not applicable"


REVIEW_QUESTIONS = (
    {
        "key": "answer_in_question",
        "label": "1. Is the answer already contained in the question?",
        "passing_choice": "No",
        "help": (
            "Check whether the question states, paraphrases, or effectively gives away the requested answer. "
            "Try answering with the chart covered. Supplying the plotted values or intermediate results needed "
            "to calculate the answer also counts as leakage. For an axis-label question, copying the requested "
            "axis text into the wording gives it away. Definitions or background rules are allowed when the "
            "answer still requires reading the chart. Yes means the answer is contained in the question and "
            "fails this visual check; No means it is not. Partly means only part of the answer is supplied; "
            "Unsure means you cannot tell."
        ),
    },
    {
        "key": "chart_design_support",
        "label": "2. Does the chart type (design) support the type of question being asked?",
        "help": (
            "Rate how well the chart's design supports the requested task, independently of whether the "
            "proposed answer is correct. For a comparison between groups, the chart must actually display "
            "those groups and encode their values in a way that allows comparison. Consider whether its "
            "marks, axes, scales, grouping, and legend support the requested comparison, trend, distribution, "
            "or relationship. 1 = does not support the task; 2 = weak support with major limitations; "
            "3 = moderate support with noticeable limitations; 4 = good support with minor limitations; "
            "5 = fully supports the task. This rating is saved for analysis and does not change either validity flag."
        ),
    },
    {
        "key": "answer_readable",
        "label": "3. Can the answer actually be read from the chart?",
        "passing_choice": "Yes",
        "help": (
            "Judge whether an LLM given this chart image, the question, and the allowed sanitized dataset "
            "context should be able to read enough evidence to determine the answer. The relevant marks, "
            "categories, labels, and series must be distinguishable at the supplied image resolution. Simple "
            "arithmetic on readable values is allowed. Reasonable visual estimates are sufficient: extra "
            "decimal places in the reference answer or explanation do not fail this check if its approximate "
            "value and reasoning are recoverable from the axis, ticks, and marks. Respect units and axis "
            "multipliers. Choose No when the requested result requires hidden observations, an unreadable "
            "series, or precision the image cannot support. Assess readability here and proposed-answer "
            "correctness in question 5. Partly means only some required evidence is readable; Unsure means "
            "you cannot establish readability."
        ),
    },
    {
        "key": "chart_necessary",
        "label": "4. Is the chart even necessary to answer the question?",
        "passing_choice": "Yes",
        "help": (
            "Hide the chart and consider only the question, the allowed sanitized dataset context, and "
            "general knowledge. Could the question still be answered? Choose No if the answer is already "
            "provided in that text, follows from general knowledge alone, or can be calculated entirely "
            "from values supplied in the wording. A factually correct answer still fails this check if no "
            "chart reading is needed. Choose Yes when at least one necessary observation must come from "
            "the chart. The proposed answer and explanation are claims to evaluate, not extra evidence "
            "for this no-image check. Partly means only part of a multi-part question needs the chart; "
            "Unsure means you cannot decide."
        ),
    },
    {
        "key": "answer_correct",
        "label": "5. Is the answer correct?",
        "passing_choice": "Yes",
        "help": (
            "Verify the proposed answer and its supporting explanation against the available chart evidence "
            "and allowed context. Check every data-dependent claim, not just the final conclusion: recompute "
            "arithmetic, comparisons, differences, ratios, denominators, and threshold rules where possible. "
            "Respect units, axis scaling, processed quantities, and stated approximations; 'most' means more "
            "than half. A correct final answer does not excuse an incorrect or contradictory explanation. "
            "Reasonable estimates consistent with the chart are acceptable. Do not assume hidden raw data "
            "or treat the model's answer as evidence. Yes means the answer and supporting claims are correct; "
            "No means they are incorrect; Partly means some claims are correct and others are not. Use "
            "Unsure when the available evidence cannot establish correctness."
        ),
    },
    {
        "key": "question_value_correct",
        "label": "6. If a value is provided in the question, is that value correct?",
        "passing_choice": "Yes",
        # Not applicable passes like Yes, so flags match the earlier "answer Yes" rule.
        "choices": [*REVIEW_CHOICES, NOT_APPLICABLE],
        "all_okay_choice": NOT_APPLICABLE,
        "help": (
            "Check every value asserted as a chart or dataset fact in the question itself, including "
            "counts, percentages, comparisons, units, and scale factors. Distinguish a factual claim "
            "('group A has 20 observations') from a hypothetical rule or comparison threshold "
            "('which groups exceed 20?'); the latter need not be an observed chart value. Allow stated "
            "approximations supported by the chart. Choose Yes if all asserted values are correct. "
            "Choose Not applicable if the question contains no factual values to verify. Choose No for "
            "incorrect values, Partly for a mixture of correct and incorrect values, or Unsure if the "
            "available evidence cannot verify them. Correct values may still leak the answer; assess that "
            "separately in question 1."
        ),
    },
    {
        "key": "external_knowledge_required",
        "label": "7. Does answering the question require non-general external knowledge?",
        "passing_choice": "No",
        "help": (
            "Identify every factual premise or interpretation rule needed to answer. Ordinary language, "
            "chart reading, arithmetic, logic, and everyday meanings are allowed: higher temperatures "
            "indicate warmer conditions, and scoring more goals than an opponent means winning. "
            "Specialist knowledge, such as what PCA components mean or how to interpret them, is "
            "non-general unless the necessary definitions and rules are supplied in the chart, question, "
            "or sanitized dataset context. Other examples include unstated clinical thresholds, category-code "
            "mappings, causal mechanisms, and scientific explanations. Choose Yes if such outside knowledge "
            "is required, even if you personally know it; No if all necessary premises are supplied or "
            "general. A supplied definition is allowed when chart reading is still necessary. Assertions "
            "in the proposed answer cannot fill missing context. Partly means only some requested parts "
            "need outside knowledge; Unsure means you cannot tell."
        ),
    },
)


def derive_human_labels(choices: dict) -> dict:
    """Aggregate criterion validity; a definite failure wins over uncertainty.

    Keep Partly and Unsure distinct as in earlier two-check reviews. Not applicable,
    where a question offers it, passes. The design rating is deliberately
    independent of both flags.
    """
    def combine(keys: tuple[str, ...]):
        results = []
        for item in REVIEW_QUESTIONS:
            if item["key"] not in keys:
                continue
            choice = choices.get(item["key"])
            if choice in (None, "Unsure"):
                results.append(None)
            elif choice == "Partly":
                results.append("partly")
            elif choice in ("Yes", "No"):
                results.append(choice == item["passing_choice"])
            elif choice == NOT_APPLICABLE and choice in item.get("choices", ()):
                results.append(True)
            else:
                raise ValueError(f"Unknown review choice: {choice!r}")
        if False in results:
            return False
        if "partly" in results:
            return "partly"
        if None in results:
            return None
        return True

    return {
        "data_valid": combine(("answer_correct", "question_value_correct")),
        "visual_valid": combine(("answer_in_question", "answer_readable", "chart_necessary", "external_knowledge_required")),
    }


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def validity_flags(question: dict) -> dict:
    visual_field = next((key for key in ("vlisual_valid", "visual_valid", "valid") if key in question), None)
    visual = question.get(visual_field)
    data = question.get("data_valid")
    return {
        "data_valid": data if isinstance(data, bool) else None,
        "visual_valid": visual if isinstance(visual, bool) else None,
        "visual_field": visual_field,
        "data_reason": question.get("data_reason"),
        "visual_reason": question.get("visual_reason"),
    }


def flag_label(value: bool | None) -> str:
    return "Valid" if value is True else "Invalid" if value is False else "Not evaluated"


def stratum_name(flags: dict) -> str:
    return f"data={flag_label(flags['data_valid'])}; visual={flag_label(flags['visual_valid'])}"


def selected_image(record: dict, dataset_dir: Path) -> tuple[dict, Path | None]:
    images = [image for image in record.get("images", []) if isinstance(image, dict) and image.get("path")]
    if not images:
        return {}, None

    def iteration(image: dict) -> int:
        try:
            return int(Path(image["path"]).stem.rsplit("_it", 1)[1])
        except (ValueError, IndexError):
            return -1

    image = next((image for image in images if image.get("selected")), max(images, key=iteration))
    stored = Path(image["path"])
    candidates = [stored] if stored.is_absolute() else [dataset_dir / stored, dataset_dir / "images" / stored.name]
    return image, next((path.resolve() for path in candidates if path.is_file() and path.stat().st_size > 0), None)


def load_chart_image(path: Path) -> Image.Image:
    """Validate and decode the same image bytes that will be displayed."""
    payload = path.read_bytes()
    with Image.open(BytesIO(payload)) as check:
        check.verify()
    with Image.open(BytesIO(payload)) as image:
        image.load()
        return image.copy()


def random_queue(entries: list[dict], completed: set[str], seed: int) -> list[dict]:
    """Uniformly shuffle all remaining questions, without replacement or stratification."""
    queue = [entry for entry in entries if entry["question_key"] not in completed]
    random.Random(seed).shuffle(queue)
    return queue


def next_question_position(
    queue: list[dict], position: int, completed: set[str], skipped_charts: set[int],
    *, same_graph: bool = False,
) -> int | None:
    """Find the next eligible question in the shuffled queue, optionally on this chart.

    Use the metadata row offset to identify a chart even when graph IDs are
    missing or reused. Consumed questions stay behind the current position.
    """
    current_offset = queue[position]["offset"]
    for candidate_position in range(position + 1, len(queue)):
        candidate = queue[candidate_position]
        if candidate["question_key"] in completed or candidate["offset"] in skipped_charts:
            continue
        if not same_graph or candidate["offset"] == current_offset:
            return candidate_position
    return None


def annotation_statistics(entries: list[dict], responses: list[dict]) -> dict:
    """Evaluate model flags against final saved human labels, per validity axis."""
    keys = {entry["question_key"] for entry in entries}
    saved = {row["question_key"]: row for row in responses if row["question_key"] in keys}

    def ratio(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    dimensions = []
    classes = []
    for name, field in (("Data validity", "data_valid"), ("Visual / semantic validity", "visual_valid")):
        counts = Counter()
        human_unsure = human_partly = model_missing = 0
        for row in saved.values():
            human = row.get("human_labels", {}).get(field)
            model = row.get("model_labels", {}).get(field)
            human_partly += human == "partly"
            human_unsure += not isinstance(human, bool) and human != "partly"
            model_missing += not isinstance(model, bool)
            if not isinstance(human, bool) or not isinstance(model, bool):
                continue
            counts[(human, model)] += 1
        tp, tn = counts[(True, True)], counts[(False, False)]
        fp, fn = counts[(False, True)], counts[(True, False)]
        n = tp + tn + fp + fn
        dimensions.append({
            "Validity": name, "Comparable pairs": n,
            "Agreement": ratio(tp + tn, n),
            "Excluded pairs": len(saved) - n,
            "Human partly": human_partly,
            "Human unsure / missing": human_unsure, "Model not evaluated": model_missing,
            "Human valid / Model valid": tp, "Human invalid / Model invalid": tn,
            "Human invalid / Model valid": fp, "Human valid / Model invalid": fn,
        })
        for positive, true_positive, false_positive, false_negative in (("Valid", tp, fp, fn), ("Invalid", tn, fn, fp)):
            classes.append({
                "Validity": name, "Positive class": positive,
                "Precision": ratio(true_positive, true_positive + false_positive),
                "Recall": ratio(true_positive, true_positive + false_negative),
                "F1": ratio(2 * true_positive, 2 * true_positive + false_positive + false_negative),
                "Human support": true_positive + false_negative,
                "Model predictions": true_positive + false_positive,
            })
    return {
        "total": len(entries), "reviewed": len(saved),
        "graphs": len({entry["offset"] for entry in entries}),
        "dimensions": dimensions, "classes": classes,
        "feedback_seen": sum(row.get("model_feedback_displayed") is True for row in saved.values()),
        "strata": [{"Model validity combination": stratum, "Questions": count}
                   for stratum, count in sorted(Counter(entry["stratum"] for entry in entries).items())],
    }


def parse_responses(payload: bytes) -> tuple[list[dict], int]:
    """Read server-side or uploaded UTF-8 JSONL responses without modifying them."""
    rows = []
    malformed = 0
    for line in StringIO(payload.decode("utf-8-sig")):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("question_key"), str) or not row["question_key"]:
                raise ValueError("Invalid annotation row")
            rows.append(row)
        except ValueError:
            malformed += 1
    return rows, malformed
