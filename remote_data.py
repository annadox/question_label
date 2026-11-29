"""Remote static bundles and portable annotation identities; no Streamlit dependency."""
from __future__ import annotations

import hashlib
import json
from io import BytesIO
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen

from PIL import Image

from labeling import digest, stratum_name, validity_flags

FORMAT = "question-label/v1"
DEFAULT_DATASET = {
    "id": "main_dataset2_subset", "name": "main_dataset2_subset", "version": "v1",
    "metadata_url": "https://file.biolab.si/llm-chart-generation/main_dataset2_subset/metadata.jsonl",
    "metadata_format": "generation-jsonl",
}


def select_remote_image(record: dict) -> dict:
    """Use the selected iteration, otherwise the latest _itN image, as in the local app."""
    images = [image for image in record.get("images", [])
              if isinstance(image, dict) and isinstance(image.get("path"), str) and image["path"]]
    if not images:
        raise ValueError("Chart has no image path")

    def iteration(image):
        try:
            filename = urlsplit(image["path"]).path.rsplit("/", 1)[-1]
            return int(filename.rsplit(".", 1)[0].rsplit("_it", 1)[1])
        except (ValueError, IndexError):
            return -1

    return next((image for image in images if image.get("selected")), max(images, key=iteration))


def load_generation_dataset(spec: dict) -> dict:
    """Stream large generation JSONL; discard traces before caching compact review data."""
    request = Request(web_url(spec["metadata_url"]), headers={"User-Agent": "question-label-streamlit/1.0"})
    original_hash = hashlib.sha256()
    total_bytes, number = 0, 0
    compact = BytesIO()
    with urlopen(request, timeout=60) as response:
        while True:
            raw = response.readline(64 * 1024 * 1024 + 1)
            if not raw:
                break
            number += 1
            total_bytes += len(raw)
            if len(raw) > 64 * 1024 * 1024 or total_bytes > 512 * 1024 * 1024:
                raise ValueError("Generation metadata exceeds the streaming limit. Use prepare_bundle.py to publish a compact bundle.")
            original_hash.update(raw)
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
                graph = record.get("graph") or {}
                questions = graph.get("questions") or []
                if not questions:
                    continue
                graph_id = next((record.get(key) for key in ("id", "graph_id", "chart_id", "prefix_id")
                                 if record.get(key) is not None), None)
                image = select_remote_image(record)
                review_record = {
                    "id": graph_id, "prefix_id": record.get("prefix_id"), "accepted": record.get("accepted"),
                    "dataset": {key: value for key, value in (record.get("dataset") or {}).items()
                                if key in {"id", "name", "description", "sanitized_description"}},
                    "graph": {key: value for key, value in graph.items()
                              if key in {"type", "title", "description", "short_description", "code", "questions"}},
                    "images": [{key: image[key] for key in ("path", "selected", "sha256", "original_path") if key in image}],
                    "source": {"line": number, "record_sha256": hashlib.sha256(raw).hexdigest()},
                }
                compact.write((json.dumps(review_record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                raise ValueError(f"Invalid generation metadata at line {number}: {error}") from error
    checksum = original_hash.hexdigest()
    if spec.get("metadata_sha256") and checksum != spec["metadata_sha256"]:
        raise ValueError("Dataset checksum mismatch. Restore the original metadata on the server.")
    result = index_remote_dataset({key: value for key, value in spec.items() if key != "metadata_sha256"}, compact.getvalue())
    return {**result, "metadata_sha256": checksum, "source_bytes": total_bytes,
            "compact_bytes": compact.tell()}


def web_url(base: str, path: str = "") -> str:
    url = urljoin(base, path)
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password:
        raise ValueError("Dataset locations must be HTTP(S) URLs without embedded credentials.")
    return url


def fetch_bytes(url: str, limit: int = 64 * 1024 * 1024) -> bytes:
    request = Request(web_url(url), headers={"User-Agent": "question-label-streamlit/1.0"})
    with urlopen(request, timeout=60) as response:
        payload = response.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("Remote file is too large. Publish a compact labeling bundle using prepare_bundle.py.")
    return payload


def parse_manifest(payload: bytes, url: str) -> list[dict]:
    manifest = json.loads(payload)
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise ValueError(f"Expected a {FORMAT} manifest. Generate it with prepare_bundle.py.")
    datasets = manifest.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("The manifest must list at least one dataset.")
    found = set()
    result = []
    for item in datasets:
        if not isinstance(item, dict) or any(not isinstance(item.get(key), str) or not item[key].strip()
                                             for key in ("id", "version", "metadata")):
            raise ValueError("Every dataset needs nonempty id, version, and metadata strings.")
        if item["id"] in found:
            raise ValueError(f"Duplicate dataset ID: {item['id']}")
        found.add(item["id"])
        result.append({**item, "name": item.get("name") or item["id"],
                       "metadata_url": web_url(url, item["metadata"]), "manifest_url": url})
    return result


def snapshot_key(graph_id, question_index: int, question: dict) -> str:
    return digest([graph_id, question_index, question])


def index_remote_dataset(spec: dict, payload: bytes) -> dict:
    content_hash = hashlib.sha256(payload).hexdigest()
    if spec.get("metadata_sha256") and content_hash != spec["metadata_sha256"]:
        raise ValueError("Dataset checksum mismatch. Upload the complete bundle and refresh the dataset.")
    records, entries, snapshots = [], [], set()
    for number, raw in enumerate(payload.decode("utf-8-sig").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
            graph_id = record["id"]
            questions = record["graph"]["questions"]
            image = record["images"][0]
            if graph_id is None or not isinstance(questions, list) or not isinstance(image["path"], str):
                raise ValueError("Missing chart identity, questions, or image path")
            image_url = web_url(spec["metadata_url"], image["path"])
            if not isinstance(record.get("dataset", {}), dict):
                raise ValueError("Dataset context must be an object")
            offset = len(records)
            for qi, question in enumerate(questions):
                if not isinstance(question, dict) or not isinstance(question.get("question"), str) or not question["question"].strip():
                    raise ValueError("Question text must be nonempty")
                snapshot = snapshot_key(graph_id, qi, question)
                if snapshot in snapshots:
                    raise ValueError("Duplicate chart/question identity")
                snapshots.add(snapshot)
                entries.append({"question_key": digest([spec["id"], spec["version"], snapshot]),
                                "snapshot_key": snapshot, "graph_id": graph_id, "question_index": qi,
                                "offset": offset, "line": number, "image_url": image_url,
                                "stratum": stratum_name(validity_flags(question))})
            records.append(record)
        except (ValueError, TypeError, KeyError, IndexError) as error:
            raise ValueError(f"Invalid labeling metadata at line {number}: {error}") from error
    if not entries:
        raise ValueError("This dataset has no questions.")
    return {**spec, "entries": entries, "records": records, "metadata_sha256": content_hash}


def chart_image(payload: bytes, expected_hash: str | None = None) -> Image.Image:
    if expected_hash and hashlib.sha256(payload).hexdigest() != expected_hash:
        raise ValueError("Chart checksum mismatch. Restore the original image on the server.")
    with Image.open(BytesIO(payload)) as image:
        image.verify()
    with Image.open(BytesIO(payload)) as image:
        image.load()
        return image.copy()


def match_source(dataset: dict, rows: list[dict]) -> list[dict]:
    """Match complete snapshots, including files exported by the original local app."""
    if not rows:
        raise ValueError("The uploaded response file contains no questions.")
    available = {entry["snapshot_key"]: entry for entry in dataset["entries"]}
    selected, source_keys = {}, {}
    for row in rows:
        if row.get("dataset_id", dataset["id"]) != dataset["id"] or row.get("dataset_version", dataset["version"]) != dataset["version"]:
            raise ValueError("The uploaded file belongs to a different dataset ID or version.")
        if (not isinstance(row.get("question"), dict) or "graph_id" not in row
                or type(row.get("question_index")) is not int):
            raise ValueError("Every uploaded row needs graph_id, question_index, and the complete question snapshot.")
        snapshot = snapshot_key(row["graph_id"], row["question_index"], row["question"])
        if row["question_key"] in source_keys and source_keys[row["question_key"]] != snapshot:
            raise ValueError("The same source question key refers to different question snapshots.")
        source_keys[row["question_key"]] = snapshot
        if snapshot not in available:
            raise ValueError("An uploaded question is unavailable or changed. Select the matching dataset; partial relabeling is blocked.")
        entry = available[snapshot]
        selected.setdefault(entry["question_key"], {**entry, "source_question_key": row["question_key"]})
    return list(selected.values())


def import_progress(dataset: dict, rows: list[dict], annotator: str, source_hash: str | None,
                    allowed_keys: set[str], existing: list[dict]) -> list[dict]:
    """Validate the whole upload before merging, keeping relabel passes separate."""
    matched = match_source(dataset, rows)
    key_by_source = {entry["source_question_key"]: entry["question_key"] for entry in matched}
    # Repeated source keys must not conceal a different question snapshot.
    if len({row["question_key"] for row in rows}) != len(matched):
        raise ValueError("Progress contains duplicate or inconsistent question identities.")
    merged = {row["question_key"]: row for row in existing}
    for row in rows:
        if row.get("annotator_id") != annotator:
            raise ValueError("Progress belongs to another annotator. Use their ID only to resume their own pass.")
        relabel_source = row.get("relabel_source") or {}
        if not isinstance(relabel_source, dict) or relabel_source.get("file_sha256") != source_hash:
            raise ValueError("Progress belongs to another labeling mode or relabel source file.")
        key = key_by_source[row["question_key"]]
        if key not in allowed_keys:
            raise ValueError("Progress includes a question outside this assignment.")
        labels = row.get("human_labels")
        if not isinstance(labels, dict) or any(field not in labels or not
                (labels[field] is None or type(labels[field]) is bool or labels[field] == "partly")
                for field in ("data_valid", "visual_valid")):
            raise ValueError("Progress includes missing or invalid human labels.")
        normalized = {**row, "question_key": key}
        if key in merged and merged[key] != normalized:
            raise ValueError("Progress conflicts with a response already saved in this session.")
        merged[key] = normalized
    result = list(merged.values())
    response_bytes(result)  # Reject non-finite JSON values before mutating session state.
    return result


def response_bytes(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows).encode("utf-8")
