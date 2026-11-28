"""Create a portable static labeling bundle to upload anywhere on file.biolab.si."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from labeling import load_chart_image, selected_image
from remote_data import FORMAT


def prepare_bundle(dataset: Path, output: Path, dataset_id: str, version: str, name: str | None = None) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", dataset_id):
        raise ValueError("Dataset ID must use letters, digits, dots, underscores, or hyphens.")
    if not version.strip():
        raise ValueError("Provide a nonempty dataset version.")
    dataset = dataset.resolve()
    output = output.absolute()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Choose a new output folder.")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {"charts": 0, "questions": 0}
    seen = set()
    with tempfile.TemporaryDirectory(prefix=".label-bundle-", dir=output.parent) as temporary:
        staging = Path(temporary) / "bundle"
        target = staging / dataset_id
        (target / "images").mkdir(parents=True)
        with (dataset / "metadata.jsonl").open("rb") as source, \
                (target / "metadata.jsonl").open("w", encoding="utf-8", newline="\n") as destination:
            for number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    graph = record.get("graph") or {}
                    questions = graph.get("questions") or []
                    if not questions:
                        continue
                    if not isinstance(questions, list) or any(not isinstance(q, dict) or not isinstance(q.get("question"), str)
                                                               or not q["question"].strip() for q in questions):
                        raise ValueError("Invalid question list")
                    graph_id = next((record.get(key) for key in ("id", "graph_id", "chart_id", "prefix_id")
                                     if record.get(key) is not None), None)
                    if graph_id is None or str(graph_id) in seen:
                        raise ValueError("Chart IDs must be present and unique")
                    seen.add(str(graph_id))
                    image, path = selected_image(record, dataset)
                    if path is None:
                        raise ValueError("Selected/final image is missing or empty")
                    load_chart_image(path)  # Refuse broken images; never silently shrink an assignment.
                    image_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                    filename = image_hash + path.suffix.lower()
                    shutil.copy2(path, target / "images" / filename)
                    original_hash = hashlib.sha256(line).hexdigest()
                    compact = {
                        "id": graph_id, "prefix_id": record.get("prefix_id"), "accepted": record.get("accepted"),
                        "dataset": {key: value for key, value in (record.get("dataset") or {}).items()
                                    if key in {"id", "name", "description", "sanitized_description"}},
                        "graph": {key: value for key, value in graph.items()
                                  if key in {"type", "title", "description", "short_description", "code", "questions"}},
                        "images": [{"path": f"images/{filename}", "selected": bool(image.get("selected")),
                                    "sha256": image_hash, "original_path": image["path"]}],
                        "source": {"line": number, "record_sha256": original_hash},
                    }
                    destination.write(json.dumps(compact, ensure_ascii=False, allow_nan=False) + "\n")
                    counts["charts"] += 1
                    counts["questions"] += len(questions)
                except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                    raise ValueError(f"Cannot export metadata line {number}: {error}") from error
        if not counts["questions"]:
            raise ValueError("The dataset has no questions to export.")
        manifest = {"format": FORMAT, "datasets": [{"id": dataset_id, "name": name or dataset_id,
                    "version": version, "metadata": f"{dataset_id}/metadata.jsonl",
                    "metadata_sha256": hashlib.sha256((target / "metadata.jsonl").read_bytes()).hexdigest(),
                    **counts}]}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Folder containing metadata.jsonl and images")
    parser.add_argument("--output", type=Path, required=True, help="New output folder; existing folders are never overwritten")
    parser.add_argument("--dataset-id", required=True, help="Stable ID, independent of folder or URL")
    parser.add_argument("--version", required=True, help="Freeze this version during annotation; change it for revised data")
    parser.add_argument("--name", help="Dataset name displayed in the app")
    args = parser.parse_args()
    try:
        counts = prepare_bundle(args.dataset, args.output, args.dataset_id, args.version, args.name)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Created {args.output}: {counts['charts']} charts, {counts['questions']} questions")
    print("Upload this folder's contents to file.biolab.si and configure REMOTE_MANIFEST_URL.")


if __name__ == "__main__":
    main()
