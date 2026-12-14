# Question labeling — standalone Streamlit app

This folder is a complete repository. Copy its contents, including `.streamlit`
and `.gitignore`, into a new GitHub repository. It has no imports from the parent
project and needs no local dataset on the Streamlit host.

The app defaults to the published dataset at
<https://file.biolab.si/llm-chart-generation/main_dataset2_subset/>. It streams
`metadata.jsonl`, keeps only the question snapshots and review context in memory,
and fetches selected chart images on demand. No manifest, export, or Streamlit
Secrets setting is required for this dataset. Relabel files and your own progress
are still uploaded manually; no annotations are read from the dataset server.

The default dataset uses ID `main_dataset2_subset`, version `v1`, configured in
`remote_data.py`. Enter your annotator ID to begin. The first load downloads the
generation metadata (about 218 MB), then caches approximately 2.9 MB of compact
review data. Large LLM traces are discarded one record at a time. Later questions
reuse that compact cache. Use **Refresh remote dataset** to reload after a server
update; freeze the dataset and bump its version when the review evidence changes.
Images are decoded and checked on the app server before display, then displayed
from their original static URLs to avoid Streamlit Cloud's generated-media route.

An optional `REMOTE_MANIFEST_URL` setting overrides the default with a custom
manifest. Relative bundle paths let a compact bundle move without changing
question IDs. The existing dataset viewer's manifest has a different format;
use the optional exporter below for a custom compact bundle.

## 1. Optional: prepare a compact bundle for a different dataset

Skip this section for the already published `main_dataset2_subset` directory.

Run this on a computer/server with the original generation dataset and Python
3.12. The original metadata and image files are read only. Only the new output
folder is written. Export preserves complete question objects, sanitized
context, graph details, source provenance, and the selected image (or latest
iteration if no image is selected). Images are copied at their original
resolution. Large generation traces and intermediate images are omitted.

```bash
python -m pip install -r requirements.txt
python prepare_bundle.py --dataset /path/to/main_dataset2 --output ./bundle --dataset-id main_dataset2 --version v1
```

On Windows, replace `/path/to/main_dataset2` with your dataset folder, quoting
paths that contain spaces. On FRIDA the source might be
`/shared/workspace/biolab/andraz/main_dataset2`.

The output is:

```text
bundle/
├── manifest.json
└── main_dataset2/
    ├── metadata.jsonl
    └── images/
        └── <original-image-checksum>.png
```

Other original image extensions are preserved too. Export stops if any chart
with questions has a missing/corrupt selected image, missing/duplicate chart
identity, or malformed question; it does not silently reduce the assignment.
Charts without questions are omitted. An existing output folder is never
overwritten: choose a new folder to regenerate a bundle.

Upload **the contents of `bundle/`**, retaining their directory structure, to
any HTTP(S)-served folder on `file.biolab.si`. Do not upload datasets or labels
to GitHub. If you choose the example server folder `YOUR-FOLDER`, the manifest
would be `https://file.biolab.si/YOUR-FOLDER/manifest.json`. This is a placeholder,
not an existing server location. Metadata and image URLs must be directly
readable by the Streamlit server, without an interactive sign-in.

Keep the dataset ID and version fixed throughout labeling. For revised
questions, images, or context, publish a new version and bundle. Checksums
detect incomplete uploads. A question key depends on dataset ID, version,
graph ID, question index, and the complete question snapshot, never an
absolute filesystem path or URL.

For multiple datasets, export each separately, upload their dataset
subdirectories next to each other, and combine their `datasets` entries into
one `manifest.json`. Dataset IDs must be unique. Metadata should stay compact:
the app limits a compact metadata response to 64 MiB and a chart image to 32 MiB.
Generation JSONL uses streaming limits of 512 MiB total and 64 MiB per record.
For a custom manifest pointing at original generation metadata, add
`"metadata_format": "generation-jsonl"` to its dataset entry. Its `metadata`
value can be an absolute URL to `metadata.jsonl`. The selected iteration wins;
if no iteration is selected, the highest `_itN` iteration is used.

## 2. Deploy on Streamlit Community Cloud

1. Copy this entire folder's **contents** to the root of a new GitHub repository
   and push it. The root must contain `app.py`, `labeling.py`, `remote_data.py`,
   `browser_store.py`, `prepare_bundle.py`, `requirements.txt`, `LICENSE`, and `.streamlit/`.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and connect GitHub.
3. Choose **Create app**, the repository/branch, and main file path **`app.py`**.
4. In **Advanced settings**, choose **Python 3.12**. Leave **Secrets** empty to
   use the default published dataset. Only for a custom manifest, set:

   ```toml
   REMOTE_MANIFEST_URL = "https://file.biolab.si/YOUR-FOLDER/manifest.json"
   ```

5. Deploy and send the resulting `https://<your-app>.streamlit.app` link to your professor.

The app works immediately with the default published dataset. To use a custom
manifest later, set its URL under app settings → Secrets, then reload. To move
a custom bundle, change only that URL. The same setting is accepted as an
environment variable; a Streamlit Secret takes precedence. Manifest caches
refresh after five minutes; question data stays cached until the configuration
changes, **Refresh remote dataset** is clicked, or the app restarts.

Use Streamlit's sharing settings to restrict access if needed. Annotator IDs
identify labeling passes; they are not passwords or access controls. The
download/progress state is private to each browser session and its browser-side
copy (see below); no labels are stored in a shared cache or fetched from the
dataset server.

Official instructions:
[deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy),
[secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management).

## 3. Label, download, and resume

1. Enter your own stable **Annotator ID**, select the dataset, and choose **Label dataset**.
2. Review the chart, question, proposed answer, explanation, and allowed dataset context.
3. Answer the seven review questions; use the help icons for detailed criteria.
4. Optionally reveal model judgments using **Display validity**. Their influence
   is audited separately through pre-reveal and final choices.
5. Click **Save and next**. This adds the response to the current session and
   to a copy kept in this browser.
6. Regularly click **Download responses (JSONL)**, especially before changing
   browsers or devices. Keep the latest download.

**This version requires no database.** Responses live in Streamlit session
memory, and each saved response (and imported progress) is also copied into the
browser's IndexedDB storage. When you open the app again in the same browser
with the same annotator ID, dataset, and mode (and, for relabeling, the same
source file), the stored responses are restored automatically after a page
reload, lost session, server restart, or redeployment. The sidebar shows how
many were restored.

That copy belongs to one browser profile and one address: another browser,
device, private window, port (`localhost:8501` vs `localhost:8510`) or app URL
does not see it, and clearing the site's data deletes it. Choices and notes on
the current, unsaved question are not stored. The download remains the only
copy you can move or archive. **Forget responses stored in this browser** deletes
the stored copy for the current annotator and dataset after confirmation;
responses already in the session stay until the page is reloaded. Streamlit
Community Cloud does not guarantee persistent server-side files, so the app does
not keep a server-side JSONL file.
See [Streamlit's storage note](https://docs.streamlit.io/develop/concepts/connections/connecting-to-data).

To resume elsewhere, or if the browser copy is gone, enter the same annotator
ID, dataset, and mode, upload your last download under **Upload your previous
progress**, and click **Import progress**.
Saved questions are skipped. Imports are checked before merging; wrong
annotators, dataset versions, relabel sources, changed questions, and conflicting
responses are rejected without changing current progress. Unsaved choices and
notes on the current question are not included in a download.

Normal questions are shuffled uniformly without replacement. **Skip question**,
**Different question from same graph**, and **Skip chart** do not save labels.
Use **Refresh remote dataset** to start a fresh queue including skipped items;
responses already saved in this browser session remain intact. Separate browser
tabs do not synchronize progress; use one tab per annotator/pass.

## 4. Relabel an uploaded response file

Relabel sources are **always manually uploaded**. There is no server-side label
directory, label URL, or automatic download of another annotator's responses.

1. Enter your own annotator ID, select the matching dataset, and choose
   **Relabel a response file**.
2. Upload the original labeler's JSONL under **Upload original responses to relabel**.
   Files from the original local question-label app are supported using exact
   graph IDs, question indices, and full question snapshots, even though their
   keys contain an old filesystem path.
3. Review in source order with blank choices and notes. Original labels are
   hidden. Duplicate source questions are reviewed once; all unique questions
   must match before a pass can start. Skip actions are disabled.
4. Download your new relabel responses. The original upload remains unchanged.

To resume a relabel pass later, upload the **unchanged original source** again,
then upload **your own relabel download** under **Upload your previous progress**
and click **Import progress**. These are two distinct uploads. The original
source file's SHA-256 separates assignments; editing it creates a different pass.

If the dataset server becomes unavailable, **Download saved responses** remains
available for work already completed in the current browser session.

## Review rubric and output

The original seven criteria and their aggregation are retained. Visual validity
combines Q1, Q3, Q4, Q7; data validity combines Q5, Q6. Any definite failure wins;
otherwise Partly wins over Unsure, then all passing criteria yield true. Q2 is
a separate 1–5 chart-design rating. Q6 also offers **Not applicable** for
questions that contain no values to verify; it passes like Yes, so flags are
unchanged. **All okay** fills the passing choices, sets Q2 to 5 and Q6 to Not
applicable; review and adjust them before saving.

JSONL output uses schema version 7 and contains portable question identity,
dataset ID/version, complete question snapshot, human choices and derived
flags, model flags/reasons, notes, timestamps, sampling provenance, image URL,
source checksums, and before/after model-reveal choices. Relabel output adds
the source filename, hash, original question key, annotation ID, and annotator ID.
Statistics describe the current assignment and your saved/imported responses.
Schema 7 added Q6 Not applicable. In schema 6 and earlier, Q6 Yes also covered
questions without values, so those rows cannot tell the two cases apart.

## Local development and checks

From the standalone repository root:

```bash
python -m venv .venv
# Windows:
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m streamlit run app.py
# Linux/macOS: use .venv/bin/python instead.
```

No settings are needed to run against the default hosted dataset. For a custom
manifest, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and
set its URL. Never commit the actual secrets file.

```bash
python -m unittest discover -s tests -v
```

Tests use temporary fixtures and a local HTTP server, and need no external
dataset or credentials. The dependency versions are pinned to the tested setup.
