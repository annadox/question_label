"""Keep saved responses in the browser's IndexedDB so a reload or server restart does not lose them.

Python is the source of truth for what to do; the browser only acts on explicit requests in
``data`` and answers each with one ``result`` trigger. A rerun without a request sends no
event, so the component cannot cause a rerun loop. The frontend may repeat a request on the
rerun that delivers its answer; repeated stores and restores are idempotent.

Rows are stored per response stream (dataset, version, annotator, relabel source) and keyed
by question, so storing the same row again is harmless. Storage is per browser and origin:
another browser, device, port, or a cleared site storage does not see it.
"""
from __future__ import annotations

import streamlit as st

DATABASE = "question-label"

_JS = """
const DATABASE = "question-label";
const STORE = "responses";

function openDatabase() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DATABASE, 1);
    request.onupgradeneeded = () => {
      const store = request.result.createObjectStore(STORE, { keyPath: ["stream", "question_key"] });
      store.createIndex("stream", "stream");
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

function finished(transaction) {
  return new Promise((resolve, reject) => {
    transaction.oncomplete = () => resolve();
    transaction.onerror = () => reject(transaction.error);
    transaction.onabort = () => reject(transaction.error || new Error("IndexedDB transaction aborted"));
  });
}

function requestResult(request) {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

export default async function (component) {
  const { data, setTriggerValue } = component;
  if (!data || !data.stream) return;
  const put = data.put || [];
  if (!data.forget && !put.length && !data.restore) return;  // Nothing requested: send no event.
  const result = { stream: data.stream, stored: [], restored: null, forgotten: null, error: null };
  try {
    const db = await openDatabase();
    try {
      if (data.forget) {
        const transaction = db.transaction(STORE, "readwrite");
        const store = transaction.objectStore(STORE);
        const cursorRequest = store.index("stream").openKeyCursor(IDBKeyRange.only(data.stream));
        cursorRequest.onsuccess = () => {  // Delete inside callbacks so the transaction stays active.
          const cursor = cursorRequest.result;
          if (cursor) {
            store.delete(cursor.primaryKey);
            cursor.continue();
          }
        };
        await finished(transaction);
        result.forgotten = data.forget;
      }
      if (put.length) {
        const transaction = db.transaction(STORE, "readwrite");
        put.forEach((row) => transaction.objectStore(STORE).put(
          { stream: data.stream, question_key: row.question_key, row }));
        await finished(transaction);
        result.stored = put.map((row) => row.question_key);
      }
      if (data.restore) {
        const transaction = db.transaction(STORE, "readonly");
        const records = await requestResult(
          transaction.objectStore(STORE).index("stream").getAll(IDBKeyRange.only(data.stream)));
        result.restored = records.map((record) => record.row);
      }
    } finally {
      db.close();
    }
  } catch (error) {
    result.error = String((error && error.message) || error);
  }
  setTriggerValue("result", result);
}
"""

def sync(stream: str, put: list[dict], restore: bool, forget: str | None) -> dict | None:
    """Send one request to the browser; return its answer to an earlier request, if one arrived this run."""
    # Register on every run, as in Streamlit's examples: each runtime (and each AppTest) has its own
    # registry, and re-registering an identical definition is silent.
    component = st.components.v2.component("browser_response_store", js=_JS)
    result = component(
        key="browser_response_store", height=0,
        data={"stream": stream, "put": put, "restore": restore, "forget": forget},
        on_result_change=lambda: None,
    )
    return result.result if result is not None else None
