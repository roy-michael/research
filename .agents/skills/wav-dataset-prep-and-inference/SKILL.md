---
name: wav-dataset-prep-and-inference
description: >-
  Inspect, time-filter, and stream-merge large field hydrophone WAV recordings, and
  run blind or DRL classification inference (`classify_croatia_2026_drl.py`).
  Use when preparing new field WAV folders (e.g., Croatia, Eilat, low-SNR Scooter)
  or merging timestamped recording chunks.
---

# Field WAV Prep & Standalone DRL Inference

Use this skill when preparing raw hydrophone WAV recordings (often stored outside the workspace under `Recordings/`) or running standalone DRL inference on unlabeled/new WAV folders.

## 1. Handling External Recording Paths
- Paths outside `c:\Users\Roy\dev\research` (such as `C:\Users\Roy\Recordings\...`) require `BypassSandbox: true` in `run_command`.
- Always inspect directory contents first (`Get-ChildItem ... | Sort-Object Name`) before processing.

## 2. Streaming WAV Merge (Avoid RAM OOMs)
When merging many timestamped chunks (e.g., `record_YYYYMMDD_HHMMSS.wav`, totaling 1+ GB):
1. **Check WAV RIFF size limit:** Standard `.wav` supports up to 4 GB; verify total size before merging.
2. **Verify uniform audio format across all files:** Check `(nchannels, sampwidth, framerate)` using Python's `wave` module before concatenating.
3. **Stream chunk-by-chunk** in chronological filename order (filter by `HHMMSS` regex when a specific time window like `125000..140000` is requested).
4. **Write output outside or distinctly named** (e.g., `<dir>_merged.wav` or `<dir>_<start>_<end>_merged.wav`) so re-scanning the source directory does not re-ingest the merged file.
5. **Verify output:** Re-open with `wave.open` and confirm `nchannels`, bit depth (`sampwidth * 8`), `framerate`, and total duration in minutes.

## 3. Standalone DRL Inference (`drl/scripts/classify_croatia_2026_drl.py`)
- Uses `load_real_wav_segment` + `OfflineFeatureExtractor` + saved `PIMLActorCritic` (`drl/output/ppo_model.pt` or `ppo_best_val_model.pt`).
- Calls `model.get_logits(s_tensor)` and `torch.softmax(logits_t, dim=-1)` directly (no `[-5, +5]` logit clipping).
- Outputs per-file classification timeline plots and a per-minute CSV summary (`pred_class`, `pred_class_name`, probabilities).
- To run on a new WAV directory (e.g., low-SNR Scooter or Eilat recordings), pass or generalize `--input-dir` and `--out-dir`.
