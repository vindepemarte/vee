# Plan: fix the 5 production issues found on the first real video (video_1, 30 min)

Status legend: ✅ = edit already applied to the code · ⬜ = still to do
Last updated: 2026-06-10 ~18:45. The daemon is STOPPED (`pkill -f "vee daemon"`)
while these edits are in flight. Project `projects/video_1_done` holds the
flawed output; its `work/` artifacts (transcript etc.) are reusable.

---

## Issue 1 — A/V + caption desync growing from ~2-3 min onward  (CRITICAL)

**Root cause.** Each of the 377 cut segments was rendered as its own mp4 with
video quantized to whole frames but audio cut sample-exact, then concatenated.
Every segment carries up to ±1 frame (and AAC-priming) mismatch; over hundreds
of segments this accumulates into seconds of relative drift. Evidence: final
video stream 817.377s vs audio 817.405s vs planned 818.4s.

**Fix (structural):**
- ✅ Frame-quantize the EDL: every keep start/end snapped to the output fps
  grid → every segment is a whole number of frames.
  `engine/pipeline/s04_cuts.py` (`_quantize_edl`, called at end of `run`).
- ✅ Render ALL segments video-only with exact frame counts (`-an`,
  `-frames:v round(dur*fps)`): `engine/render/ffgraph.py`
  (`render_footage_segment`, `render_card_segment`), and shorts segments in
  `engine/pipeline/s09_shorts.py` (`_render_vertical_segment`).
- ✅ Build the edited AUDIO in one sample-accurate pass from
  `voice_enhanced.wav` (slices at the same frame-grid boundaries + silence
  matching each card's exact video length): NEW file
  `engine/render/audio_edit.py` (`build_edited_audio`, `events_from_plan`).
- ✅ Mux that audio in the final pass: `final_pass(audio=...)` in
  `engine/render/ffgraph.py` (input index shifting handled: 0=concat video,
  1=audio, then overlay movs, then sfx wavs; loudnorm measured on the edited
  wav, `_edited_loudnorm` in s08 now takes the wav path).
- ✅ Wire-up in `engine/pipeline/s08_render.py` (build audio after concat) and
  `engine/pipeline/s09_shorts.py` (per-clip audio from mini-EDL keeps).
- ✅ Card splice points snapped to the frame grid:
  `engine/render/timeline.py` (in `build_plan`, before `_split_at`) and
  shorts `_mini_edl` boundaries quantized in s09.
- ⬜ QC: add a hard check that |video_stream − audio_stream| < 0.15s and
  tighten plan-vs-actual duration tolerance 1.5s → 0.75s
  (`engine/pipeline/s10_qc.py`).

**Why captions sync follows automatically:** captions are generated from the
(now quantized) EDL via `master_to_edited` + `plan.to_final` — the same maps
that place the video segments. One source of truth, no second fix needed.

---

## Issue 2 — Too many remaining speech duplications / failed takes

**Root cause.** Retake detection only fuzzy-matched ADJACENT transcript
segments (i vs i+1, i+2, similarity ≥70). Paraphrased retakes, multi-sentence
re-attempts, and abandoned thoughts slip through.

**Fix:**
- ✅ Added a second pass: full-transcript LLM retake scan
  (`_full_retake_scan` in `engine/pipeline/s04_cuts.py`): Gemma 4 reads the
  ENTIRE packed transcript (think=True, 32k ctx) and returns retake spans
  ("cut from start of failed attempt to start of kept attempt").
  Sanitization: spans snapped to word starts, 1–90s length, total LLM-cut
  budget capped at 35% of duration. Runs only for videos > 90s.
- ⬜ Optionally widen the fuzzy candidate window (i+1..i+3, threshold 65) in
  `_repetition_candidates` — minor, the LLM pass is the main lever.

---

## Issue 3 — Not enough animations / slides / visual support

**Root cause.** Director prompt was explicitly conservative ("less is more,
0-6 callouts"); model returned only 6 visuals for 13.5 min and 0 shorts.

**Fix:**
- ✅ New `slide` template type (title + 2–5 animated bullets) added to the
  LLM schema (`LLMSlide`, `slides` field in `LLMDirection`) and the template
  catalog text in `engine/pipeline/s06_direct.py`.
- ✅ Rewrote `SYSTEM_PROMPT`: aim for ~1 supporting visual every 30–60s where
  content is concrete; chapter card every 2–5 min; slides as recaps after
  multi-step explanations; ALWAYS pick shorts for videos > 1 min.
- ⬜ `_sanitize` in s06: handle `raw.slides` → `Insertion(kind="slide",
  template="slide", mode="fullscreen", duration_s=5.0,
  content={"title": ..., "bullets": "a\n b\n c" joined})`; raise caps:
  callouts ≤14, chapter cards ≤10, slides ≤8.
- ⬜ Create `brandkit/templates/slide.html` (same style family as
  chapter-card: brand colors, GSAP staggered bullet reveal; placeholders
  {{TITLE}}, {{BULLETS_HTML}}, {{DURATION}}, colors/fonts like the others).
- ⬜ In `engine/render/hyperframes.py` `_subs()`: build `{{BULLETS_HTML}}`
  from `content["bullets"]` (newline-separated → `<li>…</li>`, html-escaped).
- ⬜ Shorts insurance in `_sanitize`: if model returns no shorts and edited
  duration ≥ shorts.min_s, synthesize 1 pick from the longest keep run
  (fallback so shorts are never empty again).

---

## Issue 4 — No audible SFX on transitions

**Root cause.** SFX were model-optional; it emitted only 2 quiet whooshes.

**Fix:**
- ⬜ Engine-GUARANTEED sfx in `_sanitize` (s06): for every fullscreen
  insertion (title/chapter/slide/end card), auto-add a `whoosh` cue at the
  card's `t` unless the model already placed one within 0.5s. Default gain
  −10 dB (was −12) so transitions are clearly audible but under voice.
  (SFX timing must keep using pre-card-shift edited time — the shift to
  final time happens in s08 via `plan.to_final`, already correct.)

---

## Issue 5 — `_review` tag didn't pause for review

**Root cause.** The engine expected `_undone_review`; the user naturally
renamed the folder to `..._review`, which the watcher treats as
"already paused, waiting for approval" and ignores (no plan_approved file).

**Fix (make user intent win):**
- ⬜ `engine/daemon.py` `Watcher._candidates`: a `_review`-tagged folder is a
  pickup candidate when `work/plan_approved` exists (current behavior) OR
  when the `direct` stage is not yet done in `work/state.json` (user
  pre-tagged it → run WITH review gate).
- ⬜ `engine/runner.py` `run_project`: for `tag == TAG_REVIEW` without
  approval: if `direct` not done → treat as review-requested fresh/resumed
  run (review=True, retag `_processing`, proceed; it will pause after
  `direct` and retag `_review`). Only stay paused when `direct` IS done.
- ⬜ Update `docs/how-it-works.html` + README review-gate paragraphs to say
  both `_undone_review` and `_review` work.

---

## Verification (must ALL pass before declaring fixed)

1. `pytest -q` (12 unit tests) and `pytest tests/test_e2e.py` (synthetic
   fixture, asserts sync offset, cuts, durations).
2. NEW sync assertion (add to e2e or run manually): final video/audio stream
   durations within 0.05s of each other AND of `render_plan.json`
   `edited_duration` (+ card lengths).
3. Re-run video_1 with all fixes: reset `work/state.json` stages `cuts`
   onward to "pending" (keeps the slow ingest/audio/transcribe artifacts),
   rename folder to `video_1_undone_review`, restart daemon
   (`.venv/bin/vee daemon`). Expect: pause at `_review` with richer
   `edit_plan.md` (more visuals, slides, shorts ≥1, sfx at every card);
   after approval: final video with zero drift (spot-check captions vs voice
   at minute 2, 8, 13), audible whooshes at cards.
4. Commit everything.

## Context for whoever continues

- Code style/architecture: see `README.md` + `docs/how-it-works.html`.
- Timebases: master (voice file) → `SyncOffsets` per source;
  edited = post-EDL; final = edited + fullscreen-card shifts
  (`RenderPlan.to_final`). Captions/SFX/chapters all pass through to_final.
- ffmpeg: use `~/.vee/bin/ffmpeg` (brew build lacks libass). Gemma via
  Ollama ≥0.30 (`gemma4:12b`), pass `think:false` except direction/retake
  scan. Models must not run concurrently (32GB budget): LLM client uses
  `keep_alive: 0` and `unload()`.
- The daemon must be restarted after code changes (it imports at startup);
  a port-bind guard prevents double daemons.
