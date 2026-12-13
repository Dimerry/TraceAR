# Changelog

All notable changes to `@tracear/sdk` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.6-photon.1] — 2026-12-13

### Added

- **Dual worker + detection-side WebGPU.** `preferGpu` now also applies in
  two-worker mode: the detection worker owns the WebGPU matcher and the
  stateless detector splits feature extraction (`detect_begin_*`) from
  matching + RANSAC (`detect_end` / `detect_end_cpu`). Core APIs:
  `Pipeline::detect_begin/detect_end/detect_end_cpu/detect_cancel`; wasm
  `Detector` equivalents. The GPU matcher is extracted into
  `gpu-matcher.ts`, shared with the single-worker path. `Tracear.backend`
  reports `webgpu` in dual mode once the detector is ready; any GPU failure
  disables the matcher and falls back to wasm without dropping frames.
- Bench page `bench/gpu-vs-cpu/dual-gpu.html`.

### Changed

- `dualWorker` no longer turns WebGPU off; the detection worker initializes
  it (the tracking worker stays wasm-only in dual mode).
- ROI remains a single-worker wasm mode: ROI and dual/GPU are intentionally
  not combined.

### Performance

Redmi K20 Pro, Android 17, Chrome 151, `detectionProcessSize=640`, hidden
targets (detection every frame), median over 24 detection jobs:

| markers | dual + wasm | dual + WebGPU | tracking frame |
|---|---:|---:|---:|
| 8 | 92.5 ms | **69.6 ms** | 5.8 / 7.5 ms |
| 16 | 169.1 ms | **109.7 ms** | 5.6 / 6.1 ms |

Visible-marker acquisition with dual + GPU: 272 ms. Matcher parity
(`matcher-parity.html`, Q=64/128/256): 0 mismatches.

## [0.4.5-photon.1] — 2026-12-13

### Added

- **ROI auto-follow.** `TracearConfig.roiFollow`, `roiPadding`,
  `roiFollowIndex`, `Tracear.setRoiFollow()` and `Tracear.roiFollowing`.
  After every found frame the ROI is recomputed around the marker's
  full-frame projected quad (plus `roiPadding` on every side), so the digital
  zoom follows the target instead of staying at a fixed rectangle. While the
  target is lost the ROI zooms out 1.35× per frame (≈5 frames back to the
  full frame) to re-acquire it, then tightens again. A manual `setRoi()`
  disables follow; `setRoiFollow(true)` re-enables it (the current ROI is the
  seed). Homographies, pose, focal estimation and `intrinsics()` keep their
  full-frame meaning.
- Headless-SDK bench (`bench/gpu-vs-cpu/roi-sdk.html`, 640×480 synthetic
  scene, target sweeping ±220 px, 40 px / 80 px markers, 30 fps): a fixed
  ROI found the target in 7.6% / 57.1% of frames and tracked it in 0% of
  frames at the sweep extremes; auto-follow found it in 98.1% / 100% and
  tracked 83.3% / 91.5% of far frames. A 500 ms occlusion with a 160 px
  marker was re-acquired 60 ms after the cover was removed (ROI had widened
  to the full frame).

### Notes

- Follow runs on the SDK side, one frame of latency: the ROI computed from
  frame N crops frame N+1. Increase `roiPadding` (e.g. 1.0–1.5) for fast
  motion.
- Re-acquisition while zoomed out is bounded by detectability at the wider
  crop: a 40 px target that jumps far away is still too small at the full
  frame, so it must re-enter the neighbourhood (or be re-seeded with
  `setRoi()`).

## [0.4.4-photon.1] — 2026-12-12

### Added

- **Optional two-worker tracking/detection split.** `TracearConfig.dualWorker`
  (default `false`) starts a nested stateless detector worker;
  `detectionProcessSize` (default `320`) selects its long-side cap. The
  tracking worker keeps all state and forwards only the newest frame, so
  heavy detection no longer blocks tracking. New observability:
  `Tracear.workerMode`, `detectionProcessed`, and `detectionFallback`.
  If the detector fails to start or crashes, the tracking worker falls back
  to the single-worker path automatically.
- Core split APIs: `Pipeline::process_tracking`, `detect_frame`,
  `apply_detections`; wasm `Engine.process_tracking_*`,
  `last_detect_indices`, `apply_detections`, and a stateless `Detector`.
- **ROI digital zoom for small/far targets.** `TracearConfig.roi` (or
  `Tracear.setRoi()`/`clearRoi()`) takes a normalized rectangle of the full
  process frame, crops it at camera resolution and scales it to the process
  long side. Detection and tracking run on the zoomed crop, while
  homographies, pose, focal estimation and `intrinsics()` stay in full-frame
  coordinates. ROI uses the single-worker wasm path (it disables the WebGPU
  matcher and the optional detector worker). On a Redmi K20 Pro, a 40 px
  target went from **0/12 detections** full-frame to **12/12** with a 2× ROI;
  an 80 px target could be acquired but not tracked full-frame, while a 2×
  ROI (160 px processed) tracked **27/27** frames.

### Changed

- **Faster RANSAC and matcher.** Minimal four-point homographies use a fixed
  8×8 normalized solve instead of a heap `DMatrix` + SVD, and the Hamming
  matcher prunes with a two-word capped distance and early ratio-test
  rejection. Detection outcomes are unchanged: the 80–240 px
  normal/dim/dim+noisy sweep is identical to the baseline.
- **Multi-target detection cost.** On a Redmi K20 Pro (Android 11, Chrome 151,
  wasm), hidden full scans drop from **147.6 → 86.4 ms** (8 markers) and
  **268.4 → 150.3 ms** (16 markers) median. With the dual worker the tracking
  frame stays at **6.3 / 14.5 ms** median (detection runs in the background);
  first acquisition becomes slower (roughly 0.18–0.31 s), which is the
  expected trade-off.

### Notes

- A feature-extraction allocation/refactor pass (scratch reuse, u16 FAST,
  branchless BRIEF, blur interior fast path) was implemented, measured, and
  reverted: it improved native/desktop-wasm extraction by 19–24%, but showed
  no measurable gain on the K20 Pro end-to-end, so it is not part of this
  release.

## [0.4.3-photon.1] — 2026-12-11

### Fixed

- **Focal lock lifecycle.** `Session::set_focal_ratio` now clears the lock for
  non-positive/non-finite values, matching the wasm/JNI wrappers. A changed
  lock discards calibration samples from the previous zoom level or lens, and
  clearing a lock keeps the last locked value served until fresh observations
  replace it.

### Added

- **WebGPU descriptor matcher (optional, wasm fallback).** The detection
  half of a frame can now be split: `Engine::process_begin_*` extracts the
  shared frame features and schedules attempts, the worker runs a WGSL
  Hamming matcher (best/second with the scale-aware spatial veto) on the
  GPU, and `Engine::process_end(records)` finishes RANSAC, pose and
  filtering in wasm. `TracearConfig.preferGpu` (default true) toggles it;
  when WebGPU is unavailable or fails, the same pending frame is finished
  with `Engine::process_end_cpu()` — no frame is lost. `Tracear.backend`
  reports `"webgpu" | "wasm"`, with a `gpuFallback` event on mid-session
  failure. The one-shot `detectImage` path stays on wasm. External match
  records are treated as untrusted (out-of-range indices are ignored), GPU
  resources are released on failure/device loss, and the per-marker GPU
  cache is LRU-bounded.
- **Focal lock in the TypeScript SDK.** `Tracear.setFocalRatio(ratio)`,
  `clearFocalRatio()`, `initialFocalRatio` config, `focalRatio` / `focalLocked`
  getters and a `focalRatioChange` event. The worker forwards the lock to the
  wasm engine; calibration changes are now read from result slot 36 on every
  frame (not only when a target is found), so `intrinsics()` stays fresh.
  `Session::is_focal_locked()` exposes the lock state.

## [0.4.2-photon.1] — 2026-12-08

### Added

- **Focal lock API.** `Session::set_focal_ratio` / `clear_focal_ratio` (and
  `Engine::set_focal_ratio` in the wasm wrapper) freeze the focal estimate at a
  known value, e.g. the camera's hardware intrinsics times the current zoom.
  While locked, homography observations are ignored; clearing resumes
  self-calibration. This lets clients follow user zoom deterministically
  instead of letting a multi-target median step and rescale every overlay.

## [0.4.1-photon.1] — 2026-12-08

### Fixed

- **Sticky duplicate lock.** Once a marker was hidden behind a visible
  duplicate, one noisy frame that projected its quad elsewhere released it.
  Clients then held the duplicate's video for their own timeout, which showed
  up as a large one-frame overlay flash. The lock now follows the owner chain
  and is released only when the owner is no longer present.
- **Suppressed duplicates no longer occupy `max_tracked` slots.** The
  detection budget counts only visible targets, so a duplicate pair cannot
  block a genuinely different target from being acquired.

## [0.4.0-photon.1] — 2026-12-08

### Added

- **Duplicate-target suppression** in `tracear-core` (new
  `DuplicateConfig`). When two markers are visible in the same image region
  (intersection / smaller quad area ≥ 0.5, scale ratio 0.5–2.0), only the
  best-scoring one is reported. The previously visible target gets a 0.15
  hysteresis bonus so the choice does not flicker. Suppressed targets keep
  their tracker state and take over immediately when the winner is lost.
  Applies to both `Pipeline::process` and `Pipeline::detect_only`.
  [Photon patch: fixes two similar photos playing as misaligned overlays.]

## [0.3.0-photon.1] — 2026-12-08

First release of the maintained fork used by PhotonCamera and ar-portrait.

Fork base: upstream `36e7694` (0.2.1). See `UPSTREAM.md`.

### Added

- **Fair priority scheduling** in `tracear-core`: recently lost targets are
  retried round-robin with `DetectSchedule::priority_attempts` (default 2)
  instead of always serving the lowest marker indices. Cold-target
  round-robin is unchanged. Covered by unit tests.

### Changed

- Repository trimmed to the engine, the wasm wrapper and the TypeScript SDK;
  the demo/compare/docs applications and the Pages deployment were removed.
- SDK package renamed to `@dimerry/tracear-sdk` for the maintained fork.

## [0.2.1] — 2026-08-29

Steadiness release for multi-target sessions, driven by the first production
integration.

### Added

- **`maxTracked` config option** — cap on simultaneously tracked targets
  (default unlimited). `maxTracked: 1` gives an exclusive session (MindAR's
  `maxTrack: 1` equivalent): once a target is acquired, all other detection
  pauses until it is lost, so exactly one anchor is active at a time and the
  per-frame cost is pure tracking (~2.5 ms). The right mode for "one photo
  plays at a time" products.

### Fixed

- **Trembling during camera motion in multi-target sessions.** While a
  target was tracked, cold-marker scans still ran every 3rd frame; the
  alternation of ~3 ms tracking frames with ~25 ms scan frames made the
  measurement cadence uneven, which read as content trembling while the
  camera moved (still scenes were unaffected). Cold scans now back off to
  every 10th frame while anything is tracked — and don't run at all when
  `maxTracked` slots are full — while the acquire phase (nothing tracked)
  now scans every frame, making first detection faster than 0.2.0. Steady
  10-target cost drops 13 → 6 ms/frame average (native).

## [0.2.0] — 2026-08-29

Multi-target release: a session with many markers (an album of photos, a deck
of cards) now costs roughly the same per frame as a session with one.

### Added

- **Multi-marker pack files.** One `.tracear` file can now hold any number of
  markers. Packs are a pure container: each entry is an unmodified
  single-marker file, so bundling is byte concatenation — adding or removing
  one target never recompiles the others. Anywhere a target is accepted, a
  pack expands in place (marker indices follow the expanded order).
  - CLI: `npx tracear compile a.png b.png c.png -o album.tracear`, and
    `npx tracear pack a.tracear b.tracear -o album.tracear`.
  - Browser: `packMarkers(markers)` in `@tracear/sdk/compiler`.
- `Pipeline::last_detect_indices` diagnostic (which markers attempted
  detection last frame).

### Changed

- **Detection cost is now flat in the number of targets.** Frame features
  (pyramid + FAST + BRIEF) are extracted once per frame and shared by every
  marker's detection, and lost markers are scheduled under a per-frame
  budget: recently-lost targets keep same-frame priority (re-acquire feel is
  unchanged), while long-idle targets take amortized round-robin turns.
  Measured with 10 targets and 1 visible (native, 640×480): 272 → 13 ms per
  frame average. Sessions with 1–2 targets behave exactly as before.
- `targetWidthsMeters` now aligns with expanded marker order (identical to
  before unless you use packs).
- `detectImage` with many targets also shares one feature extraction.

## [0.1.2] — 2026-08-27

### Added

- Error-adaptive catch-up: after a large deviation the pose blend leans toward
  raw measurements and returns to the marker quickly, then settles back into
  filtered smoothness — no more slow, steppy re-anchoring.
- WebCodecs frame path: luma is read straight from the `VideoFrame` Y plane
  where supported, eliminating the canvas readback entirely.

### Fixed

- Safari degrading after long runs: the bitmap fallback path now does its WebGL
  readback into a single reused buffer (zero per-frame allocation).
- Sensor-orientation guard: phones that deliver `VideoFrame`s in landscape
  sensor orientation no longer feed squashed luma to the detector — the worker
  detects the aspect mismatch and falls back to the bitmap path.
- wasm bridge error paths are native-safe, so the core test suite runs
  unmodified outside the browser.

## [0.1.1] — 2026-08-27

### Fixed

- Removed the `development` exports condition from `package.json`. It pointed
  at `src/`, which is not shipped in the tarball, breaking every consumer dev
  server. All consumers now resolve `dist/` unconditionally.

### Documentation

- Vite users: add `optimizeDeps: { exclude: ["@tracear/sdk"] }` so dev-server
  prebundling doesn't break the worker and WASM URLs (documented in the README).

## [0.1.0] — 2026-08-27

Initial release.

- Rust → WASM (+SIMD128) computer-vision core: FAST-9 detection, steered
  BRIEF-256 descriptors, Hamming matching with a scale-aware ratio test,
  normalized DLT + adaptive RANSAC homography.
- Sub-pixel tracking: inverse-compositional Lucas–Kanade over compiled marker
  patches, coarse-to-fine, NCC-validated, with a detect ↔ track state machine.
- 6DoF pose: homography decomposition with LM refinement and online focal
  self-calibration — no camera calibration step for end users.
- Motion-adaptive filtering: One Euro on SE(3) blended with raw measurements by
  instantaneous speed, so a still scene renders frozen and a moving one stays
  glued.
- Worker offload with layered frame paths (WebCodecs → ImageBitmap + WebGL →
  OffscreenCanvas → main-thread canvas), three.js adapter, `.tracear` marker
  format, and an `npx tracear compile` CLI.
- ~95 KB gzipped including the WASM binary.

[Unreleased]: https://github.com/CagKebabi/TraceAR/compare/v0.2.1...HEAD
[0.4.6-photon.1]: https://github.com/Dimerry/TraceAR/releases/tag/v0.4.6-photon.1
[0.4.5-photon.1]: https://github.com/Dimerry/TraceAR/releases/tag/v0.4.5-photon.1
[0.4.4-photon.1]: https://github.com/Dimerry/TraceAR/releases/tag/v0.4.4-photon.1
[0.2.1]: https://github.com/CagKebabi/TraceAR/releases/tag/v0.2.1
[0.2.0]: https://github.com/CagKebabi/TraceAR/releases/tag/v0.2.0
[0.1.2]: https://github.com/CagKebabi/TraceAR/releases/tag/v0.1.2
[0.1.1]: https://github.com/CagKebabi/TraceAR/releases/tag/v0.1.1
[0.1.0]: https://github.com/CagKebabi/TraceAR/commits/main
