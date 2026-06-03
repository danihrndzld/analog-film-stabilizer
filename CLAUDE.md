# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

```bash
# Install Python deps (uses uv, not pip)
uv sync                        # production deps
uv sync --group dev            # + ruff linter

# Run the Electron app (requires Python deps installed)
cd electron && npm start

# Tests
uv run pytest tests/                                          # all tests
uv run pytest tests/test_perf_detector.py                     # detection primitives
uv run pytest tests/test_stabilize.py -v                      # stabilization pipeline (integration)

# Acceptance check on a real batch (git-excluded media; reports jitter reduction)
uv run python scripts/verify_stabilization.py "EXPORT TEST FRAMES" --anchor-frac 0.16 0.20 --step 2

# Lint
uv run ruff check src/         # lint errors
uv run ruff format --check src/ # format check
uv run ruff check --fix src/   # auto-fix
uv run ruff format src/        # auto-format

# Local build (DMGs → dist/)
./scripts/build-local.sh       # or: cd electron && npm run build
```

## Client Requirements (Diego Fabriccio)

The client scans analog film (3500–3800 frames per folder) and currently stabilizes the sequence manually in DaVinci Resolve by tracking a reference point on the film perforation. He wants this fully automated:

- **Drag-and-drop a folder** of frames — no manual per-frame work
- **Click a perforation** on the preview of the first frame (selects which perforation to lock)
- The app locks that perforation to a **fixed pixel position** across all frames via direct geometric detection
- Output is a stabilized image sequence ready to be assembled into video

**Scale consideration:** batches are 3500–3800 JPEGs. Performance and memory efficiency matter.

## Architecture

**Approach: direct perforation detection + full raw lock, zero temporal smoothing.** This is a *registration* problem (lock the only rigid reference — the perforation — to a fixed pixel), not a *camera-path* problem. There is no intentional motion to preserve, so the correction is applied in full, unsmoothed. (Smoothing the lock translation is what broke every prior version: the film motion is high-frequency gate jitter, so low-passing the correction re-injects ~96% of it. See `docs/plans/2026-06-02-001-refactor-direct-perf-detection-stabilization-plan.md`.)

#### Detection primitives (`src/perf_detector.py`)

Pure, stateless functions (OpenCV + NumPy, no temporal state):
- `detect_perforations(gray, x_band, min_area, ...)` — per-frame **Otsu** threshold (exposure-adaptive) as primary, with a descending fixed-threshold **sweep** fallback; connected components gated by area, aspect, full-height, and **edge-touch** rejection (a blob touching the band's left boundary has merged with bright base → garbage). Returns `Perforation`s sorted top-to-bottom.
- `choose_perf(perfs, predicted, motion_cap)` — picks the perforation nearest the predicted position; returns `None` if even the nearest exceeds `motion_cap` (the swap guard — a one-perf-detected frame can never drag the track onto a neighbouring perforation thousands of px away).
- `lock_reference(perf)` — the sub-pixel point locked each frame: the perforation **centroid** `(cx, cy)`. Centroid-Y is exposure/clip-robust; sub-pixel left-edge refinement is the documented (unbuilt) way to tighten the minor X axis.
- `interpolate_centers(centers, max_gap)` — fills missed-frame gaps (linear); holds + flags runs longer than `max_gap` rather than interpolating across them. **Not smoothing** — discrete validity decisions only.
- `validate_pair(up, lo, ref_spacing)` — spacing/collinearity sanity check when two perforations are present.

#### Orchestration (`src/perforation_stabilizer_app.py`)

`stabilize_folder(input_dir, output_dir, anchor, ...)` — pure processing module (no UI):
1. **Reference** — detect on the first frame; snap the user's click to the detected perforation centre (the fixed target). Derive the search band, `min_area`, `ref_spacing` (if 2 perfs), and `motion_cap`.
2. **Pass 1 (detect)** — per frame: `detect_perforations` → `choose_perf` (centroid-tracked, motion-cap gated). Record the lock centre or `None`.
3. **Assemble** — `interpolate_centers` (no smoothing); compute the common inner crop across all translations.
4. **Pass 2 (warp)** — warp each frame by the **full raw** translation `M = [[1,0,target_x−cx],[0,1,target_y−cy]]`, apply the common crop, write output.

Key parameters:
- **`anchor`**: (x, y) tuple — the clicked perforation, snapped to its detected centre (required)
- **`smooth_radius`**: **accepted but ignored** (no-op; surfaced as `smooth_radius_ignored` in the summary). A registration lock has no smoothing knob.
- **`jpeg_quality`**: JPEG 1–100 or `0` for PNG lossless
- **`border_mode`**: `'replicate'`, `'constant'`, or `'reflect'`

Debug frames: pass `debug_dir` to get a `_debug.jpg` for each missed/held frame (band + interpolated centre marked).

**Measured (real batches, `scripts/verify_stabilization.py`):** Regular-8mm (2-perf) vertical jitter 70px → 1.57px std (97.8% reduction, 99% detection); single-perforation media 64px → 0.16px (99.8%). The dominant axis is vertical; on wide Regular-8 perforations a few-px horizontal residual remains (the documented place for sub-pixel edge refinement).

### Electron UI (`electron/`)

Film-frame drag-drop interface. User selects a folder, clicks a reference point on the preview of the first frame, then runs stabilization. Spawns `src/stabilizer_cli.py` as a Python subprocess and communicates over stdout (JSON progress lines). Files: `main.js` (Electron main process), `preload.js` (contextBridge IPC), `renderer/` (HTML/CSS/JS frontend). Version is read from `package.json` at runtime via `window.api.version`.

### CLI backend (`src/stabilizer_cli.py`)

Used by the Electron UI. Two modes, both emit JSON-lines to stdout:

**Batch mode** (default):
```
--input DIR --output DIR --anchor-x N --anchor-y N [--smooth N] [--quality N] [--debug-frames DIR] [--border-mode STR]
```
(`--smooth` is a deprecated no-op, kept for backward compatibility.)

**Preview mode** (saves first frame as preview JPEG):
```
--mode preview --frame-path FILE --preview-out FILE
```

### CI / Build
`.github/workflows/build.yml` builds macOS DMGs (arm64 + x64) on every push to `main` and on version tags (`v*`) using electron-builder. CI also runs `ruff check` and `ruff format --check` on `src/`. Python is bundled into standalone binaries via PyInstaller (separate arm64/x64 builds). Tagged builds create a GitHub Release. Version is synced from the git tag to `package.json` automatically by CI.

Output is written to a sibling folder suffixed `_ESTABILIZADO`, plus a `stabilization_report.txt` with frame count, `perf_count`, `detection_rate`, `interpolated_frames`/`held_frames`/`longest_gap`, `target_x`/`target_y`, `crop_rect`, output dimensions/format, and `smooth_radius_ignored`.

## Documented Solutions

`docs/solutions/` — documented solutions to past problems (bugs, best practices, workflow patterns), organized by category with YAML frontmatter (`module`, `tags`, `problem_type`). Relevant when implementing or debugging in documented areas.

## Media

Sample frames live in `media/` and are excluded from git (see `.gitignore`).
