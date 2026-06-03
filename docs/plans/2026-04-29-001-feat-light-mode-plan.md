---
title: "feat: Add light mode to the Electron app"
type: feat
status: active
date: 2026-04-29
---

# feat: Add light mode to the Electron app

## Overview

The Perforation Stabilizer Electron UI ships with a single, hand-tuned warm-dark
"restoration lab" aesthetic. This plan introduces a complementary **light mode**
that preserves the warm/amber identity while flipping surfaces, text and chrome
to a paper-toned palette. The mode is selectable from the header, persists across
sessions, and follows the OS preference on first launch.

The work is scoped to the renderer (CSS + small JS), the Electron `BrowserWindow`
background color, and a tiny preload bridge for persistence. No Python, build
pipeline, or IPC contract changes are required.

## Problem Frame

Today the app is dark-only. Two practical issues motivate light mode:

1. **Daytime / bright-room use.** Diego works on archival batches throughout the
   day; the warm-dark palette is hard to read when ambient light is high or when
   the laptop screen reflects sunlight.
2. **OS-level preference.** macOS users who run the system in Light Appearance
   currently see a high-contrast app that does not match their environment.

The desired outcome is a second polished theme — not a generic CSS inversion —
that keeps the film-lab personality (warm tones, amber accent, sprocket framing)
while reading well in bright contexts. The user should be able to switch
explicitly *and* have the app respect the system preference on first run.

## Requirements Trace

- **R1.** A user can toggle between light and dark mode from the header without
  reopening the app.
- **R2.** On first launch the app picks the theme from the OS preference
  (`prefers-color-scheme`) and on subsequent launches it restores the user's
  last explicit choice.
- **R3.** Light mode preserves the warm, amber-accented identity — it is not a
  cold neutral-gray theme.
- **R4.** All interactive states already styled in dark mode (`is-over`,
  `is-loaded`, `is-error`, `:focus-visible`, `:hover`, running/cancel,
  done/error progress, log success/error lines) remain legible and recognisable
  in light mode.
- **R5.** The macOS title bar / window chrome blends into the active theme — the
  `BrowserWindow` background color tracks the theme so there is no dark flash
  on launch in light mode and no white flash on launch in dark mode.
- **R6.** The change introduces no new runtime dependencies and no Python /
  pipeline changes.

## Scope Boundaries

- **In scope:** CSS tokens, theme toggle UI in the header, persistence of the
  user's choice, OS-preference fallback, window background color sync, and a
  light-mode pass over every state currently styled in `electron/renderer/styles.css`.
- **Out of scope (explicit non-goals):**
  - Per-component "high contrast" or "true black" variants.
  - Theming of the preview JPEG itself (it is a film frame and stays unchanged).
  - Animation of the theme transition beyond what already exists via
    `transition: ...` on individual properties; no global crossfade.
  - Refactoring colors out of `main.js` into a shared config; we keep the single
    point of duplication and document the contract.
  - Restyling the auto-update DMG or any non-renderer surface.

## Context & Research

### Relevant Code and Patterns

- `electron/renderer/styles.css` — single stylesheet, all tokens in `:root`, OKLCH
  color space, no nested theming today. Comment at top documents the "warm-dark
  restoration lab" intent — light mode must respect that brief.
- `electron/renderer/index.html` — header markup at `.app-header` is where the
  toggle button will live, alongside the existing `.btn-check-update`. CSP is
  `style-src 'self' 'unsafe-inline'` so inline `<style>` is allowed but not
  needed; we keep all theme work in the external CSS file.
- `electron/renderer/renderer.js` — pure DOM/IPC code, no framework. The
  existing `versionBadge` and `checkUpdateBtn` wiring (lines 26-54) is the
  pattern to mirror for the theme toggle.
- `electron/preload.js` — contextBridge surface. We extend it with two helpers
  (`getTheme`, `setTheme`) so persistence does not depend on `localStorage`
  availability inside the sandboxed renderer.
- `electron/main.js` — `BrowserWindow` is created with
  `backgroundColor: '#181612'` (line 73). This literal must be replaced with a
  theme-aware initial value plus a runtime `setBackgroundColor` call when the
  theme changes.
- Existing media-query pattern: `@media (prefers-reduced-motion: reduce)` at
  line 629. Demonstrates the file already uses media queries; the
  `prefers-color-scheme` query will follow the same shape.

### Institutional Learnings

- `docs/solutions/best-practices/` is the only solutions sub-directory; no
  prior light-mode or theming solutions are documented. There is no
  institutional precedent to violate.
- `CLAUDE.md` "Rebuild DMGs after every compilation" rule applies — every
  iteration of this work must be exercised in a packaged build before being
  declared done.

### External References

External research skipped: the codebase has a strong, self-contained CSS
pattern (single file, tokenized `:root` palette, OKLCH) that the change has to
match exactly. Stock guidance on light-mode would not improve fidelity to the
existing aesthetic.

## Key Technical Decisions

- **Theme switching mechanism: `data-theme` attribute on `<html>`.** A single
  attribute (`data-theme="light"` / `data-theme="dark"`) toggled at the root
  element drives a `[data-theme="light"]` token block in `styles.css`. This
  beats CSS-only `@media (prefers-color-scheme)` because it lets us honour an
  *explicit* user override, while still falling back to the OS preference on
  first run. Rationale: aligns with R1 and R2 simultaneously without scattering
  conditional logic across components.

- **Light-mode palette: warm paper, not cold gray.** Light surfaces use OKLCH
  hues in the same warm family (~65-75°) as the dark palette so the amber
  accent reads naturally on both. The accent itself shifts very slightly darker
  in light mode (lower L, same C/H) so AA contrast on white-paper holds.
  Rationale: R3 — preserve the restoration-lab identity.

- **Persistence via `electron-store`-style JSON file in `app.getPath('userData')`,
  exposed through preload.** We do not use `localStorage` directly. Reason:
  keeps the renderer pure, survives DevTools clearing, and matches the existing
  pattern of routing all stateful operations through preload's `window.api`.
  We write a plain `theme.json` with `fs` from `main.js` — no new dependency.

- **Initial theme resolution order:**
  1. Stored explicit choice (if any) → use it.
  2. Otherwise read `nativeTheme.shouldUseDarkColors` from Electron at window
     creation → seed `data-theme` and `BrowserWindow.backgroundColor`.
  3. Send the resolved theme to the renderer via the preload bridge before any
     paint, eliminating a flash-of-wrong-theme.

- **Window background color:** map two literals — `#181612` (current dark) and
  a new light value — and call
  `mainWindow.setBackgroundColor(...)` whenever the theme changes. The two
  literals are documented next to the CSS `--bg` token they shadow so future
  edits stay in sync. Rationale: R5 — no flash on launch or toggle.

- **Toggle UI: icon-only button in the header, left of "Buscar actualización".**
  Sun/moon SVG that swaps based on current theme. Reuses `.btn-check-update`
  visual style for consistency. Rationale: minimal new UI surface, no layout
  reflow at typical window widths (≥620 px from `main.js` `minWidth`).

- **No theme transition animation.** Individual existing transitions
  (`color`, `border-color`, `background`) will animate naturally where present;
  we deliberately do not add a global crossfade because abrupt token swap is
  acceptable for an explicit user action and avoids a layered perf concern in
  the log panel. Documented as out of scope above.

## Open Questions

### Resolved During Planning

- **Where to persist the choice?** → `theme.json` in
  `app.getPath('userData')`, written via `main.js`. No localStorage, no new
  dependency.
- **Should the toggle override the OS preference permanently?** → Yes. Once
  the user clicks the toggle, the explicit choice wins on every subsequent
  launch until they "reset" by — out of scope — but a simple way to reset is
  documented in code comments (delete `theme.json`).
- **Three-state toggle (light/dark/system) vs binary?** → Binary for v1.
  Simpler UI, simpler persistence, and the system-preference behavior is still
  available implicitly: it only kicks in until the user makes their first
  explicit choice. Adding "system" as an explicit value can come later.
- **Where does the toggle live?** → Header, left of "Buscar actualización",
  marked `-webkit-app-region: no-drag`.

### Deferred to Implementation

- **Exact OKLCH values for the light palette.** The plan fixes the *shape*
  (warm hue, slightly darker amber accent on white-paper, AA contrast for all
  text tiers). Final tuning happens in CSS during Unit 1 with the running app
  open — picking exact L values for `--bg`, `--surface`, `--surface-2`,
  `--border`, `--border-focus`, `--text`, `--text-muted`, `--text-faint` is a
  visual judgement call that belongs in `ce:work`, not here.
- **Whether the `.anchor-dot` `box-shadow` and `border: 2px solid #fff` need
  light-mode-specific values.** It is a literal `#fff` today. We may need to
  swap to a token, or it may still read fine on light surfaces because the dot
  sits over a film-frame photo, not over a UI surface. Decide visually in
  Unit 1.
- **Whether the `.update-banner` amber-overlay tints (`oklch(74% 0.14 68 / 0.30)`,
  etc.) need light-mode equivalents.** They likely do — a 30% amber tint over
  a near-white background may wash out — but this is a tuning call best made
  with the banner visible.

## Implementation Units

- [ ] **Unit 1: Define light-mode tokens and `data-theme` selector**

**Goal:** Introduce a complete `[data-theme="light"]` token block in
`styles.css` that mirrors every variable currently declared in `:root`, plus
audit-and-fix any hard-coded color literals that would not flip with the tokens.

**Requirements:** R3, R4

**Dependencies:** None

**Files:**
- Modify: `electron/renderer/styles.css`

**Approach:**
- Move the existing `:root { ... }` body into a `:root, :root[data-theme="dark"]
  { ... }` selector (so the dark palette remains the default if the attribute
  is missing).
- Add a `:root[data-theme="light"] { ... }` block with the inverted/warm-paper
  palette: light warm-paper surfaces, dark warm-ink text, slightly darker
  amber for AA contrast, light-mode-appropriate state-color lo/mid alpha
  overlays.
- Audit the file for color literals not driven by tokens. Known suspects from
  the current file:
  - `.anchor-dot` uses `oklch(63% 0.17 25 / 0.18)` and `border: 2px solid #fff`
    (lines ~705-710). Replace `#fff` with a new `--anchor-ring` token whose
    light-mode value is a contrasting warm-dark.
  - `.anchor-dot::before / ::after` use `rgba(255, 255, 255, 0.7)` for the
    crosshair lines. Replace with a token that flips per theme.
  - `.update-banner` and `.update-banner__btn` embed several literal
    `oklch(74% 0.14 68 / X)` overlays. Either keep amber-on-tint (likely fine)
    or expose them as alpha tokens. Decide visually.
- Keep the `prefers-reduced-motion` block untouched.

**Patterns to follow:**
- Existing `:root { ... }` token order and grouping (Surfaces, Text, Accent,
  State, Typography, Easing, Button-text-on-color).
- OKLCH color space throughout. Do not introduce hex except where already
  required (button text on red/amber stays as a token).

**Test scenarios:**
- Manual visual inspection: with `data-theme="light"` set on `<html>` from
  DevTools, every section of the app (header, drop zone in idle/over/loaded/
  error states, path inputs, params section open and closed, run button in
  idle/running/disabled, progress bar in default/done/error, log empty/with
  lines/error line/success line, preview section with anchor dot, update
  banner) is legible and on-brand.
- Edge case: `:focus-visible` outline (`outline: 2px solid var(--amber)`)
  remains visible on every focusable element in light mode.
- Edge case: drop-zone `is-error` red-tinted background still reads as an
  error state on a light surface.
- Test expectation: visual only — no automated tests for CSS token contents.

**Verification:**
- Toggling `data-theme="light"` in DevTools while running `npm start` produces
  a coherent warm-paper UI with no obviously broken element.
- Toggling back to `data-theme="dark"` (or removing the attribute) restores the
  current visual exactly — pixel-level diff is acceptable as long as the
  intent matches.

---

- [ ] **Unit 2: Add theme toggle button to the header**

**Goal:** Render a sun/moon icon-only button in the header that visually
matches the existing "Buscar actualización" affordance, is keyboard-accessible,
and announces its state to assistive tech.

**Requirements:** R1

**Dependencies:** Unit 1 (so the button itself is themed correctly).

**Files:**
- Modify: `electron/renderer/index.html`
- Modify: `electron/renderer/styles.css`

**Approach:**
- Add a `<button class="btn-theme-toggle" id="themeToggleBtn"
  type="button" aria-label="Cambiar tema" title="Cambiar tema"
  style="-webkit-app-region:no-drag">` inside `.app-header`, immediately before
  the existing `.btn-check-update`. The button contains two SVG icons (sun and
  moon); the inactive one is `hidden`.
- Add `.btn-theme-toggle` styles mirroring `.btn-check-update`'s visual
  weight: same border, same hover/focus treatment, slightly tighter padding
  because it is icon-only.
- Use the same focus-visible outline pattern (`outline: 2px solid var(--amber)`).
- Mark `aria-pressed` as a hint of state (`true` when in light, `false` when
  in dark — wired in Unit 3).
- Keep the button's left-margin so the existing
  `.btn-check-update { margin-left: auto; }` still pushes update to the right.
  The toggle sits next to the badge, not next to the update button.

**Patterns to follow:**
- `.btn-check-update` for visual weight, hover transition (`color 0.13s,
  border-color 0.13s`), and focus-visible.
- Existing inline SVG style in `index.html` (drop-icon, params-chevron) — same
  stroke-based icons, `currentColor`, no fills.

**Test scenarios:**
- Happy path: button is visible in the header on app launch.
- Edge case: at the minimum window width (`620 px` from `main.js`) the header
  does not wrap or clip; the title, badge, toggle and update button all fit.
- Edge case: tabbing through the page reaches the toggle in a sensible order
  (after the version badge / update button, or before — pick one and document).
- Accessibility: `aria-label`, `aria-pressed`, and a visible focus ring all
  present.
- Test expectation: visual only; no automated DOM tests in this repo.

**Verification:**
- Button visible, focusable, hover-able, click-able. State (sun vs moon) does
  not yet change anything — that's Unit 3.

---

- [ ] **Unit 3: Wire toggle, persistence, and OS-preference fallback**

**Goal:** Apply `data-theme` to `<html>` based on (1) stored explicit choice,
or (2) OS preference, and persist updates when the user clicks the toggle.

**Requirements:** R1, R2

**Dependencies:** Units 1 and 2.

**Files:**
- Modify: `electron/main.js`
- Modify: `electron/preload.js`
- Modify: `electron/renderer/renderer.js`

**Approach:**
- **`main.js`:**
  - On `app.whenReady()`, read `theme.json` from `app.getPath('userData')`
    (if present). If missing or unparseable, fall back to
    `nativeTheme.shouldUseDarkColors ? 'dark' : 'light'`. Store the resolved
    value on a module-level `currentTheme` variable.
  - Pass `currentTheme` and the matching `backgroundColor` literal to
    `new BrowserWindow(...)` so there is no flash on launch.
  - Expose two IPC handlers:
    - `theme:get` returns `currentTheme`.
    - `theme:set` writes the new value to `theme.json` synchronously
      (single-line JSON, ~30 bytes) and calls
      `mainWindow.setBackgroundColor(...)` with the matching literal.
  - Document next to the literals that they shadow `--bg` from `styles.css`.
- **`preload.js`:** add `getTheme: () => ipcRenderer.invoke('theme:get')` and
  `setTheme: (t) => ipcRenderer.invoke('theme:set', t)` to the `window.api`
  object.
- **`renderer.js`:**
  - Early in the script, before any UI logic, `await window.api.getTheme()`
    and set `document.documentElement.dataset.theme = theme`. To avoid a
    flicker, also set the `aria-pressed` attribute on the toggle and swap
    which SVG icon is visible.
  - Wire `themeToggleBtn.addEventListener('click', ...)` to flip the value,
    update the DOM (`dataset.theme`, `aria-pressed`, icon visibility), and
    call `window.api.setTheme(newTheme)` (fire-and-forget).
  - There is no need to listen to `nativeTheme` "updated" events from the OS
    in v1 — the user's explicit choice always wins after the first session.

**Execution note:** Coordinate with Unit 4: the same `backgroundColor` literal
mapping is consumed there.

**Patterns to follow:**
- `preload.js` `contextBridge.exposeInMainWorld('api', { ... })` — extend the
  same object, do not introduce a second bridge.
- `renderer.js` IIFE-style top-level `await` is not used today; mirror the
  existing pattern of attaching DOM listeners synchronously and resolving the
  initial theme via a small `(async () => { ... })()` block at the very top.

**Test scenarios:**
- Happy path: launch with no `theme.json` and the OS in Dark Mode → app loads
  in dark; toggle once → switches to light, `theme.json` now contains
  `{"theme":"light"}`. Quit and relaunch → loads in light. Toggle once → back
  to dark, file updated. Quit and relaunch → loads in dark.
- Happy path (OS Light): launch with no `theme.json` and the OS in Light Mode
  → app loads in light.
- Edge case: corrupt `theme.json` (e.g., empty file or invalid JSON) → fall
  back to OS preference, do not throw.
- Edge case: `theme.json` exists but contains an unrecognised value (e.g.,
  `"system"`) → fall back to OS preference. Do not crash.
- Edge case: rapid double-click on the toggle does not get the renderer and
  the persisted file out of sync.
- Integration: clicking the toggle updates both `<html data-theme>` *and*
  the `BrowserWindow` background color — the title bar / window chrome
  matches the renderer immediately, with no visible flash.

**Verification:**
- All scenarios above behave as described in a manual run with `npm start`
  and a packaged DMG (per `CLAUDE.md` rebuild rule).

---

- [ ] **Unit 4: Sync `BrowserWindow.backgroundColor` with theme**

**Goal:** Eliminate the dark-flash-on-launch in light mode and white-flash-on-
launch in dark mode by setting the right `backgroundColor` at window creation
*and* on every theme change.

**Requirements:** R5

**Dependencies:** Unit 3 (the IPC handler that triggers the change lives there).

**Files:**
- Modify: `electron/main.js`

**Approach:**
- Replace the literal `backgroundColor: '#181612'` (line 73) with a constant
  pulled from a small `THEME_BG = { dark: '#181612', light: '<TBD>' }` map
  declared at module top. The exact light value is the same color the
  light-mode `--bg` token resolves to, expressed as hex (Electron's
  `setBackgroundColor` accepts CSS hex; OKLCH is not supported there yet, so
  we convert once and document the mapping).
- At window creation, use `THEME_BG[currentTheme]`.
- In the `theme:set` handler from Unit 3, call
  `mainWindow.setBackgroundColor(THEME_BG[newTheme])` after writing the file.
- Add a comment block above `THEME_BG` documenting that the values must match
  the `--bg` token in `electron/renderer/styles.css` for the relevant theme,
  and pointing readers to that file.

**Patterns to follow:**
- The current single literal in `createWindow()` — same call site, just a
  parameterised value.

**Test scenarios:**
- Happy path: launch in light mode with `theme.json` set → no dark flash on
  the macOS title bar before the renderer paints.
- Happy path: launch in dark mode (default) → no white flash.
- Edge case: rapid theme toggling does not visibly tear the window chrome.
- Test expectation: visual only.

**Verification:**
- Launch from the packaged DMG (`./scripts/build-local.sh`) in both modes and
  observe the first ~200 ms of paint. No flash of the opposite theme color.

---

- [ ] **Unit 5: Light-mode tuning pass**

**Goal:** Walk every interactive state and visual surface with the running app
in light mode and resolve the deferred tuning items.

**Requirements:** R3, R4

**Dependencies:** Units 1-4.

**Files:**
- Modify: `electron/renderer/styles.css` (only)

**Approach:**
- With `npm start` running, exercise each state below and adjust tokens or
  per-selector overrides as needed:
  - Drop zone: idle, drag-over, loaded, error.
  - Path inputs: empty, populated, focused.
  - Params section: collapsed, expanded; numeric inputs with focus; select
    dropdown.
  - Run button: enabled, disabled, hover, focus, running ("Cancelar"), active.
  - Progress bar: 0%, mid-progress, done (green), error (red).
  - Log panel: empty placeholder, normal lines, error line, success line, a
    log scrolled past the visible region (custom scrollbar must be visible
    on light surface).
  - Preview section: image loaded, anchor dot placed, hint text legible.
  - Update banner: visible with download progress.
- Decide on `--anchor-ring` and `.anchor-dot::before / ::after` cross-hair
  values per theme.
- Decide whether `.update-banner` overlays need light-mode equivalents.
- Confirm AA text contrast on all text tiers (`--text`, `--text-muted`,
  `--text-faint`) against `--surface` and `--surface-2`. Bump L of `--text-faint`
  if needed in light mode (its dark-mode value already had to be raised — see
  the comment at line 24).

**Patterns to follow:**
- Existing comment style in the CSS file (block headers with em-dashes, brief
  intent notes). Document any *new* light-mode-specific override with a one-
  line comment so a future reader knows why it exists.

**Test scenarios:**
- Happy path: every state above looks intentional and on-brand in both themes.
- Edge case: `prefers-reduced-motion` continues to disable transitions in both
  themes (the `@media` block already handles this — confirm not regressed).
- Edge case: a window resized to its minimum dimensions still renders the
  header without clipping in light mode.
- Test expectation: visual only.

**Verification:**
- Manual side-by-side of dark and light mode with a screenshot of each major
  state. No broken or unreadable surface.

## System-Wide Impact

- **Interaction graph:** Three surfaces collaborate — the renderer
  (`<html data-theme>` attribute), the preload bridge (`getTheme` / `setTheme`),
  and `main.js` (file persistence + `BrowserWindow.setBackgroundColor`). Each
  has a single responsibility; the data flow is one-way per direction
  (`main → renderer` on launch, `renderer → main` on toggle).
- **Error propagation:** A corrupt or missing `theme.json` must never crash
  the app. The fallback chain is explicit: stored value → OS preference →
  hard-coded "dark" if even `nativeTheme` fails for some reason.
- **State lifecycle risks:** None significant. The persisted state is a single
  string in a single file; there is no migration story for v1.
- **API surface parity:** The preload `window.api` object gains two methods.
  This is additive; no existing IPC consumer changes shape.
- **Integration coverage:** The "no flash on launch" guarantee (R5) is the
  only cross-layer behavior that unit-level CSS testing would not catch —
  it requires `main.js` to seed the `BrowserWindow` with the right
  `backgroundColor` *before* the renderer paints. Unit 4's verification
  exercises this end-to-end.
- **Unchanged invariants:**
  - Python pipeline, `stabilizer_cli.py` JSON-lines protocol, and all existing
    `ipcMain.handle(...)` channels are unchanged.
  - The `--amber` accent's hue (~68°) and chroma (~0.14) are unchanged in both
    themes; only L shifts slightly in light mode.
  - The anchor-dot's red-overlay color and crosshair geometry are unchanged
    semantically; only the ring/cross color tokens become theme-aware.

## Risks & Dependencies

| Risk | Mitigation |
|------|------------|
| Light-mode amber loses contrast on near-white surfaces and the run-button text becomes hard to read. | Lower L on the light-mode `--amber` so the button still reads at AA against its own background; verify with the existing `--btn-text-on-amber` contrast pair. |
| Hard-coded `#fff` / `rgba(255,255,255,...)` in `.anchor-dot` look broken on light surfaces. | Unit 1 audits and tokenises these explicitly; Unit 5 tunes them with the app open. |
| Dark flash on launch in light mode (or vice versa) because `BrowserWindow.backgroundColor` is set before the renderer reads `theme.json`. | Unit 4 sets `backgroundColor` from `main.js`'s already-resolved `currentTheme` *before* the window paints. The renderer never has to override it. |
| `theme.json` write race when the user double-clicks the toggle quickly. | Persistence is synchronous and idempotent; the worst case is two consecutive writes of the same value, which is harmless. |
| Auto-update banner amber overlays wash out on light surfaces. | Unit 5 tunes the overlay alpha or token values per theme. |

## Documentation / Operational Notes

- No README or user-doc changes are strictly required, but the `CLAUDE.md`
  feedback rule "Rebuild DMGs after every compilation" applies — every iteration
  in Units 3-5 must be exercised in a packaged build, not just `npm start`.
- The `THEME_BG` map in `main.js` and the `--bg` token in `styles.css` form a
  duplicated-but-documented contract. A short comment in each file should
  point at the other so a future edit to one is unlikely to forget the other.
- No telemetry, no rollout flag, no migration. The first launch after the
  upgrade simply respects the OS preference until the user toggles.

## Sources & References

- Origin document: none — request was direct ("agregale light mode al app").
  Planning bootstrap captured problem frame, scope, and success criteria above.
- Related code:
  - `electron/renderer/styles.css` (token palette)
  - `electron/renderer/index.html` (header markup)
  - `electron/renderer/renderer.js` (DOM wiring)
  - `electron/preload.js` (contextBridge surface)
  - `electron/main.js` (BrowserWindow creation, IPC handlers)
- Related plans (recent UI / renderer work for context):
  - `docs/plans/2026-04-14-002-feat-preview-zoom-rectangle-selection-plan.md`
  - `docs/plans/2026-04-11-001-feat-corner-anchor-and-expanded-preview-plan.md`
- External docs: none (intentional — see "External References" above).
