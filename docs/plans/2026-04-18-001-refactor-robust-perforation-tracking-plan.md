---
title: "refactor: Robust perforation tracking via contextual template + multi-peak disambiguation"
type: refactor
status: completed
date: 2026-04-18
origin: docs/brainstorms/2026-04-18-robust-perforation-tracking-requirements.md
---

# Robust Perforation Tracking via Contextual Template + Multi-Peak Disambiguation

## Overview

Reemplazar el tracking actual (template chico hardcoded + NCC global + last_pos update) por un tracking robusto a dos dimensiones de failure:

1. **Template asimétrico con contexto no-periódico**, auto-escalado a la resolución del scan.
2. **Detección top-K de picos NCC** con ranking por `NCC × proximidad a predicción × dominancia del pico`, más un predictor de movimiento frame-a-frame que no se contamina con matches de baja confianza.

El rotation template también se escala al tamaño del frame para eliminar el drift rotacional observado. No hay cambios de UI ni de contrato CLI.

## Problem Frame

Ver `docs/brainstorms/2026-04-18-robust-perforation-tracking-requirements.md` — Problem Frame.

Resumen: las perforaciones son visualmente casi idénticas entre sí; un template pequeño no las desambigua. El caso del cliente es 8mm a 4056×3040 donde cada perf mide ~920×560 y el template actual es 120×120 — captura solo una esquinita. Cuando el movimiento inter-frame es grande, el NCC global puede lockearse a la perf vecina, `last_pos` se contamina, y el error se propaga. Paralelamente, el rotation template chico produce ruido sub-décima-de-grado que se acumula visiblemente en 14 frames.

## Requirements Trace

- R1-R3: Template design (contexto no-periódico, auto-scaled, rotation template con brazo de palanca amplio)
- R4-R6: Multi-peak matching con ranking combinado y flag de ambigüedad
- R7-R9: Predictor de movimiento + ventana dinámica + anti-contaminación de `last_pos`
- R10-R11: Debug output y métricas en reporte

## Scope Boundaries

- Un solo click de anchor del usuario (no dos anchors, no UI changes).
- No phase correlation / registration global.
- No Hough del borde del film como referencia primaria (se deja como posible validación futura).
- No cambios en formato de output ni contrato CLI; el reporte gana columnas pero mantiene formato legible.

## Context & Research

### Relevant Code and Patterns

- `src/perforation_stabilizer_app.py:50-84` — `_build_perforation_template` (hardcoded `patch_radius=60`).
- `src/perforation_stabilizer_app.py:87-183` — `_template_match_perforation` (NCC global, `cv2.matchTemplate` + parabolic sub-pixel).
- `src/perforation_stabilizer_app.py:186-207` — `_build_rotation_template` (hardcoded `half_w=60, half_h=150`).
- `src/perforation_stabilizer_app.py:210-260` — `_estimate_rotation` (ECC MOTION_EUCLIDEAN).
- `src/perforation_stabilizer_app.py:263+` — `stabilize_folder` pipeline; lógica de `last_pos`, `search_radius=220`, `max_jump=180`.
- `tests/test_detection.py` — fixtures sintéticos con `make_frame(perf_y_fracs)`. Patrón a seguir: frames sintéticos con rectángulos brillantes simulando perfs en posiciones conocidas.

### External References

No external research requerido — este es un cambio algorítmico puntual sobre APIs de OpenCV ya en uso (`matchTemplate`, `minMaxLoc`, `findTransformECC`). Patrones de multi-peak detection sobre correlation maps son estándar (mask-and-repeat sobre `minMaxLoc`).

## Key Technical Decisions

- **Auto-scaling via detección de perf desde frame 1**: umbralización Otsu en la región alrededor del anchor para encontrar el bounding box de la perf clickeada. El template se construye como un bbox expandido asimétricamente: mismo ancho que la perf + margen, altura = 1.5× a 2× el alto de la perf (para incluir parte del film negro adyacente arriba Y abajo — esto es lo que hace el template no-periódico: una perf arriba ve mucho negro abajo; una perf abajo ve mucho negro arriba).
  - *Rationale:* esta asimetría vertical es exactamente lo que hoy NCC no tiene y por eso salta a la perf vecina.
- **Top-K peaks via mask-iterativo**: correr `cv2.minMaxLoc`, registrar pico, poner a 0 una vecindad de radio ≈ tamaño del template, repetir K veces. K=5 por default.
  - *Rationale:* simple, O(K) sobre el mismo correlation map, sin dependencia extra (`scipy.ndimage` opcional).
- **Predictor de movimiento simple (exponential smoothing del delta)** en vez de Kalman completo.
  - *Rationale:* el predictor solo desambigua entre candidatos del top-K; no reemplaza al NCC. La precisión sub-píxel la sigue dando el match. Kalman agrega complejidad sin valor adicional acá.
- **Anti-contaminación**: si el pico ganador no supera un margen de confianza sobre el segundo pico (ambigüedad), no actualizar predictor. Reusar la predicción anterior y marcar el frame como ambiguo. La posición usada para warp será la predicción, no un candidato dudoso.
- **Rotation template con altura ≥30% del frame**: `half_h = int(0.3 * frame_h)` con cap superior.
- **Backwards-compat parameter**: exponer `patch_radius=None` (auto) como default pero permitir override explícito para testing; los tests sintéticos actuales usan frames chicos (1000×1200) donde el auto-scaling debería seguir dándoles templates razonables.

## Open Questions

### Resolved During Planning

- *¿Detección de tamaño de perf: umbralización vs heuristic?*: Otsu sobre un ROI alrededor del anchor + contours + filtrado por área y aspect ratio. Fallback a heuristic `frame_h/10` si falla.
- *¿Peak-finding: scipy vs OpenCV iterativo?*: iterativo con OpenCV (sin dependencia nueva).
- *¿Predictor: Kalman vs EMA?*: EMA del delta (alpha=0.6).

### Deferred to Implementation

- Valores concretos de los coeficientes del score combinado (peso de NCC vs proximidad vs dominancia). Se ajustan empíricamente contra el batch `EXPORT TEST FRAMES/`.
- Umbral exacto de "dominancia" para flag de ambigüedad (ej. pico #1 debe superar pico #2 en al menos 0.05 NCC absoluto, o 10% relativo — a definir con evidencia).
- Cap superior del tamaño del rotation template para scans extremadamente altos (evitar consumo excesivo de memoria en ECC).

## High-Level Technical Design

> *Esto ilustra el shape de la solución. Es guía direccional para review, no especificación de implementación.*

```text
Frame N (first):
  anchor (x, y)
  ├─ detect_perf_bbox(anchor) ──► perf_w, perf_h       [auto-scale]
  ├─ build_contextual_template(perf_w, perf_h)
  │    └─ asymmetric vertical crop: [cx±perf_w, cy±1.5·perf_h]
  └─ build_rotation_template(half_h = 0.3·frame_h)

Frame N+1..N+K:
  gray ──► matchTemplate(gray, template) ──► corr_map
           │
           └─ extract_top_k_peaks(corr_map, K=5)
                └─ rank each peak by:
                      score = ncc
                            · motion_proximity(predicted_pos)
                            · peak_dominance(corr_map, peak, radius=perf_spacing)
                │
                ├─ if score_1 - score_2 < ε  and  |pos_1 - pos_2| ≈ perf_spacing:
                │    ► AMBIGUOUS
                │    ► use predicted_pos; do not update predictor
                │    ► save debug image with top-K overlaid
                │
                └─ else:
                     ► use peak_1 (with sub-pixel refinement)
                     ► update predictor: EMA of delta
                     ► run rotation ECC on rot_template

Report:
  total_frames, failed_detections, ambiguous_frames, motion_rejected_frames
```

## Implementation Units

- [ ] **Unit 1: Auto-scaled contextual template builder**

**Goal:** Reemplazar `_build_perforation_template` por una versión que detecta el tamaño de la perf clickeada y construye un template asimétrico con contexto vertical.

**Requirements:** R1, R2.

**Dependencies:** Ninguna.

**Files:**
- Modify: `src/perforation_stabilizer_app.py` (función `_build_perforation_template`; agregar helper `_detect_perf_bbox`)
- Test: `tests/test_detection.py` (nueva clase `TestContextualTemplate`)

**Approach:**
- Nuevo helper `_detect_perf_bbox(frame, anchor, search_radius=200)`: umbraliza (Otsu) un ROI alrededor del anchor, encuentra contornos, filtra por aspect ratio razonable (0.5-2.5) y área > threshold, devuelve el bbox cuyo centro esté más cerca del anchor.
- `_build_perforation_template(frame, anchor, patch_radius=None)`:
  - Si `patch_radius is None`, detectar bbox. Construir template con ancho `bbox_w + 2·margin_x` y alto `2× bbox_h` (asimétrico vertical para capturar negro arriba + perf + negro abajo).
  - Fallback: si detección falla, usar heuristic `patch_radius = max(60, frame_h // 10)`.

**Patterns to follow:**
- Mismo contract (retorna `(template, (x0, y0))` o `(None, None)`).
- Sigue usando grayscale.

**Test scenarios:**
- Happy path: frame sintético con perf de 70×100 en posición conocida → template devuelto tiene aprox 70+margin × 200 (altura 2× perf_h), origen correcto.
- Happy path: template incluye píxeles negros arriba Y abajo de la perf (verificar con assertions sobre bordes del template).
- Edge case: anchor en borde superior del frame (bbox se trunca) → template válido pero de altura reducida; no crash.
- Edge case: detección falla (anchor sobre área uniforme sin contraste) → fallback heuristic kicks in, retorna template no-None.
- Edge case: `patch_radius` explícito (backwards-compat) → se respeta, no se ejecuta auto-scaling.

**Verification:**
- Template asimétrico verificable: para un perf centrado verticalmente, la mitad superior y la mitad inferior del template difieren significativamente (NCC auto-correlación entre mitades es baja).

---

- [ ] **Unit 2: Top-K peak extraction sobre correlation map**

**Goal:** Reemplazar el único `minMaxLoc` por extracción de los top-K picos locales del mapa NCC.

**Requirements:** R4.

**Dependencies:** Ninguna (en paralelo con Unit 1).

**Files:**
- Modify: `src/perforation_stabilizer_app.py` (agregar helper `_extract_top_k_peaks`; modificar `_template_match_perforation` para devolver candidatos en vez de un solo match)
- Test: `tests/test_detection.py` (nueva clase `TestMultiPeakMatching`)

**Approach:**
- Nuevo helper `_extract_top_k_peaks(corr_map, k=5, suppression_radius=None)`:
  - Loop k veces: `minMaxLoc`, guardar `(x, y, score)`, setear a −∞ una ventana de lado `2·suppression_radius` alrededor del pico.
  - `suppression_radius` por default = `min(corr_map.shape) // 4` o el `perf_h/2` si se pasa.
- Refactor de `_template_match_perforation` para devolver `list[(cx, cy, confidence)]` con sub-pixel refinement aplicado a cada pico. Mantener wrapper legacy que devuelve solo el primero (no romper callers existentes de tests).

**Patterns to follow:**
- Sub-pixel refinement (parabolic) ya implementado — reusar la misma lógica por pico.

**Test scenarios:**
- Happy path: correlation map sintético con 3 picos conocidos → los 3 son devueltos en orden descendente de score.
- Happy path: K=5 sobre correlation map con solo 2 picos claros → devuelve 5 entradas pero las 3-5 tienen score bajo (esperado).
- Edge case: suppression_radius mayor que el mapa → devuelve solo 1 pico.
- Integration: `_template_match_perforation` sobre un frame con 2 perfs idénticas → ambos picos están en la lista, con NCC similar.

**Verification:**
- En un test con 2 perfs idénticas verticalmente separadas, los dos top-peaks están cerca de las perfs reales (±5px) con confianza similar.

---

- [ ] **Unit 3: Motion predictor y ranking combinado con flag de ambigüedad**

**Goal:** Agregar lógica de selección del peak correcto combinando NCC + proximidad a predicción + dominancia, con detección de ambigüedad.

**Requirements:** R5, R6, R7, R9.

**Dependencies:** Unit 2.

**Files:**
- Modify: `src/perforation_stabilizer_app.py` (nueva clase o función `_MotionPredictor`; función `_rank_candidates`; integración en `stabilize_folder`)
- Test: `tests/test_detection.py` (nueva clase `TestRankingAndAmbiguity`)

**Approach:**
- `_MotionPredictor`: estado `{last_pos, delta_ema}`. Método `predict()` → `last_pos + delta_ema`. Método `update(pos)` → delta_ema = 0.6·new_delta + 0.4·delta_ema.
- `_rank_candidates(candidates, predicted_pos, perf_spacing)`:
  - Para cada candidato, score = `ncc × exp(-dist_to_prediction / perf_spacing) × dominance`.
  - `dominance` = NCC del candidato / max(NCC de candidatos dentro de `perf_spacing`).
  - Retorna lista ordenada y un flag `ambiguous` si `score_1 - score_2 < ε` y `|pos_1 - pos_2|` ≈ perf_spacing (±20%).
- En `stabilize_folder`, loop de detección usa predictor:
  - Si ranking es inequívoco → usar peak #1, update predictor.
  - Si ambiguo → usar `predict()` como posición, **no** update predictor, contar frame como ambiguo.

**Test scenarios:**
- Happy path: 2 candidatos, uno cercano a la predicción, otro lejano → se elige el cercano aunque su NCC sea un poco menor.
- Happy path: 2 candidatos equidistantes de la predicción pero con NCC muy diferentes → gana el de mayor NCC.
- Edge case: 2 candidatos casi idénticos en score y separados por ~perf_spacing → `ambiguous=True`.
- Edge case: Un solo candidato → nunca ambiguo.
- Integration: secuencia de 10 frames con movimiento constante donde el frame 5 tiene perfs idénticas duplicadas → predictor mantiene tracking correcto, frame 5 flag'd como ambiguo pero no contamina el estado.

**Verification:**
- Test de regresión: una secuencia donde el algoritmo actual salta a la perf vecina debe resolver correctamente con el nuevo ranking.

---

- [ ] **Unit 4: Rotation template auto-escalado**

**Goal:** Escalar el rotation template para tener brazo de palanca vertical proporcional al frame, eliminando drift sub-grado.

**Requirements:** R3.

**Dependencies:** Ninguna.

**Files:**
- Modify: `src/perforation_stabilizer_app.py` (función `_build_rotation_template`)
- Test: `tests/test_detection.py` (extender `TestRotationEstimation` existente)

**Approach:**
- `half_h = int(max(150, 0.3 * frame_h))` con cap opcional (ej. `min(half_h, 1000)` para limitar memoria de ECC).
- `half_w` se mantiene proporcional al ancho de la perf detectada.
- Verificar que el template cabe en el frame antes de construirlo; fallback a tamaño actual si no.

**Test scenarios:**
- Happy path: frame 4000×3000, anchor en (500, 1500) → rotation template tiene altura ≥900 px (30% de 3000).
- Edge case: frame 1000×1200 (test existente) → no regresa rotaciones más ruidosas que las actuales.
- Happy path: rotación sintética aplicada (ej. 0.2°) es recuperada con error <0.05°.

**Verification:**
- En synthetic test con rotación conocida de 0.1°, el ángulo estimado cae dentro de ±0.02° (antes: ±0.08°).

---

- [ ] **Unit 5: Integración en `stabilize_folder` + métricas de reporte**

**Goal:** Conectar todos los componentes en el pipeline principal y exponer las nuevas métricas (frames ambiguos, frames rechazados por motion-prior) en el reporte + logs + debug output.

**Requirements:** R8, R10, R11.

**Dependencies:** Units 1-4.

**Files:**
- Modify: `src/perforation_stabilizer_app.py` (cuerpo de `stabilize_folder`)
- Test: `tests/test_detection.py` (extender `TestAnchorWorkflow`)

**Approach:**
- Reemplazar loop actual de detección por: obtener candidatos → predictor.predict() → rank → decidir (update vs skip update).
- `search_radius` dinámico: primeras 5 frames con `search_radius = max(perf_spacing, 220)`; después adaptarse al `max(delta_ema × 3, perf_spacing/2)`.
- Contadores: `ambiguous_count`, `motion_rejected_count`, además del ya existente `failures`.
- Debug output ampliado: cuando un frame es ambiguo, guardar imagen con top-K puntos dibujados + labels de score.
- Reporte (`stabilization_report.txt`) agrega líneas: `ambiguous_frames`, `motion_rejected_frames`.

**Test scenarios:**
- Happy path: batch sintético de 20 frames sin ambigüedad → `ambiguous_count=0`, todos los frames detectados, reporte contiene las nuevas líneas.
- Integration: batch sintético donde 3 frames tienen perfs duplicadas ambiguas → `ambiguous_count=3`, estos 3 frames no rompen el tracking de los siguientes.
- Integration: backward-compat — los tests existentes de `TestAnchorWorkflow` siguen pasando sin modificación.

**Verification:**
- Ejecutar manualmente sobre `EXPORT TEST FRAMES/` (3500+ frames). Criterios:
  - `ambiguous_frames` reportado > 0 pero << total_frames.
  - Inspección visual frames 1 vs 14 del output: perfs verticalmente alineadas a simple vista (no drift rotacional visible).
  - Inspección visual todo el batch: cero saltos catastróficos.

---

- [ ] **Unit 6: Dogfooding + build**

**Goal:** Correr el pipeline end-to-end sobre el batch real del cliente, iterar sobre parámetros empíricos (pesos del score, umbrales de ambigüedad) hasta cumplir success criteria, luego rebuild de DMGs.

**Requirements:** Success criteria del doc origen.

**Dependencies:** Unit 5.

**Files:**
- Potencialmente tuning de constantes en `src/perforation_stabilizer_app.py`.
- No nuevos tests (estas constantes son empíricas).

**Approach:**
- Procesar `EXPORT TEST FRAMES/` (carpeta completa del cliente).
- Si se detectan regresiones visuales o ambigüedad excesiva, ajustar umbrales.
- Post-tuning: `uv run ruff check src/ && uv run pytest tests/` en verde.
- Rebuild DMGs siguiendo `scripts/build-local.sh`; codesign ad-hoc (ver memoria `feedback_codesign.md`); abrir la .app para validación manual.

**Test scenarios:**
- Test expectation: none — unidad de validación/tuning empírico, no agrega behavior nuevo testeable por unit tests.

**Verification:**
- Los 3 success criteria del origin doc cumplidos.
- Tests existentes + nuevos tests de unidades 1-5 en verde.
- App build abierta manualmente y verificada corriendo sobre el batch del cliente.

## System-Wide Impact

- **Interaction graph:** La CLI (`src/stabilizer_cli.py`) llama a `stabilize_folder` sin cambios de signature. Electron UI (`electron/main.js`) no se ve afectada — el contrato JSON de stdout se mantiene (misma estructura de progreso, reporte final extendido con campos nuevos pero retrocompatible).
- **Error propagation:** Cambios preservan el contract de `raise RuntimeError` en casos de "sin detecciones en absoluto". Frames ambiguos NO levantan excepción — se tratan como detecciones válidas-con-warning.
- **State lifecycle risks:** El predictor introduce estado mutable inter-frame; su inicialización debe resetear en cada llamada a `stabilize_folder` (no debe haber estado a nivel módulo).
- **API surface parity:** Signature pública de `stabilize_folder` invariable. `_build_perforation_template` gana `patch_radius=None` como default; callers explícitos siguen funcionando.
- **Integration coverage:** El test end-to-end sobre `EXPORT TEST FRAMES/` es la validación real del sistema integrado — los unit tests no prueban suficientemente el régimen de alta resolución + movimiento complejo.
- **Unchanged invariants:**
  - Output directory naming (`_ESTABILIZADO`).
  - JSON progress protocol entre CLI y Electron.
  - Formato de archivo de salida (JPEG/PNG según `jpeg_quality`).
  - Reporte `stabilization_report.txt` gana campos nuevos al final, no cambia los existentes.

## Risks & Dependencies

| Risk | Mitigation |
|------|------------|
| Auto-scaling del template falla en escaneos atípicos (contraste bajo, perfs no detectadas por Otsu) | Fallback heuristic (`patch_radius = max(60, frame_h // 10)`); log warning. |
| Los pesos del score combinado requieren más tuning del esperado y degradan casos simples que hoy funcionan | Unit 6 incluye ejecución sobre batches previamente exitosos como regresión; los tests sintéticos existentes son la primera línea de defensa. |
| Rotation template muy grande consume memoria significativa en ECC para scans de 8K+ | Cap explícito (`min(half_h, 1000)`); degradación graceful. |
| Motion predictor se desestabiliza en primeras frames (delta_ema no inicializado) | Inicializar con delta=0 y usar `search_radius` amplio en las primeras 5 frames. |
| `suppression_radius` del top-K mal calibrado devuelve picos dentro de la misma perf, no picos distintos | Usar `perf_spacing × 0.5` detectado o `min(corr_map.shape) // 4` como piso. |
| Cambios rompen el contract con Electron | Se mantiene estrictamente la signature y el JSON; reporte agrega campos pero no cambia existentes. |

## Documentation / Operational Notes

- Actualizar `CLAUDE.md` (sección Architecture → Python backend) con la nueva dinámica de tracking (menciones breves del ranking multi-peak y del motion predictor).
- Agregar entrada en `docs/solutions/` capturando: failure mode (salto a perf vecina + rotational drift), root cause (template chico y periódico), resolución (contexto asimétrico + top-K ranking + escalado por resolución).
- Rebuild DMGs + codesign ad-hoc + abrir `.app` post-build (ver `feedback_build_dmgs.md`, `feedback_codesign.md`).

## Sources & References

- **Origin document:** `docs/brainstorms/2026-04-18-robust-perforation-tracking-requirements.md`
- Related code: `src/perforation_stabilizer_app.py`, `src/stabilizer_cli.py`, `tests/test_detection.py`
- Test batch: `EXPORT TEST FRAMES/` (3500+ frames Regular 8mm del cliente Diego Fabriccio)
- Reference failure output: `EXPORT TEST FRAMES/EXPORT TEST - ESTABILIZADO (CON ERRORES)/`
