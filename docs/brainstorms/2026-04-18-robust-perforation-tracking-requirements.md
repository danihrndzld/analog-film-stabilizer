---
date: 2026-04-18
topic: robust-perforation-tracking
---

# Robust Perforation Tracking

## Problem Frame

El algoritmo actual de estabilización usa template matching (NCC) sobre un patch chico (radio 60px, total 120×120) alrededor del anchor clickeado por el usuario. En scans de alta resolución (medido: 4056×3040 px, Regular 8mm) las perforaciones miden ~920×560 px y están separadas ~2000 px verticalmente. El template es absurdamente pequeño relativo al feature, captura solo una esquinita de la perf, y las perforaciones son visualmente casi idénticas entre sí.

Failure modes observados:

1. **Salto catastrófico a perf vecina** (reportado por el cliente): cuando el film se mueve significativamente entre frames, el NCC puede lockearse a la perf de arriba/abajo y `last_pos` queda contaminado, propagando el error a frames siguientes. Resultado: "el film se va todo mal para arriba".
2. **Deriva rotacional frame a frame** (visible en el output del batch de test, frames 1→14): el rotation template (120×300 px hardcoded) no tiene suficiente brazo de palanca vertical en scans de alta resolución, por lo que ECC estima rotación con ruido sub-décima-de-grado que se acumula.
3. **Drift lateral no compensado**: cuando el scanner tiene slippage lateral, la X del anchor cambia de una toma a otra; la estabilización compensa la perf pero no detecta que todo el strip se corrió.

Contexto escaneo típico:
- Regular 8mm, 1 perforación por frame fotográfico
- Edge codes impresos en el borde del film (letras tipo "A G") — feature no-periódica útil
- Jitter inter-frame: puede ser comparable o superar el espaciado entre perfs (caso 3 confirmado por el cliente)

## Requirements

**Template design**
- R1. El template NCC debe incluir la perforación completa más contexto asimétrico no-periódico (borde del film, área negra adyacente, o porción de imagen) tal que visualmente un matcheo a la perf-vecina dé correlación significativamente menor.
- R2. El tamaño del template se auto-ajusta a la resolución del scan (derivado del tamaño detectado de la perf, no hardcoded).
- R3. El template de rotación (para ECC) tiene brazo de palanca vertical proporcional a la altura del frame (≥30%) para estimación de ángulo sub-décima-de-grado estable.

**Multi-peak matching con desambiguación**
- R4. Detectar top-K picos locales del mapa de correlación NCC (K=3-5), no solo el máximo global.
- R5. Rankear candidatos por score combinado: `NCC × proximidad a predicción de movimiento × dominancia del pico` (cuán solo está respecto a picos a distancia ≈ perf-spacing).
- R6. Si el pico #1 y el pico #2 tienen scores similares y están separados por ~perf-spacing → flag ambigüedad; usar predicción de movimiento y marcar frame para debug output.

**Tracking de movimiento**
- R7. Mantener un predictor de posición frame-a-frame (delta-based o Kalman simple) que predice la posición esperada a partir de matches previos exitosos.
- R8. Ventana de búsqueda y tolerancia de salto dinámicas: adaptarse al régimen observado de movimiento inter-frame en lugar de usar valores hardcoded (`search_radius=220`, `max_jump=180`).
- R9. Si la selección del peak tiene confianza baja (ambigüedad o NCC debajo del threshold), **no actualizar** el estado del predictor; reutilizar la predicción previa para evitar contaminación.

**Debug / observabilidad**
- R10. Cuando se flag un frame como ambiguo o falla la detección, guardar una imagen de debug mostrando los top-K candidatos anotados en el frame original.
- R11. El reporte final (`stabilization_report.txt`) incluye conteo de frames ambiguos y de frames cuyos matches fueron rechazados por motion-prior.

## Success Criteria

- **Cero saltos catastróficos** (desplazamientos >½ perf-spacing) en el batch `EXPORT TEST FRAMES/` (3500-3800 frames de Diego).
- **Deriva rotacional significativamente reducida** entre frame 1 y frame 14 del batch de test relativo al output actual (`EXPORT TEST - ESTABILIZADO (CON ERRORES)`): perfs visualmente alineadas verticalmente a simple vista.
- Todos los tests existentes en `tests/test_detection.py` siguen pasando, o se actualizan explícitamente con rationale.
- Performance: no más de 2× el tiempo actual por frame (top-K peaks es O(1) extra sobre el mismo mapa de correlación).

## Scope Boundaries

- **Un solo click del usuario.** No cambiar la UX a dos anchors (opción C descartada por fricción).
- **No phase correlation ni registration global** (opción D deferida — mayor riesgo, mayor cambio).
- **No film-edge Hough detection como referencia primaria** (opción E deferida — puede agregarse como validación secundaria en iteración futura).
- **No cambios de UI visible.** El usuario sigue clickeando un punto sobre el preview del primer frame.
- **No cambiar el output format ni el reporte más allá de agregar métricas de ambigüedad.**

## Key Decisions

- **A + B combinados** (template con contexto + multi-peak con disambiguación) en vez de solo uno de los dos: cada uno ataca una dimensión distinta del fallo — A reduce la ambigüedad intrínseca del feature; B agrega una capa de validación geométrica sobre los matches.
  - *Rationale:* el cliente confirmó que el régimen de movimiento inter-frame puede exceder el espaciado entre perfs (caso 3), por lo que la predicción por sí sola no desambigua; necesitamos un template inherentemente no-periódico también.
- **Auto-scaling del template a la resolución del scan.** Hallazgo directo del análisis de outputs: templates hardcoded de 120×120 son inadecuados a 4056×3040.
  - *Rationale:* el cliente puede scanear en múltiples resoluciones; parámetros fijos fallan en ambas direcciones (demasiado grandes en low-res, demasiado chicos en high-res).
- **Rotation template con brazo de palanca amplio.** Root cause del drift rotacional observado.
  - *Rationale:* ECC EUCLIDEAN sobre un patch vertical corto estima ángulo con mucho ruido; alargar el patch verticalmente reduce el error cuadráticamente.

## Dependencies / Assumptions

- OpenCV ya está disponible (`cv2.matchTemplate`, `cv2.findTransformECC`).
- Scan contiene al menos 1 perforación visible y parte del borde negro del film alrededor (confirmado para Regular 8mm del cliente; asumido para 16mm y Super 8 sin validar).
- Asumimos que el tamaño de la perforación es detectable desde el primer frame vía umbralización simple (regiones claras rodeadas de film opaco).

## Outstanding Questions

### Resolve Before Planning

(ninguna — el cliente validó caso 3 y confirmó opción 1 "cero fricción UX")

### Deferred to Planning

- [Affects R2][Technical] ¿Detectamos el tamaño de la perforación via umbral + blob detection, o derivamos el tamaño del template a partir del ancho total del frame + heuristic (ej. `template_h ≈ frame_h / 5`)?
- [Affects R4-R6][Needs research] Implementación concreta de "top-K picos locales" en el mapa NCC: `cv2.minMaxLoc` + mask iterativo, o peak-finding vía maximum_filter (scipy)?
- [Affects R7][Technical] Kalman filter vs. simple exponential smoothing del delta — cuál agrega valor real dado que la predicción solo desambigua, no reemplaza al NCC.
- [Affects R8][Needs research] Cómo estimar on-the-fly el régimen de jitter (primeras N frames) para setear `search_radius` dinámico.

## Next Steps

→ `/ce:plan` para planificación de implementación estructurada.
