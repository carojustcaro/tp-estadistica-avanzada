# BITÁCORA DE INGENIERÍA — Actividad física y control glucémico en adultos de 50+ (NHANES 2017–2020)

> Cuaderno de laboratorio y registro de decisiones. No es un resumen del notebook.
> Modalidad individual: los cuatro roles Scrum (Project Lead, Backend & ML/Causal, Frontend, QA) los ejerce una sola persona; cada entrada indica con qué rol se tomó la decisión.

---

## Entrada 1 — Marco Estratégico e Hipótesis *(borrador, Sprint 0)*

### 1.1 Problema
La prediabetes es silenciosa: la mayoría de quienes la tienen no lo sabe. La actividad física es una de las pocas palancas modificables y baratas. La pregunta para una política de salud preventiva es si promover la actividad física en adultos mayores **cambia** su control glucémico, o si solo acompaña a personas que, por otras razones (ingreso, educación, edad, salud previa), ya tienen mejor glucemia.

### 1.2 Preguntas fundacionales
- **Predictiva (P(Y | X))**: ¿quién tiene más riesgo de prediabetes o diabetes no diagnosticada (HbA1c ≥ 5,7%)?
- **Causal (P(Y | do(T)))**: en adultos de 50+ sin diagnóstico de diabetes, ¿cuánto reduce la HbA1c cumplir la recomendación de ≥ 150 min/semana de actividad moderada a vigorosa?

### 1.3 Contrato de datos

| Rol | Variable | Fuente |
|---|---|---|
| Y | `hba1c` (%) — continua; `prediabetes_plus` (≥ 5,7) para el torneo | P_GHB |
| T | `activo` (MVPA ≥ 150 min/sem, vigorosa × 2); `mvpa_min` (continua, dosis-respuesta) | P_PAQ |
| Z | edad, sexo, etnia, educación, PIR, estado civil, nacido en EE.UU., tabaquismo, alcohol, seguro, ECV previa, artritis, cáncer | P_DEMO, P_SMQ, P_ALQ, P_HIQ, P_MCQ |
| M | IMC, cintura, peso (no se ajustan en el efecto total) | P_BMX |
| C | `test_glucosa_3a`, `dx_prediabetes` (no se condiciona) | P_DIQ |

### 1.4 Selección fundamentada del dataset
NHANES es una encuesta nacional con examen físico y laboratorio, de acceso público (CDC). Cumple las fricciones que pide la consigna: faltantes no aleatorios (ingreso), colas pesadas (PCR, minutos de actividad), colinealidad estructural (peso, IMC, cintura) y confusión socioeconómica.

**Flujo de selección** (`python -m src.build_dataset`):

| Paso | N |
|---|---|
| Total P_DEMO | 15.560 |
| Edad ≥ 50 | 4.987 |
| Examinado en MEC | 4.593 |
| Sin diabetes diagnosticada | 3.470 |
| Sin insulina ni hipoglucemiantes | 3.388 |
| HbA1c disponible | **3.231** |

**Chequeo de viabilidad** (`python -m src.viability`):
- T: 1.801 activos vs. 1.405 inactivos (25 sin dato). Mediana MVPA 210 min/sem; 29,8% reporta 0 min.
- Y: media 5,71%, prediabetes o más 50,0% (clases balanceadas), diabetes no diagnosticada 5,2%.
- Diferencia ingenua: −0,051 puntos de HbA1c a favor de los activos (Welch p = 0,018, d = −0,085). El efecto es chico: el ajuste puede achicarlo o anularlo.
- Confusión: 13 de 29 confusores con |SMD| > 0,1 (sexo, edad, PIR, alcohol y educación encabezan la lista).
- Soporte común: propensity entre 0,18 y 0,87 en ambos grupos; 99,8% de los casos dentro de la región común. **La positividad no es un problema.**
- Fricciones: PIR falta en 14,2%; PCR con asimetría 11,6; VIF de cintura 8,0, peso 6,4 e IMC 5,7.

### 1.5 Hipótesis de trabajo
- H1: la HbA1c media es menor en activos que en inactivos (Welch t).
- H2: la proporción de activos difiere según nivel educativo (χ² de independencia).
- H3 (ANOVA): la HbA1c media difiere entre grupos étnicos (6 grupos; Levene → Welch → Games-Howell).
- H causal: ATE de `activo` sobre `hba1c` < 0, con IC 95% que excluye el 0.

### 1.6 Pendientes detectados en el Sprint 0
- HbA1c mínima de 2,8%, fisiológicamente implausible (posible hemoglobinopatía o error): revisar en la Fase 2 con Cook y residuos estudentizados.
- HbA1c máxima de 14,3% en personas sin diagnóstico: caso real pero extremo; decidir entre regresión robusta y transformación.
- P_PFQ (limitación funcional) no se publicó en el ciclo 2017–2020. Se usan como proxy de salud previa la artritis y la ECV previa.

---

## Entrada 2 — Matriz de Decisiones Estadísticas y Supuestos
*(pendiente: Fases 1 y 2)*

## Entrada 3 — Autopsia de Experimentos Fallidos
*(pendiente: al menos 2 experimentos)*

## Entrada 4 — Formalización del Debate Causal
*(pendiente: justificación arco por arco del DAG, latentes y amenazas a la validez)*

## Entrada 5 — Trazabilidad y Uso Ético de Asistentes de IA


- **Sesión IA-01 · 2026-12-02** · Selección del enfoque, descarga de datos y construcción de la cohorte. Error detectado: el script de descarga intentó bajar P_PFQ, que no existe en este ciclo (el servidor responde 200 con una página HTML). Corrección: se valida que el archivo empiece con la cabecera `HEADER` de XPORT.

- **Sesión IA-02 · 2026-12-02** · Interpretación de valores extremos de HbA1c.
  - *Pedido:* explicar por qué la cohorte tiene una HbA1c de 2,8% y otra de 14,3%.
  - *Respuesta de la IA:* 2,8% equivale a una glucosa media estimada de ~34 mg/dL (eAG = 28,7 × HbA1c − 46,7), incompatible con una persona ambulatoria: probable artefacto (vida eritrocitaria acortada, variante de hemoglobina o error de laboratorio). 14,3% (~363 mg/dL) es diabetes grave no diagnosticada.
  - *Verificación propia:* conteo en la cohorte: 3 casos con HbA1c < 4% y 11 con ≥ 9%. El caso de 14,3% no tiene seguro de salud ni análisis de glucosa en los últimos 3 años, lo que es coherente con un caso real no diagnosticado.
  - *Corrección a la IA:* propuso registrar estos casos como "autopsia de datos" (Entrada 3); en realidad son decisiones de tratamiento de outliers y van en la Entrada 2. La Entrada 3 es para experimentos que fallaron.
  - *Decisión pendiente (Fase 2):* excluir HbA1c < 4% como error de medición con análisis de sensibilidad; conservar los valores altos y evaluarlos con distancia de Cook y errores robustos.

- **Sesión IA-03 · 2026-12-02** · Quality Gate (tests, ruff, GitHub Actions) y plantillas de PR e issue.
  - *Pedido:* armar la infraestructura de calidad del repositorio.
  - *Producido:* `pyproject.toml` (ruff + pytest), `requirements-dev.txt`, 14 tests en `tests/test_build_dataset.py` (6 unitarios sobre la recodificación de actividad física y 8 de contrato sobre la cohorte real: N = 3.231, edad ≥ 50, sin variables de diagnóstico como columnas, coherencia T ↔ minutos e Y ↔ target), workflow `quality-gate.yml` y plantillas de PR e issue.
  - *Verificación propia:* `ruff check .` sin errores y `pytest` con 14/14 en local antes del push.
  - *Problema de entorno:* `python -m venv` falló dentro de la carpeta del proyecto porque la ruta superaba el límite de longitud de Windows. Se creó el entorno en `C:\Users\Carolina\.venvs\tpi-nhanes`.
  - *Incidente:* tras abrir el PR #7, el check no aparecía (0 ejecuciones). **Hipótesis de la IA descartada:** sugirió que Actions estaba desactivado en el repo; revisé Settings → Actions y la configuración era correcta ("Allow all actions"). La causa real fue una caída de GitHub Actions informada en githubstatus.com. Las ejecuciones quedaron en cola y luego corrieron en verde.
  - *Mitigación:* se agregó `workflow_dispatch` al workflow para poder correrlo manualmente. El veredicto `[APROBADO]` del PR #7 cita la ejecución en verde sobre `d2c2fd7`.