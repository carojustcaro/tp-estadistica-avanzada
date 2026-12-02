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

### 2.1 Datos faltantes (Fase 1.1 · `src/missing.py` · rol: Backend & ML)

**Test de Little (MCAR):** χ² = 610,3, gl = 346, p ≈ 7 × 10⁻¹⁷ sobre 11 variables numéricas (43 patrones). Se rechaza MCAR. Con N = 3.231 el test detecta desvíos chicos y supone normalidad multivariada, por eso se transformaron PCR y minutos de actividad a logaritmo. El rechazo no dice qué explica el faltante: eso se documentó con regresiones logísticas del indicador de faltante.

| Variable | % | Evidencia | Mecanismo | Decisión |
|---|---|---|---|---|
| `pir` | 14,2 | Falta más con menor educación (OR 0,47–0,66) y en nacidos fuera de EE.UU. (OR 0,69). HbA1c igual (p = 0,19). | MAR + MNAR plausible | `IterativeImputer` + indicador `pir_faltante`. Sensibilidad: casos completos y ajuste δ. |
| `pas` / `pad` | 9,4 | Mujeres (OR 1,48), edad (OR 1,03/año), menor educación, inactivos (OR 0,73). | MAR | No es confusor. Mediana dentro del Pipeline (PCA, torneo). |
| `alcohol` | 5,6 | Etnia, educación y edad (LR p ≈ 5 × 10⁻²²). | MAR | Categoría "No informado". |
| `pcr`, `hdl`, `col_total` | 2,5–3,3 | Faltan en bloque (muestra no procesada). | MCAR plausible | Mediana dentro del Pipeline. |
| `imc`, `cintura`, `peso` | 1,4–5,3 | Medición no realizable. | MAR | Mediadores: fuera del ajuste causal. Imputación iterativa para PCA y torneo. |
| `activo` y confusores < 1% | ≤ 0,8 | — | — | Exclusión (casos completos). |

**Por qué no imputar con la media sobre toda la base:** subestima la varianza, rompe las correlaciones con los predictores del faltante (que es justamente lo que define MAR) y, si se ajusta antes de la partición, filtra información de Test a Train. Toda imputación se ajusta solo en Train dentro de un `Pipeline`.

**Por qué el indicador `pir_faltante`:** si el ingreso es MNAR, el hecho de no responder contiene información sobre el ingreso. El indicador deja que el modelo la use en vez de asumir que la imputación la recupera completa.

### 2.2 Valores extremos de HbA1c (pendiente de cerrar en Fase 2)
- HbA1c < 4% (3 casos; mínimo 2,8%, ~34 mg/dL de glucosa media estimada): fisiológicamente implausible → candidato a exclusión como error de medición, con análisis de sensibilidad.
- HbA1c ≥ 9% (11 casos; máximo 14,3%): casos reales de diabetes no diagnosticada → se conservan; se evalúan con distancia de Cook y errores robustos (HC3) o regresión de Huber.

## Entrada 3 — Autopsia de Experimentos Fallidos
*(pendiente: al menos 2 experimentos)*

## Entrada 4 — Formalización del Debate Causal
*(pendiente: justificación arco por arco del DAG, latentes y amenazas a la validez)*

## Entrada 5 — Trazabilidad y Uso Ético de Asistentes de IA


- **Sesión IA-01 · 2026-12-02** · Selección del enfoque, descarga de datos y construcción de la cohorte. Error detectado: el script de descarga intentó bajar P_PFQ, que no existe en este ciclo (el servidor responde 200 con una página HTML). Corrección: se valida que el archivo empiece con la cabecera `HEADER` de XPORT.

- **2026-12-02** · Revisé los extremos de HbA1c en la cohorte: hay 3 valores por debajo de 4% y 11 de 9% o más. El de 14,3% corresponde a una persona sin seguro y sin análisis en 3 años. No se cambió ningún archivo, y el proyecto todavía no está en git ni en GitHub.
