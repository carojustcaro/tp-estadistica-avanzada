# BITÁCORA DE INGENIERÍA — Actividad física y control glucémico en adultos de 50+ (NHANES 2017–2020)

> Cuaderno de laboratorio y registro de decisiones. No es un resumen del notebook.
> Modalidad individual: los cuatro roles Scrum los ejerce una sola persona. Cada entrada indica con qué rol se tomó la decisión y cierra con la firma del rol responsable y la revisión de QA.

| Rol | Responsable | Alcance |
|---|---|---|
| Project Lead & Scrum Master | Carolina Uesato | Issues y milestones por fase, contrato de datos, merges a `main` |
| Backend & ML / Causal Engineer | Carolina Uesato | `src/`, notebook maestro, modelos y estimación causal |
| Frontend & UX/UI Engineer | Carolina Uesato | Web app en Streamlit (`app/`) y su deploy |
| QA & Validation Engineer | Carolina Uesato | Quality Gate (ruff + pytest), pruebas anti-fuga, veredicto de cada PR |

---

## Entrada 1 — Marco Estratégico e Hipótesis *(Sprint 0)*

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
| HbA1c disponible | 3.231 |
| HbA1c plausible (≥ 4%) — agregado en Fase 1, ver Entrada 2.2 | **3.228** |

*(El chequeo de viabilidad de abajo se corrió en el Sprint 0 sobre N = 3.231, antes de la regla de plausibilidad.)*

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

**Resolución de los pendientes:** HbA1c &lt; 4% excluida como error de medición (Entrada 2.2); HbA1c alta conservada y evaluada con Cook, HC3 y Huber (Entrada 2.6); P_PFQ reemplazado por artritis y ECV previa en Z (Entrada 4.2).

> ✍️ **Firma:** Carolina Uesato · Project Lead & Scrum Master · **Revisión QA:** aprobada · 2026-12-06

---

## Entrada 2 — Matriz de Decisiones Estadísticas y Supuestos

### 2.1 Datos faltantes (Fase 1.1 · `src/missing.py` · rol: Backend & ML)

**Test de Little (MCAR):** χ² = 589,7, gl = 338, p ≈ 6 × 10⁻¹⁶ sobre 11 variables numéricas (42 patrones; N = 3.228). Se rechaza MCAR. Con N = 3.228 el test detecta desvíos chicos y supone normalidad multivariada, por eso se transformaron PCR y minutos de actividad a logaritmo. El rechazo no dice qué explica el faltante: eso se documentó con regresiones logísticas del indicador de faltante.

| Variable | % | Evidencia | Mecanismo | Decisión |
|---|---|---|---|---|
| `pir` | 14,2 | Falta más con menor educación (OR 0,47–0,66) y en nacidos fuera de EE.UU. (OR 0,69). HbA1c igual (p = 0,16). | MAR + MNAR plausible | `IterativeImputer` + indicador `pir_faltante`. Sensibilidad: casos completos y ajuste δ. |
| `pas` / `pad` | 9,4 | Mujeres (OR 1,49), edad (OR 1,03/año), menor educación, inactivos (OR 0,74). | MAR | No es confusor. Mediana dentro del Pipeline (PCA, torneo). |
| `alcohol` | 5,6 | Etnia, educación y edad (LR p ≈ 5 × 10⁻²²). | MAR | Categoría "No informado". |
| `pcr`, `hdl`, `col_total` | 2,5–3,3 | Faltan en bloque (muestra no procesada). | MCAR plausible | Mediana dentro del Pipeline. |
| `imc`, `cintura`, `peso` | 1,4–5,3 | Medición no realizable. | MAR | Mediadores: fuera del ajuste causal. Imputación iterativa para PCA y torneo. |
| `activo` y confusores < 1% | ≤ 0,8 | — | — | Exclusión (casos completos). |

**Por qué no imputar con la media sobre toda la base:** subestima la varianza, rompe las correlaciones con los predictores del faltante (que es justamente lo que define MAR) y, si se ajusta antes de la partición, filtra información de Test a Train. Toda imputación se ajusta solo en Train dentro de un `Pipeline`.

**Por qué el indicador `pir_faltante`:** si el ingreso es MNAR, el hecho de no responder contiene información sobre el ingreso. El indicador deja que el modelo la use en vez de asumir que la imputación la recupera completa.

### 2.2 Valores extremos de HbA1c
- **Decisión (Fase 1, issue #3):** HbA1c < 4% (3 casos: 2,8%, 3,8% y 3,9%) se excluye como error de medición. 4% equivale a ~68 mg/dL de glucosa media estimada (eAG = 28,7 × HbA1c − 46,7); por debajo, la glucemia sostenida durante 3 meses es incompatible con una persona ambulatoria sin tratamiento. Causas probables: hemoglobinopatía, vida eritrocitaria acortada (hemólisis, sangrado, transfusión) o error de laboratorio. La regla se fijó por criterio fisiológico, **antes** de mirar su efecto sobre los resultados. Implementación: `cohort(hba1c_min=4.0)`; con `hba1c_min=None` se reconstruye la cohorte de 3.231 para el análisis de sensibilidad. N final: 3.228.
- HbA1c ≥ 9% (11 casos; máximo 14,3%): casos reales de diabetes no diagnosticada → se conservan; se evalúan con distancia de Cook y errores robustos (HC3) o regresión de Huber.

### 2.3 Contrastes de hipótesis (Fase 1.2 · `src/inference.py` · rol: Backend & ML)
α = 0,05 fijado a priori; Bonferroni α/2 = 0,025 informado como control por familia.

| Contraste | Supuesto revisado | Resultado del supuesto | Remediación | Resultado |
|---|---|---|---|---|
| **H1** HbA1c activos vs. inactivos | Normalidad | Asimetría ≈ 4,8, curtosis en exceso 46–56 (cola derecha de diabetes no diagnosticada). No se usó Shapiro-Wilk: con n > 1.400 rechaza ante cualquier desvío. | TCL para la media (n grande) + **Mann-Whitney U** como chequeo robusto. | Welch t = −2,54 (gl 2.657), p = 0,011; diferencia −0,055 [−0,097; −0,013]; d = −0,09. Mann-Whitney p = 0,015. |
| | Homocedasticidad | Levene (Brown-Forsythe) W = 10,2, p = 0,0014: DE 0,53 vs. 0,66. | **Welch** en lugar de Student. | |
| **H2** actividad × educación | Esperadas ≥ 5 | Mínima 122,9. | — | χ² = 63,9 (gl 4), p ≈ 4 × 10⁻¹³; V de Cramér = 0,14. Activos: 41% (< 9º grado) a 65% (universitario). |

**Lectura:** H1 es estadísticamente significativa pero el efecto es muy chico (d ≈ −0,09, casi igual al d mínimo detectable con potencia 80%, 0,10). H2 muestra que la educación se asocia con la actividad: junto con su asociación con la HbA1c, la califica como **confusor** para la Fase 4.

### 2.4 ANOVA de un factor: HbA1c por etnia (Fase 1.3 · `one_way_anova`, `games_howell`)

| Supuesto | Diagnóstico | Remediación |
|---|---|---|
| Normalidad por grupo | Asimetría > 4 en 4 de 6 grupos; solo "Negro no hispano" (1,7) y "Otra/multirracial" (0,6) moderados. | TCL (n ≥ 112 por grupo) + **Kruskal-Wallis** como prueba basada en rangos. |
| Homocedasticidad | Levene (B-F) W = 6,97, p ≈ 2 × 10⁻⁶; DE de 0,38 a 0,89. | **ANOVA de Welch** como prueba principal; el clásico queda de referencia. |
| Comparaciones múltiples | 15 pares → 54% de chance de al menos un falso positivo sin corregir. | **Games-Howell** (no Tukey, que asume varianzas iguales; no Bonferroni, demasiado conservador con 15 pares). |

**Resultados:** Welch F = 17,1 (gl 5; 673), p ≈ 7 × 10⁻¹⁶; Kruskal-Wallis H = 123,9, p ≈ 5 × 10⁻²⁵; ω² = 0,020 (efecto pequeño). Games-Howell: 5 de 15 pares significativos; "Blanco no hispano" (5,61%) es el grupo más bajo y difiere de "Asiático", "Negro no hispano" y "Otro hispano".

**Decisión:** la etnia entra al conjunto de ajuste de la Fase 4. Limitación anotada para la Entrada 4: la HbA1c puede diferir entre grupos étnicos con igual glucemia, así que parte de la diferencia puede ser de medición.

**Por qué Brown-Forsythe y no el Levene clásico:** el Levene con la media es sensible a colas pesadas y rechazaría por la cola, no por diferencias de dispersión. Centrar en la mediana lo hace robusto.

### 2.5 Partición y preprocesamiento (Fase 2.0 · `src/preprocessing.py` · rol: Backend & ML / QA)
- Muestra analítica: 3.174 (se excluyen 54 casos sin T o con faltantes en confusores de < 1%). Excluir no ajusta nada, así que se hace antes de partir.
- **Partición única** 80/20 estratificada por `prediabetes_plus`, `random_state = 42`: Train 2.539, Test 635, prevalencia 0,499 en ambas.
- Toda imputación, escalado y PCA se ajusta en Train dentro de un `Pipeline`/`ColumnTransformer`. **Tests de QA anti-fuga:** la matriz de Train es idéntica se pase o no Test al preprocesamiento, y las componentes del PCA no cambian aunque Test se altere ×100.

### 2.6 Gauss-Markov, influencia y VIF (Fase 2.1–2.4 · `src/regression.py`)
Modelo de referencia (Train): HbA1c ~ activo + Z. R² = 0,052, R²aj = 0,042, F significativo.

| Supuesto | Resultado | Remediación |
|---|---|---|
| Homocedasticidad | Breusch-Pagan p = 0,015; White (forma especial) p < 10⁻⁴. Dispersión creciente en ajustados altos. | **Errores robustos HC3.** |
| Normalidad de residuos | JB enorme; asimetría 5,3, curtosis 59 (cola de diabetes no diagnosticada). | Inferencia asintótica (n = 2.539). log(Y) baja la asimetría a 2,6 pero no la elimina y se pierde la escala clínica: **se descarta**. |
| Independencia | DW = 1,94. Datos transversales, orden de filas arbitrario. | No aplica; se reporta por completitud. |
| Influencia | 25 outliers \|r\| > 3, 33 leverage alto, 65 Cook > 4/n, **0 Cook > 0,5** (máx. 0,08). | **Se conservan** (casos reales). Sensibilidad: coeficiente de `activo` en 5 especificaciones (MCO, HC3, Huber, sin Cook > 4/n, log): siempre ≈ 0 y p > 0,5. |
| Multicolinealidad | Confusores: VIF máx. 2,6. Con antropometría: peso 11,1, IMC 9,4 (r = 0,84–0,88). | **Se conserva solo la cintura** (VIF 1,2; R²aj 0,072 → 0,070). Alternativa: Ridge en la Fase 3. |

**Hallazgo central:** el coeficiente ajustado de `activo` es −0,008 (IC 95% [−0,057; 0,040], p = 0,73), frente a −0,055 crudo en H1. La asociación cruda se explica casi entera por los confusores. Insumo directo para el debate de la Fase 4.

### 2.7 PCA (Fase 2.5)
12 marcadores (antropometría, presión, lípidos, log PCR, log actividad, sueño, sedentarismo, edad). Mediana + estandarización + PCA ajustados solo en Train.
- Kaiser: 5 componentes (λ5 = 1,001, límite), 69% de varianza. Codo: después de PC1 (λ = 3,15 → 1,63). Los criterios difieren porque, fuera de la adiposidad, las variables están poco correlacionadas.
- **Decisión:** 2 componentes para interpretación y para el módulo de diagnóstico de la app (40%); 5 si se usan como features.
- PC1 "adiposidad e inflamación" (26%: peso, cintura, IMC ≈ 0,92; PCR +0,49; HDL −0,44). PC2 "presión arterial" (14%: PAD 0,86, PAS 0,76). PC3 "envejecimiento y sedentarismo" (12%: edad 0,71; actividad −0,57).
- Estabilidad: la varianza de PC1–PC3 en Test (3,15 / 1,54 / 1,57) es similar a la de Train (3,15 / 1,63 / 1,40).

### 2.8 Torneo predictivo (Fase 3 · `src/models.py` · rol: Backend & ML)
Target `prediabetes_plus` (HbA1c ≥ 5,7%, 49,9%). 25 features. StratifiedKFold(5) en Train, métrica AUC-ROC; Test evaluado una sola vez.

| Modelo | Hiperparámetros elegidos | AUC CV | AUC Train | AUC Test | F1 Test | Brier | ECE |
|---|---|---|---|---|---|---|---|
| **Logística (Lasso)** | C = 0,1, l1_ratio = 1 | **0,692** | 0,708 | **0,656** | **0,625** | **0,232** | 0,040 |
| Random Forest | 500 árboles, max_depth 6, min_leaf 20, log2 | 0,686 (OOB 0,685) | 0,785 | 0,644 | 0,602 | 0,235 | **0,034** |
| Naive Bayes | var_smoothing 0,1 | 0,674 | 0,691 | 0,642 | 0,595 | 0,249 | 0,102 |
| CART podado | ccp_alpha 0,0023 (12 hojas) | 0,620 | 0,689 | 0,630 | 0,588 | 0,241 | 0,061 |
| CART sin podar | — (548 hojas) | — | 1,000 | 0,524 | 0,530 | 0,476 | 0,476 |

**Decisiones:**
- **Modelo para la app: logística Lasso.** Mejor discriminación y F1, bien calibrada (no requiere recalibración) e interpretable con odds ratios. Se guarda en `artifacts/modelo_predictivo.joblib`.
- **Odds ratios** desde una logística sin penalizar sobre el mismo diseño: la penalización sesga los coeficientes y no da errores estándar válidos.
- **Importancia:** se reporta la de permutación en Test. La MDI sobrevalora continuas de alta cardinalidad: cintura (1º → 6º), log PCR (3º → 13º), colesterol total (7º → 24º); etnia sube (4º → 1º).
- **`activo`:** Lasso lo lleva a cero y queda 20º por permutación. No tiene valor predictivo una vez conocidas las demás variables. Pasa a la Fase 4 como pregunta causal.
- **Desempeño modesto (AUC ≈ 0,66):** se acepta y se reporta. Sin glucemia ni antecedentes familiares, la prediabetes es difícil de anticipar con estas variables.

> ✍️ **Firma:** Carolina Uesato · Backend & ML Engineer · **Revisión QA:** aprobada · 2026-12-06

## Entrada 3 — Autopsia de Experimentos Fallidos

### Experimento fallido #1 — Árbol CART sin restricciones (Fase 3.3)
- **Qué se hizo:** `DecisionTreeClassifier` sin límite de profundidad ni de hojas.
- **Qué pasó:** 548 hojas, profundidad 23. AUC Train = 1,000 y AUC Test = 0,524, apenas mejor que el azar. Brier 0,476 y ECE 0,476: predice probabilidades 0 o 1 que casi siempre son falsas.
- **Por qué:** cada hoja termina con 1 a 5 casos; el árbol memorizó el ruido de Train. Con una señal débil (AUC ≈ 0,69 en el mejor caso), casi toda la estructura que encuentra es ruido.
- **Corrección:** poda por costo-complejidad con α elegido por CV (α = 0,0023, 12 hojas, AUC Test 0,630).
- **Lección:** el AUC de entrenamiento no dice nada sobre la generalización; la comparación Train/Test (o la CV) es obligatoria.

### Experimento fallido #2 — Fuga de datos por variables consecuencia del resultado (Fase 3.8)
- **Qué se hizo:** se agregaron `dx_prediabetes` ("¿un médico le dijo que tiene prediabetes?") y `test_glucosa_3a` ("¿le midieron la glucosa en los últimos 3 años?") a la logística.
- **Qué pasó:** el AUC subió de 0,692 a 0,712 en CV y de 0,656 a 0,672 en Test. Una mejora "gratis" que resultó sospechosa.
- **Por qué es fuga:** el diagnóstico de prediabetes existe porque una medición previa de glucosa fue alta: es un registro anterior del propio resultado. Y el caso de uso (tamizaje de personas sin diagnóstico) no dispone de esa información. En el DAG, además, son colisionadores (los afectan la conducta de cuidado y la glucemia).
- **Corrección:** se excluyen de `FEATURES` y un test (`test_features_sin_fuga_ni_redundancia`) impide que vuelvan a entrar.
- **Lección:** una variable que mejora el modelo puede estar midiendo el resultado. Antes de agregar una feature hay que preguntar cuándo se genera respecto de Y.

### Experimento fallido #3 — Naive Bayes: ordena bien, pero sus probabilidades no sirven (Fase 3.6)
- **Qué pasó:** AUC Test 0,642 (cerca de la logística), pero ECE 0,102, más del doble que la logística (0,040) y el RF (0,034). Predice probabilidades extremas (0,08 o 0,88) donde la frecuencia real es 0,23 y 0,63.
- **Por qué:** supone independencia condicional entre features que están correlacionadas (PAS–PAD r = 0,59; cintura–PCR r = 0,35; cintura–HDL r = −0,32). Multiplica evidencia redundante y exagera la confianza.
- **Decisión:** no se usa para la app, que muestra probabilidades. Si se quisiera usar, habría que recalibrarlo (isotónica) o eliminar las variables redundantes.

### Experimento fallido #4 — Test con separación perfecta (Fase 1.1, QA)
- **Qué pasó:** el test de `missingness_model` falló con OR = ∞: el faltante simulado se generaba con un umbral determinista (`falta si a > 0,5`), lo que separa perfectamente las clases y la logística no converge.
- **Corrección:** se simuló un mecanismo MAR probabilístico, P(falta) = logística(1,5·a).
- **Lección:** los datos sintéticos de un test tienen que respetar los supuestos del método que se está probando.

### Experimento fallido #5 — "Funciona en mi máquina": el lint fallaba solo en GitHub (Fase 5, QA)
- **Qué pasó:** el PR #29 (app) tenía el Quality Gate en rojo, aunque `ruff` y `pytest` pasaban en local. El paso que fallaba era el lint, no los tests.
- **Por qué:** ruff clasifica los imports como propios o de terceros según las carpetas que encuentra. En local existe `data/` (los `.xpt` descargados), así que el módulo `app/data.py` se trataba como propio; en GitHub esa carpeta no existe al momento del lint, `data` pasaba a "terceros" y ruff exigía otro orden de imports.
- **Corrección:** `known-first-party = ["src", "data", "ui"]` en `pyproject.toml`. Se verificó moviendo temporalmente `data/` para reproducir el entorno de CI: el lint pasa en ambos casos.
- **Lección:** el entorno de integración continua no es una copia de la máquina local. Las herramientas que infieren configuración del sistema de archivos tienen que configurarse de forma explícita.

> ✍️ **Firma:** Carolina Uesato · QA & Validation Engineer, con Backend & ML · **Revisión Project Lead:** aprobada · 2026-12-06

## Entrada 4 — Formalización del Debate Causal

*Rol: Backend & ML / Causal. Código: `src/causal.py`; notebook, Fase 4.*

### 4.1 Pregunta y estimando
En adultos de 50+ sin diabetes diagnosticada, ¿cuánto cambia la HbA1c si una persona pasa a cumplir ≥ 150 min/semana de actividad moderada a vigorosa? Estimando: ATE = E[Y | do(T=1)] − E[Y | do(T=0)], en puntos de HbA1c. Muestra analítica completa (N = 3.174): no hay evaluación predictiva que proteger.

### 4.2 Justificación arco por arco del DAG

| Arco | Justificación | Evidencia en los datos |
|---|---|---|
| Edad → T, Edad → Y | La actividad cae con la edad; la HbA1c sube con la edad (glicación acumulada, menor masa muscular). | SMD = 0,27 entre activos e inactivos; OR 1,24 por DE en la Fase 3. |
| Sexo → T, Sexo → Y | Los hombres reportan más actividad (sobre todo laboral); hay diferencias hormonales en el metabolismo de la glucosa. | SMD = 0,29 (el confusor más desbalanceado). |
| Etnia → T, Etnia → Y | Patrones culturales y de empleo; diferencias de prevalencia de diabetes y de lectura de la HbA1c. | ANOVA de Welch, p ≈ 10⁻¹⁵ (Fase 1.3). |
| Educación → T, Educación → Y | La educación aumenta la actividad recreativa y el acceso a información de salud. | χ² actividad × educación, p ≈ 10⁻¹³ (Fase 1.2). |
| Ingreso (PIR) → T, PIR → Y | Tiempo libre, acceso a espacios y alimentación de mejor calidad. | SMD = 0,23. |
| Tabaco y alcohol → T, → Y | Hábitos que agrupan estilos de vida; el tabaco aumenta la resistencia a la insulina. | Alcohol: SMD 0,19–0,21; OR 0,48 (frecuente) en la Fase 3. |
| Salud previa (ECV, artritis, cáncer) → T, → Y | La enfermedad limita la actividad y comparte factores de riesgo metabólico. | Artritis y ECV, más frecuentes en inactivos. |
| Acceso y origen (seguro, nacido en EE.UU., estado civil) → T, → Y | Determinantes sociales de la conducta y del control de la salud. | Nacido en EE.UU.: coeficiente −0,12 en el MCO de la Fase 2. |
| **T → Y** | Efecto directo: la contracción muscular aumenta la captación de glucosa independiente de la insulina. | Es lo que se estima. |
| **T → M (cintura) → Y** | La actividad reduce la grasa visceral; la adiposidad central causa resistencia a la insulina. | Activos: −2,3 cm de cintura; cada cm, +0,007 de HbA1c. |
| **T → C ← Y** | El diagnóstico de prediabetes requiere una glucemia alta (Y → C) y contacto con el sistema de salud, mayor en personas que se cuidan (T → C). | En la Fase 3, C "mejoraba" la predicción (fuga). |
| U → T, U → Y (no observado) | Dieta crónica, genética y "conciencia de salud" influyen en la actividad y en la glucemia. NHANES no los mide de forma confiable (el recordatorio dietario de 24 h tiene mucho error). | No testeable: se evalúa con sensibilidad. |

**Arcos que se descartaron y por qué:**
- Y → T (causalidad inversa): se mitiga con el recorte de la cohorte, porque se excluyen los diagnosticados, que cambian la conducta *por* el diagnóstico. No se elimina: una hiperglucemia no diagnosticada puede dar cansancio y reducir la actividad. Es una amenaza (ver 4.4).
- Cintura → T: la obesidad también reduce la actividad. Si existiera, la cintura sería además confusor (M ↔ T). Se eligió la dirección T → M porque en la cohorte la adiposidad es mayormente consecuencia de hábitos de largo plazo; es un supuesto discutible y queda registrado.

### 4.3 Identificación (criterio backdoor)
- Con U en el grafo, DoWhy devuelve **ningún conjunto backdoor válido**: el efecto no es identificable sin supuestos adicionales.
- Bajo el supuesto de "no confusión no medida" (grafo sin U), DoWhy identifica como conjunto backdoor exactamente los 26 regresores de Z, sin el mediador ni el colisionador (verificado en el notebook y en `test_backdoor_elige_z_sin_mediador_ni_colisionador`).
- Positividad: propensity score entre ≈ 0,15 y ≈ 0,9 en ambos grupos, con superposición completa. No se recorta la muestra.

### 4.4 Amenazas a la validez interna

| Amenaza | Dirección probable del sesgo | Cómo se abordó |
|---|---|---|
| Confusión no medida (dieta, genética, conciencia de salud) | Hace parecer beneficiosa la actividad (los activos comen mejor). El efecto real sería **todavía más cercano a 0**. | Sensibilidad con U simulado: el ATE queda entre −0,016 y +0,05 en todos los escenarios. |
| Causalidad inversa (hiperglucemia no diagnosticada → cansancio → menos actividad) | Hace parecer beneficiosa la actividad. | Exclusión de diagnosticados; diseño transversal → no se puede eliminar. Limitación declarada. |
| Error de medición en T (actividad autorreportada, sobrerreporte) | Atenúa el efecto hacia 0. | Se reporta. La dosis-respuesta con horas tampoco muestra pendiente. |
| Consistencia de T (actividad laboral vs. recreativa: "paradoja de la actividad física") | Ambigua: la actividad laboral intensa se asocia con nivel socioeconómico bajo. | Sensibilidad con T = solo actividad recreativa: ATE ≈ 0,001. |
| Medición de Y (la HbA1c lee distinto según etnia y anemia) | Ruido diferencial por etnia; la etnia está en Z. | Exclusión de HbA1c < 4%; etnia en el ajuste. |
| Pesos muestrales no usados en el principal | Afecta la validez externa más que la interna. | Sensibilidad con WLS: ATE −0,047 (p = 0,15), el más grande pero no significativo. |

### 4.5 Resultados

| Estimador | ATE | IC 95% |
|---|---|---|
| Ingenuo (Y ~ T, HC3) | −0,053 | [−0,095; −0,010] |
| Regresión backdoor (DoWhy, HC3) | −0,011 | [−0,055; 0,032] |
| IPW (DoWhy; IC bootstrap 500) | −0,010 | [−0,054; 0,031] |
| LinearDML (RF como modelos de ruido) | −0,020 | [−0,063; 0,024] |
| CausalForestDML | −0,019 | [−0,152; 0,114] |

- **Sesgo de confusión:** −0,053 − (−0,011) ≈ −0,042. Cerca del 80% de la diferencia cruda es confusión.
- **Trampas (mismos 2.887 casos):** Z → −0,013; Z + mediador → +0,002 (se pierde el efecto indirecto ≈ −0,016 vía cintura); Z + colisionador → −0,016 (sesgo de Berkson).
- **Refutaciones (100 simulaciones):** causa común aleatoria −0,011 (p = 0,92) · placebo −0,002 (p = 0,88) · submuestra 80% −0,011 (p = 1,00). Las tres se aprueban.
- **CATE:** sin heterogeneidad significativa. Pendiente en edad +0,004/año (p ≈ 0,08): efecto algo más favorable entre los 50 y 65 años (≈ −0,08 a los 50; se anula cerca de los 70). Solo ≈ 3% de los CATE individuales excluye el 0 (el azar daría 5%).
- **Dosis-respuesta (actividad recreativa, horas/semana):** −0,002 por hora; 5 h vs. 0: −0,01 [−0,04; +0,02].

**Conclusión causal:** no hay evidencia de que cumplir la recomendación de actividad física reduzca la HbA1c en esta población. Si el efecto existe, es menor a ≈ 0,05 puntos. La asociación cruda era mayormente confusión. Esto no contradice los ensayos de estilo de vida, que combinan dieta, ejercicio y pérdida de peso en personas con prediabetes diagnosticada.

> ✍️ **Firma:** Carolina Uesato · Backend & ML / Causal Engineer · **Revisión QA:** aprobada · 2026-12-06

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
- **Sesión IA-04 · 2026-12-02** · Fase 1.1: auditoría de datos faltantes.
  - *Pedido:* "seguí con lo que falte": clasificar los mecanismos de faltantes y justificar la imputación.
  - *Producido:* `src/missing.py` (test de Little implementado con estimación EM de μ y Σ, logit del indicador de faltante, comparación de Y entre faltantes y observados), `tests/test_missing.py` y la sección 1.1 del notebook.
  - *Error detectado:* uno de los tests escritos por la IA falló con OR = ∞. Simulaba el faltante con un umbral determinista, lo que separa perfectamente las clases y la logística no converge (registrado como experimento fallido #4).
  - *Prueba determinística:* tests con mecanismo conocido: Little no rechaza bajo MCAR simulado y sí rechaza bajo MAR; EM sin faltantes reproduce la media y la covarianza muestrales.

- **Sesión IA-05 · 2026-12-02** · Fase 1.2: regla de plausibilidad de HbA1c y contrastes H1/H2.
  - *Producido:* parámetro `hba1c_min` en `cohort()` (N = 3.228), `src/inference.py` (Welch con IC, Levene Brown-Forsythe, Mann-Whitney, d de Cohen, efecto mínimo detectable, χ² con V de Cramér) y la sección 1.2.
  - *Error de la IA:* la plantilla de PR usaba "Cierra #N". GitHub solo reconoce palabras clave en inglés, así que el issue #1 no se cerró al mergear el PR #7. Corrección: plantilla con `Closes #N` y cierre manual del #1.
  - *Error de la IA:* al excluir los 3 casos con HbA1c < 4% cambiaron levemente las cifras de la Fase 1.1 (Little 610 → 590), que estaban escritas a mano en el notebook y la bitácora. Se detectó al re-ejecutar y se actualizaron. Lección: toda cifra escrita a mano debe verificarse contra la salida después de cambiar la cohorte.
  - *Prueba determinística:* Welch y χ² contrastados contra `scipy`; el IC 95% excluye el 0 si y solo si p < 0,05; tests de la regla (`min ≥ 4`, y la versión de sensibilidad conserva los 3 casos).

- **Sesión IA-06 · 2026-12-02** · Fase 1.3: ANOVA por etnia.
  - *Producido:* `one_way_anova` (Levene, F clásico con η²/ω², Welch, Kruskal-Wallis con ε²) y `games_howell`, implementado a mano porque statsmodels no lo trae.
  - *Prueba determinística:* con 2 grupos, Games-Howell debe reproducir el p-valor bilateral del t de Welch; el F y el H se contrastan contra `scipy`.
  - *Revisión visual:* en dos gráficos la etiqueta del promedio se superponía con barras o con el título; se corrigió tras revisar la imagen renderizada.

- **Sesión IA-07 · 2026-12-02** · Fase 2: partición, Gauss-Markov, influencia, VIF y PCA.
  - *Producido:* `src/preprocessing.py`, `src/regression.py`, `tests/test_fase2.py` y la Fase 2 del notebook.
  - *Error de la IA:* uno de los tests incluía una aserción vacía (`assert_allclose(..., atol=1e6)`, que pasa siempre). Se eliminó.
  - *Error de la IA:* los tests de partición leían `data/processed/`, que no existe en CI (no se versiona), así que se habrían salteado en GitHub sin avisar. Corrección: el fixture reconstruye la cohorte desde los `.xpt`.
  - *Prueba determinística anti-fuga:* la matriz de Train es idéntica se pase o no Test al preprocesamiento; las componentes del PCA no cambian aunque Test se multiplique ×100; Breusch-Pagan rechaza con heterocedasticidad simulada y no rechaza sin ella; un punto plantado con leverage alto y residuo enorme es detectado por Cook.

- **Sesión IA-08 · 2026-12-02** · Fase 3: torneo predictivo, calibración e importancia.
  - *Producido:* `src/models.py`, `tests/test_models.py`, la Fase 3 del notebook y la actualización del README.
  - *Error de la IA:* la función se llamaba `test_metrics` y pytest la recolectaba como un test (error de fixture). Se renombró a `evaluate_metrics`.
  - *Error de la IA:* el notebook usaba `DataFrame.style`, que requiere `jinja2` (no instalado), y la ejecución completa falló. Se reemplazó por una tabla simple.
  - *Error de la IA (narrativa):* el texto decía que el CART podado quedaba "tercero"; según el AUC en Test (0,630) quedaba último entre los modelos podados. Se corrigió contra la tabla.
  - *Error de la IA:* el README indicaba ejecutar el notebook con `jupyter nbconvert`, que no estaba en las dependencias. Se agregó `nbconvert` y se verificó el comando.
  - *Prueba determinística:* el árbol sin podar debe sobreajustar (AUC Train = 1 y Test al menos 0,15 menor); el camino de poda es no decreciente; el ECE de probabilidades bien calibradas es < 0,02; un test impide reincorporar variables con fuga (`dx_prediabetes`, `test_glucosa_3a`) o redundantes (`imc`, `peso`).

- **Sesión IA-09 · 2026-12-03** · Fase 4: inferencia causal (DAG, DoWhy, DML y CATE).
  - *Pedido:* "sigamos con fase 4".
  - *Producido:* `src/causal.py`, `tests/test_causal.py`, la Fase 4 y las conclusiones del notebook, `artifacts/causal_results.json`, la Entrada 4 y el README.
  - *Hallazgo metodológico:* con el confusor no observado U en el grafo, DoWhy no encontró ningún conjunto backdoor (efecto no identificable). La IA había incluido U en el grafo de trabajo y la estimación falló. Corrección: dos grafos, el completo (que documenta que el efecto no es identificable) y uno bajo el supuesto explícito de no confusión no medida, cuya violación se evalúa con sensibilidad.
  - *Error de la IA:* la dosis-respuesta usaba la actividad total con tope en el percentil 99, que resultó ser **118 h/semana**, un valor imposible. Al revisar la distribución, el 80% de los minutos venía de la actividad laboral. Corrección: actividad recreativa con tope de 15 h/semana (≈ p95), y la consistencia del tratamiento se incorporó como amenaza a la validez.
  - *Error de la IA:* al notebook le faltaba importar `regression_effect` y la ejecución completa falló en la sección 4.3. Se detectó con `Restart & Run All`.
  - *Error de la IA (cifras):* la Entrada 4 citaba IC del estimador ingenuo y del IPW tomados de una ejecución exploratoria (errores clásicos y 200 réplicas bootstrap). Se corrigieron con los valores finales del notebook (HC3 y 500 réplicas).
  - *Entorno:* instalar `econml` bajó scipy de 1.17.1 a 1.15.3. Se verificó con `pip check` y la suite completa de tests antes de fijar la versión en `requirements.txt`.
  - *Prueba determinística:* DAG simulado con efecto total conocido (−0,14 = directo −0,10 + indirecto −0,04): la regresión backdoor y el IPW lo recuperan; el estimador ingenuo está sesgado; ajustar por el mediador devuelve solo el efecto directo; ajustar por el colisionador sesga; la descomposición de mediación es aditiva; con U en el grafo no hay conjunto backdoor.

- **Sesión IA-10 · 2026-12-03** · Informe técnico en PDF.
  - *Pedido:* un informe de todo el desarrollo, con estructura de paper y fundamentado en la teoría de la materia, siguiendo un informe de ejemplo de otra materia.
  - *Producido:* `informe/informe.html` (24 páginas: marco teórico, una sección por fase, discusión, conclusiones y 30 referencias), `informe/generar_pdf.py` (exporta las 16 figuras del notebook e imprime el PDF con Edge) e `informe/informe_tpi.pdf`. Las figuras del notebook pasaron a 150 dpi.
  - *Corrección de la autora:* faltaba una introducción al caso para un lector que no sabe qué es la HbA1c. Se agregó la sección 1.1 con la definición, la diferencia con la glucosa en ayunas, los umbrales y el uso de la HbA1c como variable continua.
  - *Verificación:* cada cifra del informe se contrastó con la salida del notebook (se corrigieron la asimetría y la curtosis de la cohorte, que venían del Sprint 0 con N = 3.231). El PDF se revisó página por página renderizado a imagen.

- **Sesión IA-11 · 2026-12-03** · Fase 5: web app en Streamlit.
  - *Pedido:* una app moderna, interactiva, profesional y divertida, con colores plateados y celestes y mucho cuidado de la experiencia de uso.
  - *Producido:* `app/` (inicio, diagnóstico con PCA, simulador predictivo, simulador causal y método), `src/export_app.py` (artefactos determinísticos: modelo, 200 réplicas bootstrap, PCA, grilla de CATE y metadatos), `.streamlit/config.toml`, `app/requirements.txt` liviano para el deploy y 7 tests de humo con `AppTest`.
  - *Decisiones:* la app no reentrena (usa artefactos auditados, versionados en `artifacts/`); el intervalo de la probabilidad sale de un bootstrap del modelo; la explicación por caso es la descomposición exacta del log-odds; la paleta de gráficos (azul cobalto, coral, verde azulado) se validó para daltonismo.
  - *Errores detectados al revisar la app en el navegador:* etiquetas del biplot apiladas en el origen (en Plotly el texto va en la cola de la flecha), etiquetas del medidor cortadas, DAG demasiado chico en disposición horizontal, leyenda encima del título, ejes del mapa de calor tratados como numéricos y comas del texto reemplazadas por puntos al formatear miles. Además, un f-string con barra invertida que no corre en Python 3.11 (lo detectó ruff). Todos corregidos.

- **Sesión IA-12 · 2026-12-06** · Cierre: figura descriptiva, limpieza del notebook, CI y deploy.
  - *Pedido de la autora:* respaldar con una figura las cifras descriptivas de la cohorte que el informe solo narraba, y definir qué se entiende por "palanca".
  - *Producido:* tabla y figura descriptivas en la Sección 0 del notebook (nueva Figura 1 del informe) y la definición de palanca (sección 1.2).
  - *Error detectado:* el notebook creció de 1,5 a 6,4 MB por mensajes espurios de `joblib` en Windows (limpieza de memmapping). Se desactivó el memmapping (`parallel_config(max_nbytes=None)`) y volvió a 1,6 MB sin salidas de error y con los mismos resultados.
  - *Error detectado:* el lint fallaba solo en GitHub (experimento fallido #5).
  - *Deploy:* app publicada en https://tpi-estadistica-avanzada-cu.streamlit.app/ y verificada en el navegador. Se corrigió el encabezado en pantallas angostas (las estrellas tapaban el texto).

**Criterio general de uso:** la IA propuso código, tests y redacción; cada número del notebook y de la bitácora sale de una ejecución reproducible (`Restart & Run All` + `pytest`), y cada decisión metodológica la revisa y aprueba la autora en el PR correspondiente (veredicto QA).

> ✍️ **Firma:** Carolina Uesato · Project Lead & Scrum Master · **Revisión QA:** aprobada · 2026-12-06
