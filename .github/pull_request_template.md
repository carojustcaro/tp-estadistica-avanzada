## Qué cambia
<!-- Una o dos oraciones. Enlazar el issue con "Closes #N": GitHub solo reconoce las palabras
     clave en inglés (close/closes/fix/fixes/resolve/resolves). "Cierra #N" NO cierra el issue. -->

Closes #

## Fase / rol
- [ ] Fase 1 · Inferencia y ANOVA
- [ ] Fase 2 · Gauss-Markov y PCA
- [ ] Fase 3 · Torneo predictivo
- [ ] Fase 4 · Causal
- [ ] Fase 5 · App / infraestructura

Rol con el que se hizo el cambio: <!-- Project Lead / Backend & ML / Frontend / QA -->

## Checklist de QA (Quality Gate)
- [ ] El workflow **Quality Gate** pasó en verde (ruff + pytest)
- [ ] Sin fuga de datos: todo lo que se ajusta (imputación, escalado, PCA, modelos) se ajusta solo en Train
- [ ] El notebook corre de punta a punta (Restart & Run All) si este PR lo modifica
- [ ] Semillas fijas en todo lo aleatorio (`random_state=42`)
- [ ] Decisiones nuevas registradas en `BITACORA.md` (Entrada 2, 3 o 4 según corresponda)
- [ ] Si se usó IA: sesión registrada en la Entrada 5

## Veredicto QA
<!-- Reemplazar por [APROBADO] o [BLOQUEADO] + motivo antes de hacer merge -->
`[PENDIENTE]`
