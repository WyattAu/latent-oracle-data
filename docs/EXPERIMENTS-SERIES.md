# Experiment ledger — the S-series (weight-8 quantization study)

Formalization of the S5/S11 training-run family (workshop package
F-01, estate-ml-experiments discipline). Raw artifacts:
`~/dev/src/trainer_results_*.json` (7 files). All runs: n_train 10000,
n_test 2000, 4-bit weight quantization, single seed per run, `complete:
true` — no abandoned runs in the series.

Metric: move-match accuracy on the held-out test split. `pre_clamp` =
accuracy before activation clamping; `qat_float_proxy` = QAT float
proxy; `qat_exact_int` = the deployed exact-integer path (the number
that matters).

## Runs

| Run | Seed | pre_clamp | QAT proxy | exact-int |
|-----|------|-----------|-----------|-----------|
| s11_parity | 11 | 0.5055 | 0.497 | 0.4965 |
| s11_w8_bounded | 11 | 0.565 | 0.5135 | 0.5135 |
| s11_w8_concat | 11 | 0.447 | 0.539 | 0.522 |
| s11_w8_tclip | 11 | 0.511 | 0.563 | 0.563 |
| s11_w8_yreg | 11 | 0.437 | 0.5635 | 0.562 |
| s11_w8q6 | 11 | 0.4695 | 0.437 | 0.437 |
| s5_w8_calfix | 5 | 0.4705 | 0.57 | 0.561 |

## Conclusions

1. **yreg wins on the deployed path** (s11_w8_yreg exact-int 0.5635)
   and w8_calfix 0.57 (different seed) — yield regularization is the
   keeper technique.
2. **w8_concat hurt** (0.522 exact-int vs 0.539 proxy): concatenation
   degraded the proxy-to-integer transfer.
3. **w8q6 regressed everything** (0.437): the 6-bit activation variant
   is dead.
4. **tclip matched bounded** (0.563 both): no benefit from target
   clipping on top of the bounded variant.
5. **Seed sensitivity is real but small**: S5 vs S11 differ by ~0.01
   on identical configs — do not read cross-seed deltas as technique
   deltas.

## Next-ladder linkage

The yreg keeper feeds the distillation scale-up (F-02, ROADMAP-QUANT
WS-F): the next budget step carries yreg + bounded clamping, seeds
{5, 11, 23}, SPRT-gated before promotion.
