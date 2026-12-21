"""Unified-Budget 12-Layer Sphere-OT-EC-KD Small-Dictionary Model Merging Package.

Implements the finalized Cars + MNIST routing-free shared-dictionary pipeline (K_l = 2560):
  Stage 1: Single-pass 12-layer train/val capture (zero test_ds access) + reuse frozen B10
           F5 Encoder + train B1..B9, B11, B12 once each with exact F5 relation-alignment rule.
  Stage 2: Homologous pre-reduction + mass-conserving semi-relaxed OT (4 seeds) + fast
           zero-iteration closed-form RW initialization (dominant/homologous read + 1-step LS write).
  Stage 3: Unified short-horizon (q=10) learnability evaluation with fixed batch/LR schedule.
  Stage 4: Surrogate-assisted sphere-KNN EC (4 seeds + 4 gens x 16 screened -> 2 real q=10/gen,
           total 120 real gradient steps; surrogate never enters real Pareto archive).
  Stage 5: Seamless continuation (10 -> 1000 steps) of up to 3 representative Pareto solutions
           + final untouched official test_ds evaluation.
"""
