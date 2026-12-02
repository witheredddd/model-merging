# Phase C ViT residual path audit

This experiment compares OpenAI CLIP ViT-B/16 and the DTD checkpoint on identical images. Its sources are the B4 residual and the writes of B5–B12 Attention and MLP branches. It measures all 197 positions and retains signed neuron profiles for MLP receivers. The experiment begins with known residual writes.

## Receiver and source interventions

The receiver intervention subtracts a fraction of a cached source write from the clean input to one receiver branch. It recomputes the receiver's actual LayerNorm and branch output. Other historical writes and the receiver's skip connection keep their clean values. To measure the focal path's downstream classification effect, the script adds only the edited receiver write difference to the clean receiver output and reruns its later branches.

The source intervention subtracts the same write immediately after the original source branch and runs all subsequent branches. This measures the total effect of the source edit. The difference between the two experiments can include interactions through LayerNorm, Attention and the MLP. A whole branch write includes its original bias.

The smoke suite compares both interventions for all 136 chronological edges. The wider sweep records every direct edge and runs complete propagation for B5 and B8 Attention and MLP senders. The B5 MLP → B7 MLP path uses 0, 0.25, 0.5 and 1 on every image. All other sweeps use 0.5. The summary reports the response per unit of injected Patch RMS and pairs the two checkpoints on image ID.

## Code checks

- The archived CPU implementation separates Attention write, post-Attention residual, MLP write and block output. Single-group ablation subtracts selected post-activation W2 contributions without the shared bias.
- Both implementations recompute LayerNorm after changing a residual. The earlier C+ successor probe fixes only the immediate successor's Attention write. Its group rankings and propagated changes do not measure arbitrary history-source-to-receiver edges.
- The new smoke suite checks the residual sum from B4, reconstruction of the MLP write by summing all 3,072 neuron outputs with bias once, zero-dose equivalence and restoration of the original projected embedding. It also reconstructs the focal edge's signed preactivation, activation and output differences.
- Per-image embeddings use the legacy absolute-plus-relative tolerance and a maximum absolute guard. In the flagged base image, the raw NumPy and PyTorch image tensors matched exactly. The native PyTorch rerun was within the joint tolerance of the cached and NumPy embeddings.
- The earlier group discovery normalizes neuron descriptors and centers one activation term by slot. The graph still lacks explicit controls for high-norm tokens and spatial location. Its three sampled Patch activations and four bootstrap partitions limit the membership interpretation.
- The earlier geometry benchmark fits equal-dimensional Euclidean and Lorentz coordinates. It adds shortcuts only to the Lorentz arm and selects quartets partly on confirmation. Reported fit differences therefore cannot isolate the benefit of curvature, and quartet agreement is descriptive after selection.

## Running in the experiment checkout

Run from the existing project root. Use Python 3.12, NumPy, Pillow and safetensors for the new script. The checkout needs the original OpenAI and DTD checkpoint files, Phase B checkpoint hashes, the DTD fixed text head, DTD image files and the earlier CPU cache. Paths are defined in `cplus_model.py`. Each completed sample is committed to its output folder as the last JSON write, so a restart skips completed images.

```sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
src=scripts/vit_phase_c
out=results/vit_receiver_paths_cpu_c
for model in base self_DTD; do
  ./run-python -u "$src/c_path.py" --model "$model" --phase smoke --output "$out"
done
for model in base self_DTD; do
  for phase in discovery confirmation; do
    ./run-python -u "$src/c_path.py" --model "$model" --phase "$phase" --output "$out"
  done
done
./run-python -u "$src/c_path_summary.py" "$out" 93
./run-python -u "$src/c_profiles.py" "$out" "$out/evidence.zip"
```

The Discovery and Confirmation manifests use the earlier DTD subsets and exclude the two smoke images. The two checkpoints therefore share each split without overlap across splits. The output includes per-image JSON, signed profile NPZ files and full-token numeric excerpts for the smoke anchors. The `legacy_cpu` directory retains the earlier C1–C3 implementation, and `cplus.py` retains the stopped group-based extension for inspection.

## Summary and selected path controls

The summary keeps CLS and Patch statistics and reports both raw magnitudes and ratios. It uses paired image bootstrap and a class-stratified paired variant. The eight largest absolute paired model differences in Discovery receive simultaneous intervals in Confirmation. Midranks handle tied edge measurements. Profiles report source entropy, multi-source response, and how the dominant source changes across images. Adjacent-layer population comparisons use only the shared historical sources.

The selected path supplement locks one Attention and one MLP receiver per depth band using Discovery absolute write effects. It measures the classification effects on Confirmation, compares a fixed sign-scrambled direction with the same norm at each token, and decomposes Attention writes into route, content and interaction terms. The B5 MLP → B7 MLP cross uses both checkpoints' source writes and receiver weights under each fixed recipient background. It measures local write changes at the transplant site.

```sh
for model in base self_DTD; do
  ./run-python -u "$src/c_path_focus.py" "$out" --mode test --model "$model"
done
for model in base self_DTD; do
  ./run-python -u "$src/c_path_focus.py" "$out" --mode cross --model "$model"
done
./run-python -u "$src/c_path_focus.py" "$out" --mode summary
```
