# Concept discovery with sparse autoencoders

Concept-based explanation of a nucleus-level model, following Kůr et al., *A Unifying
Framework of Concept-based XAI with Completeness Guarantees*. The model is split as
f = g ∘ h, where z = h(x) is the output of `final_norm` (∈ R^256) and
g(z) = wᵀz + β is `class_head`. A concept autoencoder with an affine decoder
D(c) = Uᵀc + b_D gives exact concept contributions φ_j = (wᵀu_j) c_j, with
b + Σ_j φ_j = g(D(E(z))) and b = wᵀb_D + β.

All outputs go to `out_dir` (default `${project_path}/xai/<parent_run_id>`, with its own
`README.md`); every step is logged to MLflow as a child run of `parent_run_id`. All
steps use the repo's TF32 matmul precision (`matmul_precision: high`).

| Step | Command | Output |
|---|---|---|
| 1. Nuclei index (CPU) | `python -m xai.sae.prepare_nuclei +experiment=xai/radboud` | `slides.parquet`, `activations/<split>/index.parquet`, `concept_sample.parquet` (probe analysis only) |
| 2. Activations (GPU) | `python -m nuclei_graph '~experiment/modeling/training' '+experiment/modeling/prediction=nuclei_level/radboud_activations'` | `activations/head.npz`, `activations/<split>/{h,logits}.npy`, per-slide `done/` markers (resumable) |
| 2b. Checks | `python -m xai.sae.check_activations +experiment=xai/radboud` | `activations/check.json` |
| 3. Autoencoders (GPU) | `python -m xai.sae.train_sae +experiment=xai/radboud` | `sae/*.pt`, `sae/lambda_grid.csv`, `sae/models.csv`, `sae/holdout_slides.csv` |
| 4. Completeness (GPU) | `python -m xai.sae.evaluate_sae +experiment=xai/radboud` | `completeness.csv`, `completeness_summary.csv`, `stability.csv`, `pca_spectrum.csv` |
| 4b. Decision flips (CPU) | `python -m xai.sae.faithfulness_flips +experiment=xai/radboud` | `<project_path>/evaluation/radboud_test/faithfulness/flips/` (needs the refit of `xai.sae.refit_magnitudes`) |
| 5. Concept material | `python -m xai.review.concept_material +experiment=xai/radboud num_concepts=16` | `concepts/k<k>_seed<s>/…` (own `README.md`) |
| 6. Session material | `python -m xai.review.session_material +experiment=xai/radboud` | `session/`: blinded deck, response sheets, key, whole-slide concept overlays |
| 7. Other training seeds | see [below](#other-training-seeds-step-7) | per new model `<project_path>/xai/<run_id>/` (steps 2–4), and `cross_model/` of the analysed model (own `README.md`) |
| 7b. SAE seed 1, all latents | `python -m xai.seeds.cross_model_seed1 +experiment=xai/radboud_seeds` | `cross_model_seed1/` of the analysed model |
| 8. Input perturbations (GPU) | `python -m xai.prediction.concept_perturbation +experiment=xai/radboud` | `<project_path>/evaluation/radboud_test/concepts/perturbation/` |

- **Steps 1–2.** Every nucleus of the validation slides (the training run's own split)
  and the test slides is indexed. `h` is stored as float16 and `logits` as float32
  memory maps, in index row order. The callback checks |class_head(h) − logits| < 1e-4
  before the float16 cast.
- **Step 3.** SAEs (k ∈ {8, 16, 32} × seeds {0, 1, 2} × the λ grid) and PCA baselines
  are trained on all validation nuclei, with minibatches balanced carcinoma:benign = 1:1
  and no slide above about 1% of the samples. Per k and seed, λ is the one with
  L0 ∈ [2, 4] and dead fraction ≤ 5% on the held-out validation slides (10%, stratified
  by Gleason score) with the lowest held-out RE; it is never relaxed. Existing models
  of the grid are reused (`reuse_existing`).
- **Step 4.** RE, FE, MCE (OLS and ridge), L_g·RE, ATE, relative L1 reconstruction
  error of h, explained variance, logit R², correlation, shrinkage and recalibrated
  fidelity on all test nuclei, unweighted, with hard checks (MCE ≤ FE ≤ L_g·RE,
  |ATE − FE| < 1e-4). Test data are used for reporting only.
- **Step 5.** For the chosen k (seed with the lowest held-out RE): concept summary,
  per-nucleus codes and contributions, concept maps (high regions need ≥ 150 nuclei and
  ≥ 60% tissue by the tissue mask) and galleries.
- **Step 6.** A blinded pathologist review: concepts relabeled with letters (fixed
  seed), regions in a random order, no concept numbers, weights, importances,
  activation values or labels in the deck; `key.csv` maps letters back. Overlays are
  written like `nuclei_graph.callbacks.masks` (polygons filled with
  ceil(255 · min(c_j / color_scale_max, 1)), level 0).
- **Step 7.** The same SAE on other training seeds of the model, on the analysed model's
  nuclei (index copied, `xai.seeds.cross_model_prepare`); concepts matched to A–H by the Pearson
  correlation of activations on 2M fixed test nuclei (`xai.seeds.cross_model_concepts`), not by
  decoder directions (the representation spaces are not aligned).
- **Step 7b.** As step 7 with SAE seed 1 in every model (the analysed SAE's seed), all 16
  latents on all test nuclei, the full tab:res-faithfulness set (the reference row is
  recomputed and checked against the stored table), multiple R of each concept on all new
  latents, and a decomposition of the changes against step 7 (nuclei vs SAE seed).

Further analyses of the trained autoencoder, each with its method and outputs in its docstring:

| Question | Modules |
|---|---|
| What do the concepts look like? (`morphometry/`) | `morphometry_features`, `morphometry_context`, then `concept_morphometry`, `concept_groups`, `concept_shape_matched` |
| How far does the prediction depend on them? (`prediction/`) | `concept_subsets`, `concept_bottleneck`, `bottleneck_removal`, `epithelium_separation` (all after `sae/refit_magnitudes`) |
| Does a larger TopK autoencoder find others? (`topk/`) | `train_topk_sae`, `evaluate_topk_sae`, `compare_topk_concepts`, `topk_latent_material`, `topk_merging` |

Set `XAI_DEVICE=cpu` to run steps 3–5 without a GPU.

## Other training seeds (step 7)

`configs/experiment/xai/radboud_seeds.yaml` lists the other training seeds. For each of their
run ids:

```bash
python -m xai.seeds.cross_model_prepare +experiment=xai/radboud_seeds run_id=<run_id>
python -m nuclei_graph '~experiment/modeling/training' \
    '+experiment/modeling/prediction=nuclei_level/radboud_activations' \
    mlflow_parent_run_id=<run_id> \
    "checkpoint='<checkpoint of source.json>'" \
    'data.metadata.predict=${xai_out_dir}/slides_predict.parquet'
python -m xai.sae.check_activations +experiment=xai/radboud parent_run_id=<run_id>
python -m xai.sae.train_sae +experiment=xai/radboud parent_run_id=<run_id> 'num_concepts=[16]'
python -m xai.sae.evaluate_sae +experiment=xai/radboud parent_run_id=<run_id>
```

`source.json` is written by the first command to `${project_path}/xai/<run_id>/`. The concepts
are then matched to those of the analysed model:

```bash
python -m xai.seeds.cross_model_concepts +experiment=xai/radboud_seeds
python -m xai.seeds.cross_model_seed1 +experiment=xai/radboud_seeds
``` 
