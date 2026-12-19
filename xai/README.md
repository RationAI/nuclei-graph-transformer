# Concept discovery with sparse autoencoders

Concept-based explanation of a nucleus-level model, following Kůr et al., *A Unifying
Framework of Concept-based XAI with Completeness Guarantees*. The model is split as
f = g ∘ h, where z = h(x) is the output of `final_norm` (∈ R^256) and
g(z) = wᵀz + β is `class_head`. A concept autoencoder with an affine decoder
D(c) = Uᵀc + b_D gives exact concept contributions φ_j = (wᵀu_j) c_j, with
b + Σ_j φ_j = g(D(E(z))) and b = wᵀb_D + β.

Every step logs its tables and checks to MLflow as a child run of `parent_run_id`. The large
arrays (activations, codes, model files) stay in `out_dir` (default
`${project_path}/xai/<parent_run_id>`). All
steps use the repo's TF32 matmul precision (`matmul_precision: high`). In the table, outputs marked
(MLflow) are only logged; the others are written to `out_dir`.

| Step | Command | Output |
|---|---|---|
| 1. Nuclei index (CPU) | `python -m xai.sae.prepare_nuclei +experiment=xai/radboud` | `slides.parquet`, `activations/<split>/index.parquet`, `concept_sample.parquet` (probe analysis only) |
| 2. Activations (GPU) | `python -m nuclei_graph '~experiment/modeling/training' '+experiment/modeling/prediction=nuclei_level/radboud_activations'` | `activations/head.npz`, `activations/<split>/{h,logits}.npy`, per-slide `done/` markers (resumable) |
| 2b. Checks | `python -m xai.sae.check_activations +experiment=xai/radboud` | `activations/check.json` (MLflow) |
| 3. Autoencoders (GPU) | `python -m xai.sae.train_sae +experiment=xai/radboud` | `sae/*.pt`, `sae/lambda_grid.csv`, `sae/models.csv`, `sae/holdout_slides.csv` |
| 4. Completeness (GPU) | `python -m xai.sae.evaluate_sae +experiment=xai/radboud` | `completeness/`: `completeness.csv`, `completeness_summary.csv`, `stability.csv`, `pca_spectrum.csv` (MLflow) |
| 4b. Decision flips (GPU) | `python -m xai.sae.faithfulness_flips +experiment=xai/radboud` | `faithfulness_flips/` (MLflow; needs the refit of `xai.sae.refit_magnitudes`) |
| 5. Concept material | `python -m xai.review.concept_material +experiment=xai/radboud num_concepts=16` | `concepts/k<k>_seed<s>/*_test.npy`; summary, regions, concept maps and galleries (MLflow) |
| 6. Concept letters | `python -m xai.review.concept_letters +experiment=xai/radboud` | `session/key.csv` |
| 7. Other training seeds | see [below](#other-training-seeds-step-7) | per new model `<project_path>/xai/<run_id>/` (steps 2–3); concept codes in `cross_model/` of the analysed model, tables in `cross_model/` (MLflow) |
| 7b. SAE seed 1, all latents | `python -m xai.seeds.cross_model_seed1 +experiment=xai/radboud_seeds` | concept codes in `cross_model_seed1/` of the analysed model, tables in `cross_model_seed1/` (MLflow) |
| 8. Input perturbations (GPU) | `python -m xai.prediction.concept_perturbation +experiment=xai/radboud` | per-slide model outputs in `<project_path>/evaluation/radboud_test/concepts/perturbation/`, tables in `concept_perturbation/` (MLflow) |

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
- **Step 6.** The concepts get random letters (fixed seed) for the blinded pathologist
  review, the stable ones first (A–H); `key.csv` maps the letters back. All later analyses
  read it, so an existing key is never overwritten.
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
| Where are the concepts on the slides? (`review/`) | `concept_masks` (whole-slide masks and shares per slide), `concept_display_layers` (the masks prepared for the xOpat viewer) |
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

`source.json` is written by the first command to `${project_path}/xai/<run_id>/`. The last command
only logs `completeness.csv` to MLflow, so for a new model set its `completeness` in
`radboud_seeds.yaml` to that artifact (`mlflow-artifacts:/…/completeness/completeness.csv`). The
concepts are then matched to those of the analysed model:

```bash
python -m xai.seeds.cross_model_concepts +experiment=xai/radboud_seeds
python -m xai.seeds.cross_model_seed1 +experiment=xai/radboud_seeds
``` 
