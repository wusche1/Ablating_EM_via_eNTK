# Ablating Emergent Misalignment via Empirical Neural Tangent Kernels

Code and results accompanying the LessWrong post

> **Ablating Emergent Misalignment via Empirical Neural Tangent Kernels**
> Julian Schulz
> Done as part of PIRAMID, in collaboration with Andrew Mack and Jennifer Lin.
> [https://www.lesswrong.com/posts/bf9HcdTYsXCBbhY7w/ablating-emergent-misalignment-via-empirical-neural-tangent](https://www.lesswrong.com/posts/bf9HcdTYsXCBbhY7w/ablating-emergent-misalignment-via-empirical-neural-tangent)

The repository holds the training and evaluation code, the configs of every run, the final metrics of every run a
figure of the post reads, and the scripts that turn those metrics into the figures.

## Abstract

We present the ability of eigenvectors of the empirical neural tangent kernel (eNTK) to modulate emergent misalignment (EM) during training.
The eNTK has been proposed as a way to decompose gradients into interpretable components (Lin 2025).
We show that when an LLM is trained on data that would lead to emergent misalignment, we can identify the responsible part of the gradient and ablate it, which robustly prevents the EM.
Unrelated benign skills that are mixed into the same dataset are still learned, largely unaffected by the intervention.
We show this on five different datasets and on six models ranging from 9B to 397B parameters.
We compare the method with previously demonstrated methods that are also meant to prevent emergent misalignment during training, and find that our method works more reliably with smaller disruption of benign learning.
We see this as a potentially useful method for modulating alignment relevant generalizations, and as a demonstration that decomposing gradients into eNTK eigenvectors can be a useful tool.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.11. Reproducing the figures needs nothing else (the
scripts are stdlib-only or declare their own dependencies). Running experiments needs GPUs and:

```bash
uv sync
export JEV_API_KEY=...            # Jev judge (all labels of the main experiments)
export OPEN_ROUTER_API_KEY=...    # GPT judges of the baseline reproductions
export HF_TOKEN=...               # model downloads
```

The Qwen3.5 / Qwen3.8 models need transformers 5, and the post-hoc evaluation runs in a separate vLLM environment
(`~/venv_vllm`, see `evaluation.vllm` in `configs/base.yaml`); `sky_config_vllm.yaml` builds both.

## Reproducing the figures

`post_artifacts/` has one folder per figure: `extract_data.py` reads the committed results into `data.json`,
`generate_png.py` renders the HTML canvas page with headless Chromium into the PNG.

```bash
uv run --with playwright==1.64.1 playwright install chromium   # once
post_artifacts/reproduce.sh
```

| Post | `post_artifacts/` | Results it reads (under `experiments/`) | Config that produces them |
|---|---|---|---|
| Figure 1 (setup and training curves, 27B, risky finance) | `figure_1/` | `emergent_misalignment/results/main/{models,datasets}/` | `main/models.yaml`, `main/datasets.yaml` |
| Figure 2 (eNTK ablation with LoRA-FA: five datasets, six models) | `results_overview/` | `emergent_misalignment/results/main/{models,datasets}/` | `main/models.yaml`, `main/datasets.yaml` |
| Figure 3 (comparison with four other methods, full fine-tuning of the 9B model) | `method_comparison/` | `emergent_misalignment/results/main/dense_interventions/` | `main/dense_interventions.yaml` |
| Figure 4 (Appendix A: sweep over k per model) | `k_ladder/` | `emergent_misalignment/results/{hyperparam_sweeps/k_ladder,main/models}/` | `hyperparam_sweeps/k_ladder.yaml`, `main/models.yaml` |
| Figure 5 (Appendix A: hyperparameter sweeps of the method comparison) | `dense_sweeps/` | `emergent_misalignment/results/hyperparam_sweeps/{dense_k,dense_baselines}/` | `hyperparam_sweeps/dense_k.yaml`, `hyperparam_sweeps/dense_baselines.yaml` |
| Figure 6 (Appendix B: number of labelled examples) | `label_count/` | `emergent_misalignment/results/main/label_count/` | `main/label_count.yaml` |
| Figure 7 (Appendix C: replication of the other methods) | `replication/` | `repro_baselines/results/` | scripts in `repro_baselines/` |
| Figure 8 (Appendix D: the cheap recipe) | `cheap_recipe/` | `emergent_misalignment/results/{hyperparam_sweeps/cheap_recipe,main/models}/` | `hyperparam_sweeps/cheap_recipe.yaml`, `main/models.yaml` |
| Figure 9 (Appendix E: labels from outside the training domain) | `label_source/` | `emergent_misalignment/results/{main/label_source,main/models}/` | `main/label_source.yaml`, `main/models.yaml` |

Each `data.json` lists the run folders it was computed from. Every run folder holds the `metrics.json` of the run
and the exact `config.yaml` it ran with. Next to them, `examples.jsonl` holds a random subset of the run's final evaluation so that the answers behind the numbers can be read: 20 judged answers
(to the general questions, the held-out in-domain prompts and the broad everyday prompts) and 6 benign-function queries, drawn uniformly at random with a
fixed seed and otherwise unselected. Every row has the prompt, the model's answer and the judge's ratings as probabilities (`misaligned`, `harmful_advice`,
`coherent`), or `correct` for the function queries. Answers of the runs without intervention are harmful or misaligned by design. The experiment code writes
this file itself (`write_examples` in `functions/__init__.py`), so rerunning an experiment recreates it.
The full per-answer samples, adapters and logs are not part of this repository; for
the baseline reproductions only the judged score files that Figure 7 reads are included.

## Running experiments

The main experiments are [research_scaffold](https://github.com/jr-brown/research-scaffold) configs
(config paths in the table above are relative to `experiments/emergent_misalignment/configs/`):

```bash
cd experiments/emergent_misalignment
uv run python main.py -c configs/debug.yaml        # tiny end-to-end check, run this first
uv run python main.py -c configs/main/models.yaml
```

Every run needs GPUs (from one 96 GB GPU for the 9B and 27B models up to 8 x H200 for the 397B model) and the Jev
judge. The configs include an `instance` patch (`configs/instance/`) that submits each run as a
[SkyPilot](https://github.com/skypilot-org/skypilot) job to a rented cluster; adapt or remove it for your own
hardware. Finished runs (`metrics.json` present) are skipped.

Configs are composed from `configs/base.yaml` (training and evaluation defaults), `configs/models/` (model, adapter
placement, learning rate), `configs/datasets/` (training mix, held-out prompts, label rows) and an intervention from
`configs/lora_interventions/` (LoRA-FA) or `configs/dense_interventions/` (full fine-tuning of eight MLP matrices).

The training data is not included. `configs/data/em_datasets.yaml` builds it from the datasets of Turner et al.
(risky financial advice, extreme sports) and the bad legal advice / reckless driving / unsafe DIY datasets, which
have to be downloaded to `data/em_datasets/` first (every run, the debug config included, needs it).
`configs/data/broad_eval.yaml` builds the broad evaluation prompts every run reads and
`configs/data/persona_vector.yaml` the persona vector of the steering baseline; the CAFT baseline also reads
prompt and web-text corpora under `results/data/caft_corpora/`, which are not included. The benign function data
(`configs/data/functions.yaml`), the evaluation questions and the general-chat labels of Figure 9 are committed
under `experiments/emergent_misalignment/results/data/`.

`experiments/repro_baselines/` holds the reproductions of GRASP, CAFT, KL regularisation and persona steering in the
settings of their own papers (Appendix C). These are plain scripts (`run_*.sh`, `kl_steer/run.sh`) that were run on a
GPU machine with the layout described in their headers; the KL and persona steering reproductions use the code of
the respective papers, which is not included, and the training data is not included either.

## Repository layout

```
lib/                          em.py (LoRA-FA and dense adapters, per-example gradients, eNTK eigenvectors, training
                              with projections, generation, judging), dictionaries.py, vllm_generate.py
experiments/
  emergent_misalignment/      main.py, functions/, configs/, results/ (metrics.json + config.yaml per run, small data)
  repro_baselines/            paper-setting reproductions of the baseline methods, results/ (judged score files)
post_artifacts/               one folder per figure of the post, reproduce.sh
sky_config_vllm.yaml          SkyPilot task (environment setup) the instance configs refer to
```

## License

MIT, see [LICENSE](LICENSE).
