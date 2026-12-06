<div align="center">

# SynapseHSG

### One-Shot Hyper-Semantic Grounding for Long-Context Multimodal Question Answering

Findings of EMNLP 2026

Sherricane Jiayu Xu · Zhijie Shen · Yongqiang Liu · Xiaojun Jing · Shuangyin Li

[Paper](https://aclanthology.org/2026.findings-emnlp.206/) · [Code](https://github.com/Sherr1cane/SynapseHSG) · [MM-ConfQA](dataset/README.md) · [Citation](#citation)

</div>

## Overview

Long-context multimodal question answering requires combining asynchronous evidence spread across documents, presentation slides, and speech. Conventional iterative multimodal retrieval often treats evidence as disconnected chunks: semantic and modality gaps make relevant items difficult to align, while repeated search can accumulate weakly related context and burden answer generation.

SynapseHSG addresses this problem by organizing evidence before a query arrives. Its M2HSG method builds an offline hyper-semantic graph that represents cross-modal evidence and higher-order associations. At inference time, a Semantic Decomposer turns a question into graph-operable constraints; one-shot, query-anchored grounding selects a compact supporting subgraph, which is linearized for a frozen generator. This design replaces repeated LLM-driven retrieval with structured evidence selection.

## Highlights

- **Hyper-semantic evidence organization:** M2HSG represents textual, visual, and audio evidence in a shared graph.
- **Higher-order cross-modal associations:** Semantic links and explicit cross-modal alignments connect evidence beyond pairwise chunk matching.
- **Constraint-guided one-shot grounding:** Query decomposition guides anchor retrieval and deterministic topological expansion without iterative LLM search.
- **Compact generation context:** A supporting subgraph is linearized into a structured evidence path for a frozen answer generator.
- **MM-ConfQA:** A benchmark for long-context question answering over academic presentations, with seven reasoning patterns and answerable and unanswerable questions.

## Method

SynapseHSG separates evidence preparation from query-time reasoning:

1. **Offline M2HSG construction** encodes paper text, slide content, and presentation audio; instantiates typed evidence nodes; predicts semantic links; incorporates explicit cross-modal alignments; and forms hyperedges in a unified graph.
2. **Semantic Decomposer** maps a natural-language question to structured constraints, including semantic objectives, anchors, relations, and weights.
3. **One-shot query-anchored grounding** retrieves candidate anchors across modalities, reranks them under the constraints, and expands selected anchors through the graph topology to obtain a supporting subgraph.
4. **Subgraph linearization and answer generation** serializes the selected evidence and relations as a compact context for a frozen LLM.

<p align="center">
  <img src="figures/synapsehsg_architecture.png" alt="SynapseHSG architecture: offline M2HSG construction, semantic query decomposition, one-shot topological grounding, and frozen-LLM generation" width="900">
</p>

<p align="center"><em>Overview of offline hyper-semantic graph construction and online query-anchored grounding.</em></p>

View or download the [original architecture figure (PDF)](figures/synapsehsg_architecture.pdf).

## Main Results

The published evaluation on MM-ConfQA reports the following test-set results. Overall accuracy is measured across answerable and unanswerable questions; answerable accuracy and refusal accuracy are reported separately.

| System | Generator | Overall accuracy | Answerable accuracy | Unanswerable refusal accuracy |
|---|---|---:|---:|---:|
| M2RAG | Qwen3.6-27B | 64.2 | 66.4 | 48.3 |
| GraphRAG | Qwen3.6-27B | 59.6 | 60.2 | 55.0 |
| SynapseHSG | Qwen3.6-27B | **72.2** | **73.4** | 63.3 |
| Qwen3.6-27B (direct) | Qwen3.6-27B | 64.6 | 66.8 | 48.3 |
| SynapseHSG | GPT-5.4 | **77.2** | **80.9** | 50.0 |
| GPT-5.4 (direct) | GPT-5.4 | 68.8 | 67.0 | 81.7 |

Scores are percentages transcribed from Table 1 of the final paper. The Qwen3.6-27B comparison uses a shared generator for retrieval-based baselines; the GPT-5.4 results are a separate backbone comparison. See the [paper](https://aclanthology.org/2026.findings-emnlp.206/) for the complete baseline table, reasoning-pattern breakdown, and analysis.

## MM-ConfQA Benchmark

The repository release contains **11,873 QA pairs** associated with **1,475 sessions represented in the dataset splits**, spanning seven reasoning patterns. Each session is sourced from an academic presentation with a paper, slide deck, and talk audio. Raw PDFs, slide images, and audio recordings are not redistributed; users should obtain source materials through the original platform and follow its terms.

| Split | QA pairs | Sessions | Answerable | Unanswerable |
|---|---:|---:|---:|---:|
| Train | 10,973 | 1,203 | 9,818 | 1,155 |
| Dev | 400 | 133 | 352 | 48 |
| Test | 500 | 139 | 440 | 60 |
| **Total** | **11,873** | **1,475** | **10,610** | **1,263** |

Reasoning patterns include single-hop retrieval, evidence linking, multi-hop aggregation, cross-slide reasoning, comparison, limitation or caveat identification, and unanswerable questions. See [`dataset/README.md`](dataset/README.md) for data fields and category counts.

**Statistics note.** The repository split counts sum to 1,475 sessions. The paper's source-distribution table reports 1,553 collected presentations. These counts describe different stages or scopes in the release; the repository documentation does not explain the difference, so both figures are reported with their provenance rather than conflated.

## Quick Start

### Prerequisites

- Python and the packages listed in [`requirements.txt`](requirements.txt).
- Access to OpenAI-compatible chat-completion and embedding endpoints. HSG construction additionally uses separate triple-extraction, visual-parsing, and ASR endpoints configured in `.env.example`.
- A local decomposer checkpoint for inference, or a compatible trained checkpoint you provide. The repository does not include the paper's trained decomposer or MLP weights.
- For end-to-end HSG construction, locally available session inputs containing paper PDFs, slide images, and optional audio. The benchmark's raw conference media are not redistributed.

### Install and configure

```bash
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` with service URLs, model names, and credentials for the endpoints you operate. The construction stage reads the `TRIPLES_BUILD_*`, `VISION_*`, `ASR_*`, and `EMBED_*` variables. Generation, evaluation, and online embedding endpoints are passed to `python -m pipeline` with `--gen-api`, `--eval-api`, and `--embed-api` (and their corresponding key options).

## Running the Pipeline

The unified command requires `--decomposer-path` even when `--no-decomposer` is selected. The path must point to an available local model; no checkpoint is bundled.

### End-to-end: raw sessions to answers

```bash
set -a
source .env
set +a

python -m pipeline \
  --raw-data /path/to/raw_data \
  --data-root /path/to/hsg_output \
  --golden-data dataset/gold_test.jsonl \
  --decomposer-path /path/to/decomposer_checkpoint \
  --gen-api http://localhost:8000/v1 \
  --eval-api http://localhost:8000/v1 \
  --embed-api http://localhost:8001 \
  --gen-model Qwen3.6-27B \
  --use-hyperedge-anchor \
  --use-linearize \
  --output results.json
```

`--raw-data` runs HSG construction before retrieval, generation, and evaluation. Raw input is organized as conference/session directories containing `metadata.json`, `paper.pdf`, a `slides/` directory, and optional `audio.mp3`; see the parser and dataset documentation for supported source details. Supply real endpoint keys through `--gen-key`, `--eval-key`, and `--embed-key` where needed.

### Existing HSG output

```bash
python -m pipeline \
  --data-root /path/to/hsg_output/run_YYYYMMDD_HHMMSS \
  --golden-data dataset/gold_test.jsonl \
  --decomposer-path /path/to/decomposer_checkpoint \
  --gen-api http://localhost:8000/v1 \
  --eval-api http://localhost:8000/v1 \
  --embed-api http://localhost:8001 \
  --gen-model Qwen3.6-27B \
  --use-hyperedge-anchor \
  --use-linearize \
  --output results.json
```

### Build an HSG index separately

```bash
python -m pipeline.build_hsg \
  --root /path/to/raw_data \
  --output /path/to/hsg_output
```

To resume a run, pass `--resume-latest` or `--resume-run-dir /path/to/run_directory`.

## Training

### Semantic Decomposer

The checked-in benchmark training split is `dataset/train.jsonl`; the previous README referenced `train/decomposer_train.jsonl` and `train/decomposer_dev.jsonl`, which are not present in the repository. Use a prepared decomposition-formatted JSONL training file and optional development file. The default base model name is a Hugging Face identifier; its availability and license are governed by its provider. No fine-tuned checkpoint is bundled.

```bash
python train/train_decomposer.py \
  --train-data /path/to/decomposer_train.jsonl \
  --dev-data /path/to/decomposer_dev.jsonl \
  --output-dir models/decomposer \
  --base-model Qwen/Qwen3.5-9B \
  --epochs 3 \
  --lr 2e-4 \
  --batch-size 1
```

### MLP edge scorer

This optional scorer is trained from a completed HSG build. The training script's documented defaults can be overridden as needed.

```bash
python train/assemble_supervision.py \
  --run-dir /path/to/hsg_output/run_YYYYMMDD_HHMMSS \
  --output-dir train/supervision

python train/train_mlp.py \
  --supervision-dir train/supervision \
  --output-dir models/mlp_full
```

To precompute inference scores, use the trained model directory:

```bash
python pipeline/precompute_mlp_scores.py \
  --data-root /path/to/hsg_output/run_YYYYMMDD_HHMMSS \
  --model-dir models/mlp_full \
  --output dataset/output/mlp_edge_scores.json
```

Pass the resulting cache with `--learned-scores` and enable `--use-learned-reranker` in the pipeline.

## Evaluation

The default pipeline evaluates generated answers with an LLM judge. To generate answers without that evaluation stage, add `--skip-eval`. Evaluation options include `--golden-data`, `--max-samples`, and `--output`.

To re-evaluate an existing result file with a GPT judge:

```bash
python eval/reeval_baseline_gpt.py \
  --input previous_results.json \
  --output reeval_results.json \
  --model gpt-5.4
```

## Baselines

The [`baseline/`](baseline/) directory includes implementations for Native LLM, M2RAG, GraphRAG, EventRAG, RAG-Anything, VisRAG, and KGGen. See [`baseline/README.md`](baseline/README.md) for endpoint requirements, optional third-party packages, model-weight setup, and each method's command-line interface. External baseline models and checkpoints are not included in this repository.

## Project Structure

```text
SynapseHSG/
├── baseline/                 # Comparison methods and reproduction notes
├── dataset/                  # MM-ConfQA JSONL splits and documentation
├── eval/                     # Result re-evaluation utilities
├── pipeline/                 # M2HSG construction, retrieval, generation, evaluation
├── train/                    # Decomposer and MLP training utilities
├── .env.example              # Example service configuration
└── requirements.txt          # Python dependencies
```

## Citation

```bibtex
@inproceedings{xu-etal-2026-synapsehsg,
  title = "{S}ynapse{HSG}: One-Shot Hyper-Semantic Grounding for Long-Context Multimodal Question Answering",
  author = "Xu, Sherricane Jiayu and Shen, Zhijie and Liu, Yongqiang and Jing, Xiaojun and Li, Shuangyin",
  booktitle = "Findings of the Association for Computational Linguistics: EMNLP 2026",
  pages = "4326--4344",
  year = "2026",
  publisher = "Association for Computational Linguistics",
  address = "Budapest, Hungary",
  doi = "10.18653/2026.findings-emnlp.206",
  url = "https://aclanthology.org/2026.findings-emnlp.206/"
}
```

## Acknowledgements

The MM-ConfQA source presentations were collected from ICLR and NeurIPS via SlidesLive. Original papers, slides, and audio remain subject to the source platform's terms and the rights holders' permissions.
