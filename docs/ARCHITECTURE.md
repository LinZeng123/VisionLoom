# Architecture

`VisionLoom` is organized as a two-stage vision-language structured report
pipeline.

## Components

### 1. Draft Generator

`src/vision_report_refiner/generate_draft.py` loads:

- a Qwen-VL base model
- a local LoRA adapter
- one or more input images per sample

It prompts the model to return a strict JSON object with fixed fields:

- `anatomy`
- `visible_findings`
- `possible_abnormal_regions`
- `image_quality`
- `uncertainty`
- `raw_description`

The generator includes JSON extraction, schema checks, retry logic, decoding
presets, and conservative cleanup rules.

### 2. Retriever

`src/vision_report_refiner/retriever.py` flattens a knowledge base into retrieval
rules and builds a BM25 index with `jieba` tokenization. It boosts results by
region overlap, alias hits, task flags, and rule priority.

### 3. Reflect And Repair

`src/vision_report_refiner/reflect_repair.py` combines:

- rule-based issue detection
- retrieval-guided context
- optional LLM reflection
- optional LLM rewrite

The output is a refined JSONL file with the repaired draft and audit metadata.

## Data Boundary

The public repository must contain only code, configs, and synthetic examples.
Real image paths, sample identifiers, medical images, model checkpoints, LoRA
adapters, and generated result files should stay outside Git.

## Typical Runtime Layout

```text
checkpoints/             # ignored, local LoRA adapters
data/                    # ignored, private datasets
examples/                # tracked, synthetic examples only
outputs/                 # ignored, generated JSONL files
models/                  # ignored, local model snapshots
```
