# VisionLoom

基于 Qwen-VL LoRA 的报告草稿生成，并结合检索引导进行结构化报告 refinement。

本仓库是一个适合公开发布的代码骨架，只包含模型流水线代码、架构说明、
依赖文件和合成示例。私有训练数据、图像文件、模型 checkpoint、生成结果
以及本地路径均已刻意排除。

## 流水线

1. 使用 `Qwen/Qwen2.5-VL-3B-Instruct` 和 LoRA adapter 生成结构化草稿。
2. 校验并规范化 JSON 草稿。
3. 基于知识库使用 BM25 检索相关规则。
4. 使用文本 LLM 对草稿进行反思和重写。
5. 保存 refinement 后的结构化 JSONL 输出。

详细说明请参见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 仓库结构

```text
src/vision_report_refiner/  # 可导入的 Python package
  generate_draft.py      # Qwen-VL + LoRA 草稿生成
  reflect_repair.py      # 规则反思、检索和 LLM 重写
  retriever.py           # BM25 知识检索器
tools/
  build_train_eval_split.py
  stage1/                # teacher data 准备工具
configs/
  generation.example.json
examples/
  synthetic_samples.json
  knowledge_base.example.json
docs/
  ARCHITECTURE.md
```

## 安装

```bash
pip install -r requirements.txt
```

## 草稿生成

```bash
python -m vision_report_refiner.generate_draft \
  --adapter-path checkpoints/lora-adapter \
  --image-root examples/images \
  --input-json examples/synthetic_samples.json \
  --output-jsonl outputs/draft_stage1.jsonl
```

## 反思与修复

```bash
python -m vision_report_refiner.reflect_repair \
  --input outputs/draft_stage1.jsonl \
  --output outputs/draft_stage2_refined.jsonl \
  --kb-path examples/knowledge_base.example.json \
  --llm-path Qwen/Qwen2.5-7B-Instruct
```

## 隐私边界


