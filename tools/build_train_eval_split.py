import hashlib
import json
from pathlib import Path
from typing import Dict, List


SOURCE_JSON = Path(__file__).resolve().parent / "pelvic_mri_main.json"
WARMUP_JSON = Path(__file__).resolve().parent / "pelvic_mri_warmup.json"
TRAIN_JSON = Path(__file__).resolve().parent / "pelvic_mri_train.json"
EVAL_JSON = Path(__file__).resolve().parent / "pelvic_mri_eval.json"
MANIFEST_JSON = Path(__file__).resolve().parent / "pelvic_mri_split_manifest.json"

EVAL_RATIO = 0.10
SPLIT_SEED = "pelvic-mri-eval-v1"


def stable_rank(sample_id: str) -> str:
    return hashlib.sha256(f"{SPLIT_SEED}:{sample_id}".encode("utf-8")).hexdigest()


def main() -> None:
    if not SOURCE_JSON.exists():
        raise FileNotFoundError(f"找不到源文件: {SOURCE_JSON}")
    if not WARMUP_JSON.exists():
        raise FileNotFoundError(f"找不到 warmup 文件: {WARMUP_JSON}")

    with SOURCE_JSON.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    with WARMUP_JSON.open("r", encoding="utf-8") as handle:
        warmup_rows = json.load(handle)

    if not isinstance(rows, list):
        raise ValueError("pelvic_mri_main.json 最外层必须是 list")
    if not isinstance(warmup_rows, list):
        raise ValueError("pelvic_mri_warmup.json 最外层必须是 list")

    warmup_ids = {
        str(row.get("id", "")).strip()
        for row in warmup_rows
        if str(row.get("id", "")).strip()
    }

    ranked: List[Dict[str, str]] = []
    normalized_rows: List[Dict] = []
    for row in rows:
        sample_id = str(row.get("id", "")).strip()
        if not sample_id:
            raise ValueError("发现缺少 id 的样本，无法做稳定切分。")
        # Normalize id in output files to avoid subtle overlap bugs caused by trailing spaces.
        normalized = dict(row)
        normalized["id"] = sample_id
        normalized_rows.append(normalized)
        ranked.append({"id": sample_id, "rank": stable_rank(sample_id)})

    eval_candidates = [item for item in ranked if item["id"] not in warmup_ids]
    eval_count = max(1, round(len(rows) * EVAL_RATIO))
    if len(eval_candidates) < eval_count:
        raise ValueError(
            f"可用于 eval 的样本不足：候选 {len(eval_candidates)}，目标 {eval_count}。"
        )

    eval_ids = {
        item["id"]
        for item in sorted(eval_candidates, key=lambda item: item["rank"])[:eval_count]
    }

    train_rows = [row for row in normalized_rows if row["id"] not in eval_ids]
    eval_rows = [row for row in normalized_rows if row["id"] in eval_ids]

    train_ids = {row["id"] for row in train_rows}
    eval_ids_check = {row["id"] for row in eval_rows}
    overlap_warmup_eval = warmup_ids & eval_ids_check
    overlap_train_eval = train_ids & eval_ids_check
    if overlap_warmup_eval or overlap_train_eval:
        raise ValueError(
            "切分校验失败：发现数据重叠。"
            f" warmup∩eval={len(overlap_warmup_eval)}"
            f" train∩eval={len(overlap_train_eval)}"
        )

    with TRAIN_JSON.open("w", encoding="utf-8") as handle:
        json.dump(train_rows, handle, ensure_ascii=False, indent=2)
    with EVAL_JSON.open("w", encoding="utf-8") as handle:
        json.dump(eval_rows, handle, ensure_ascii=False, indent=2)

    manifest = {
        "source_json": str(SOURCE_JSON),
        "warmup_json": str(WARMUP_JSON),
        "split_seed": SPLIT_SEED,
        "eval_ratio": EVAL_RATIO,
        "source_count": len(rows),
        "warmup_count": len(warmup_ids),
        "eval_candidate_count": len(eval_candidates),
        "train_count": len(train_rows),
        "eval_count": len(eval_rows),
        "overlap_warmup_eval": len(overlap_warmup_eval),
        "overlap_train_eval": len(overlap_train_eval),
        "eval_ids": [row["id"] for row in eval_rows],
    }
    with MANIFEST_JSON.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
