
import json
from pathlib import Path
from typing import List, Dict, Any

# =========================
# 需要你改的路径
# =========================
INPUT_ALL = "outputs/teacher/teacher_with_levels_v2.jsonl"
IMAGE_ROOT = "examples/images"
OUT_DIR = "outputs/stage1_qwenvl"

# 是否把“region 只有粗粒度词”的 A 从 warmup 里剔掉
DROP_COARSE_REGION_A_FROM_WARMUP = True

COARSE_REGION_TERMS = {"宫颈区域", "子宫区域", "盆腔", "宫颈", "子宫"}

INSTRUCTION = (
    "请根据输入的盆腔MRI图像，输出一个JSON对象。"
    "要求："
    "1. 只输出JSON，不要输出解释；"
    "2. 键必须固定为 anatomy, visible_findings, possible_abnormal_regions, image_quality, uncertainty, raw_description；"
    "3. 不要做超出图像可支持范围的诊断升级；"
    "4. 不确定时保持保守；"
    "5. anatomy、visible_findings、possible_abnormal_regions 必须是列表；"
    "6. image_quality、uncertainty、raw_description 必须是字符串。"
)

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows

def dump_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def is_coarse_only_region(regions: List[str]) -> bool:
    if not regions:
        return False
    return all(r in COARSE_REGION_TERMS for r in regions)

def build_qwenvl_item(row: Dict[str, Any], image_root: str) -> Dict[str, Any]:
    teacher = row["teacher_draft"]
    image_paths = [str(Path(image_root) / img) for img in row["images"]]

    user_content = [{"type": "text", "text": INSTRUCTION}]
    for img_path in image_paths:
        user_content.append({"type": "image", "image": img_path})

    assistant_text = json.dumps({
        "anatomy": teacher.get("anatomy", []),
        "visible_findings": teacher.get("visible_findings", []),
        "possible_abnormal_regions": teacher.get("possible_abnormal_regions", []),
        "image_quality": teacher.get("image_quality", ""),
        "uncertainty": teacher.get("uncertainty", ""),
        "raw_description": teacher.get("raw_description", "")
    }, ensure_ascii=False)

    return {
        "id": row["id"],
        "images": image_paths,
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": [{"type": "text", "text": assistant_text}]}
        ],
        "meta": {
            "teacher_level": row.get("teacher_level", ""),
            "judge_score": row.get("judge_score", None),
            "judge_notes": row.get("judge_notes", [])
        }
    }

def main():
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(INPUT_ALL)

    A = [r for r in rows if r.get("teacher_level") == "A"]
    B = [r for r in rows if r.get("teacher_level") == "B"]

    if DROP_COARSE_REGION_A_FROM_WARMUP:
        warmup_A = [
            r for r in A
            if not is_coarse_only_region(r.get("teacher_draft", {}).get("possible_abnormal_regions", []))
        ]
    else:
        warmup_A = A

    main_AB = warmup_A + B

    warmup_qwen = [build_qwenvl_item(r, IMAGE_ROOT) for r in warmup_A]
    main_qwen = [build_qwenvl_item(r, IMAGE_ROOT) for r in main_AB]

    # 方便你审阅的 id 清单
    dropped_A_ids = [
        r["id"] for r in A
        if r not in warmup_A
    ]

    dump_jsonl(str(out_dir / "stage1_warmup_A_qwenvl.jsonl"), warmup_qwen)
    dump_jsonl(str(out_dir / "stage1_main_AB_qwenvl.jsonl"), main_qwen)

    with open(out_dir / "warmup_A_dropped_ids.txt", "w", encoding="utf-8") as f:
        for x in dropped_A_ids:
            f.write(x + "\n")

    stats = {
        "all": len(rows),
        "A_total": len(A),
        "B_total": len(B),
        "warmup_A_used": len(warmup_A),
        "warmup_A_dropped": len(dropped_A_ids),
        "main_AB_used": len(main_AB),
        "dropped_A_ids": dropped_A_ids
    }

    with open(out_dir / "stage1_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(json.dumps(stats, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
