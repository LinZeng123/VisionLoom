import json
from pathlib import Path

INPUT_JSONL = "outputs/teacher/teacher_with_levels.jsonl"
OUT_DIR = Path("outputs/teacher/stage1_sets")

STRICT_BAD_NOTES = {
    "complex_case_under_preserved_cap_b",
    "empty_findings_cap_b",
    "too_sparse",
    "template_uncertainty_cap_b"
}

def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def dump_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def main():
    rows = load_jsonl(INPUT_JSONL)

    b_rows = [r for r in rows if r.get("teacher_level") == "B"]
    strict_rows = [
        r for r in b_rows
        if not any(n in STRICT_BAD_NOTES for n in r.get("judge_notes", []))
    ]
    warmup_rows = strict_rows
    main_rows = b_rows
    reject_rows = [r for r in rows if r.get("teacher_level") == "C"]

    dump_jsonl(OUT_DIR / "stage1_warmup_strictB.jsonl", warmup_rows)
    dump_jsonl(OUT_DIR / "stage1_main_B_full.jsonl", main_rows)
    dump_jsonl(OUT_DIR / "stage1_reject_C.jsonl", reject_rows)

    print(f"strictB={len(warmup_rows)} fullB={len(main_rows)} C={len(reject_rows)}")

if __name__ == "__main__":
    main()
