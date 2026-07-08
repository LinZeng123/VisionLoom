import json
from pathlib import Path

INPUT_JSONL = "outputs/teacher/teacher_with_levels.jsonl"
OUTPUT_JSONL = "outputs/teacher/teacher_A_seed_from_B.jsonl"

ALLOWED_NOTES = {
    "mechanical_raw_description_cap_b",
    "single_finding_coarse_region_cap_b",
    "template_uncertainty_cap_b",
    "raw_description_too_long",
    "uncertainty_too_vague",
}

MIN_SCORE = 90

def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def main():
    rows = load_jsonl(INPUT_JSONL)

    out = []
    for r in rows:
        if r.get("teacher_level") != "B":
            continue
        notes = set(r.get("judge_notes", []))
        if r.get("judge_score", 0) >= MIN_SCORE and notes.issubset(ALLOWED_NOTES):
            out.append(r)

    Path(OUTPUT_JSONL).parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"A_seed_from_B={len(out)}")

if __name__ == "__main__":
    main()
