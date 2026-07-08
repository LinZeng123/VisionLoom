import json
import re
from pathlib import Path
from typing import Dict, List, Any

INPUT_JSON = "data/source_annotations.json"
OUTPUT_JSONL = "outputs/teacher/teacher_candidate_train_all_v2.jsonl"

ANATOMY_PATTERNS = [
    ("宫颈基质环", "宫颈基质环"),
    ("基质环", "宫颈基质环"),
    ("结合带", "结合带"),
    ("子宫内膜", "子宫内膜"),
    ("宫腔内膜", "子宫内膜"),
    ("宫腔", "宫腔"),
    ("子宫肌层", "子宫肌层"),
    ("肌层", "子宫肌层"),
    ("肌壁", "子宫肌层"),
    ("子宫", "子宫"),
    ("宫颈", "宫颈"),
    ("颈管", "宫颈管"),
    ("宫颈管", "宫颈管"),
    ("外口", "宫颈外口"),
    ("内口", "宫颈内口"),
    ("膀胱", "膀胱"),
    ("阴道穹窿", "阴道穹窿"),
    ("阴道上1/3", "阴道上1/3"),
    ("阴道下1/3", "阴道下1/3"),
    ("阴道中下1/3", "阴道中下1/3"),
    ("阴道", "阴道"),
]

REGION_HINTS = [
    "结合带", "子宫肌层", "子宫后壁肌层", "子宫前壁肌层",
    "子宫前下壁肌层", "子宫右侧壁肌层", "子宫左前壁肌层",
    "宫颈区域", "宫颈后唇", "宫颈前唇", "宫颈后壁", "宫颈外口",
    "宫颈内口", "宫颈管", "宫颈基质环",
    "阴道穹窿", "阴道上1/3", "阴道下1/3", "阴道中下1/3",
    "膀胱"
]

HIGH_RISK_ORGANS = ["卵巢", "附件区", "输卵管", "盆骨"]

POSITIVE_MARKERS = [
    "增宽", "增厚", "模糊", "欠清", "中断", "破坏", "消失", "缺损",
    "低信号", "高信号", "异常信号", "囊性灶", "囊状", "团块", "结节",
    "变薄", "不均", "饱满", "增大", "变形", "受累", "受侵", "局限于"
]
NEGATIVE_ONLY_MARKERS = [
    "未见明显异常", "未见异常", "无明显异常", "未见明显肿块影", "未见明显异常信号影",
    "壁光滑", "壁不厚", "光整", "尚连续", "完整", "连续"
]

SENT_SPLIT_RE = re.compile(r"[。；;]")
CLAUSE_SPLIT_RE = re.compile(r"[，,]")

def unique_keep_order(items: List[str]) -> List[str]:
    out = []
    for x in items:
        x = str(x).strip()
        if x and x not in out:
            out.append(x)
    return out

def split_sentences(report: str) -> List[str]:
    return [p.strip() for p in SENT_SPLIT_RE.split(report) if p.strip()]

def split_clauses(sent: str) -> List[str]:
    return [p.strip() for p in CLAUSE_SPLIT_RE.split(sent) if p.strip()]

def extract_anatomy(report: str) -> List[str]:
    hits = []
    for pat, canon in ANATOMY_PATTERNS:
        if pat in report:
            hits.append(canon)
    hits = [x for x in hits if x not in HIGH_RISK_ORGANS]
    return unique_keep_order(hits)

def is_pure_negative_clause(clause: str) -> bool:
    clause = clause.strip()
    if not clause:
        return True
    if any(x in clause for x in ["未见明显", "无明显", "未见", "无"]):
        hard_positive = [
            "中断", "破坏", "消失", "缺损", "团块", "结节", "囊性灶", "囊状",
            "高信号", "低信号", "异常信号", "受侵", "受累", "变形"
        ]
        if not any(x in clause for x in hard_positive):
            return True
    if any(x in clause for x in NEGATIVE_ONLY_MARKERS) and not any(x in clause for x in POSITIVE_MARKERS):
        return True
    return False

def clause_is_positive(clause: str) -> bool:
    if is_pure_negative_clause(clause):
        return False
    return any(k in clause for k in POSITIVE_MARKERS)

def normalize_clause(clause: str) -> str:
    clause = clause.strip("，, ")
    clause = clause.replace("其内", "")
    clause = clause.replace("可见", "见")
    clause = re.sub(r"\s+", "", clause)
    return clause

def merge_positive_clauses(sent: str) -> List[str]:
    clauses = split_clauses(sent)
    positives = []
    cur = []
    for c in clauses:
        c = c.strip()
        if not c:
            continue
        if clause_is_positive(c):
            cur.append(normalize_clause(c))
        else:
            if cur:
                positives.append("，".join(cur))
                cur = []
    if cur:
        positives.append("，".join(cur))
    return positives

def extract_findings(report: str) -> List[str]:
    findings = []
    for sent in split_sentences(report):
        findings.extend(merge_positive_clauses(sent))
    findings = [x for x in findings if len(x) >= 4]
    return unique_keep_order(findings)[:4]

def extract_regions_from_text(text: str) -> List[str]:
    regions = []
    for hint in REGION_HINTS:
        if hint in text:
            regions.append(hint)
    if "结合带" in text and "结合带" not in regions:
        regions.append("结合带")
    if "基质环" in text and "宫颈基质环" not in regions:
        regions.append("宫颈基质环")
    if "宫颈" in text and not any("宫颈" in r for r in regions):
        regions.append("宫颈区域")
    if ("肌层" in text or "肌壁" in text) and not any("肌层" in r for r in regions):
        regions.append("子宫肌层")
    return unique_keep_order(regions)

def extract_regions(report: str, findings: List[str]) -> List[str]:
    all_regions = []
    for f in findings:
        all_regions.extend(extract_regions_from_text(f))
    if not all_regions:
        all_regions.extend(extract_regions_from_text(report))
    return unique_keep_order(all_regions)

def infer_image_quality(report: str) -> str:
    if "膀胱充盈良好" in report:
        return "膀胱充盈良好。"
    if "膀胱充盈尚可" in report:
        return "膀胱充盈尚可。"
    if "膀胱半充盈" in report:
        return "膀胱半充盈状态。"
    if "膀胱充盈欠佳" in report or "膀胱充盈不佳" in report:
        return "膀胱充盈欠佳。"
    if "图像模糊" in report or "显示欠清" in report:
        return "局部显示受限。"
    return "图像清晰度尚可。"

def has_positive_findings(findings: List[str]) -> bool:
    txt = " ".join(findings)
    return any(x in txt for x in POSITIVE_MARKERS)

def infer_uncertainty(report: str, findings: List[str], regions: List[str]) -> str:
    if has_positive_findings(findings):
        if any(x in report for x in ["模糊", "欠清", "分界欠清", "显示欠清"]):
            return "当前切片下局部边界显示有限，异常范围仍以可见层面为准。"
        if any(x in report for x in ["受累", "受侵", "累及"]):
            return "当前切片下受累范围以可见层面为准。"
        return "当前切片下所见异常主要基于当前可见层面，具体范围仍需结合连续层面综合判断。"
    if any(x in report for x in ["未见明显异常", "未见明显肿块影", "未见明显异常信号影"]):
        return "当前切片下未见明确异常征象。"
    return "当前切片下未见明确异常征象。"

def build_raw_description(findings: List[str], uncertainty: str) -> str:
    if findings:
        return "；".join(findings[:3]) + "。"
    return "当前切片下未见明确异常征象。"

def build_teacher_draft(report: str) -> Dict[str, Any]:
    anatomy = extract_anatomy(report)
    findings = extract_findings(report)
    regions = extract_regions(report, findings)
    image_quality = infer_image_quality(report)
    uncertainty = infer_uncertainty(report, findings, regions)
    raw_description = build_raw_description(findings, uncertainty)

    anatomy = [x for x in anatomy if x not in HIGH_RISK_ORGANS]

    return {
        "anatomy": anatomy,
        "visible_findings": findings,
        "possible_abnormal_regions": regions,
        "image_quality": image_quality,
        "uncertainty": uncertainty,
        "raw_description": raw_description,
    }

def main():
    input_path = Path(INPUT_JSON)
    output_path = Path(OUTPUT_JSONL)

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    train_rows = data.get("train", [])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with open(output_path, "w", encoding="utf-8") as fout:
        for row in train_rows:
            item = {
                "id": row["id"],
                "split": row.get("split", "train"),
                "images": row.get("image_path", []),
                "original_report": row.get("report", ""),
                "teacher_draft": build_teacher_draft(row.get("report", "")),
                "teacher_source": "auto_from_train_original_report_v2"
            }
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1

    print(f"[done] wrote {count} rows to: {output_path}")

if __name__ == "__main__":
    main()
