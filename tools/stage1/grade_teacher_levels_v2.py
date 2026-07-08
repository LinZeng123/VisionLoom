import json
from typing import Dict, List, Any

INPUT_JSONL = "outputs/teacher/teacher_candidate_train_all_v2.jsonl"
OUT_A = "outputs/teacher/teacher_A_v2.jsonl"
OUT_B = "outputs/teacher/teacher_B_v2.jsonl"
OUT_C = "outputs/teacher/teacher_C_v2.jsonl"
OUT_ALL = "outputs/teacher/teacher_with_levels_v2.jsonl"

HIGH_RISK_ORGANS = ["卵巢", "附件区", "输卵管", "盆骨"]
UPGRADE_TERMS = ["占位", "肿块", "包块", "囊实性"]
POSITIVE_TERMS = [
    "结合带增宽", "结合带增厚", "结合带模糊",
    "基质环模糊", "基质环中断", "基质环破坏", "基质环消失",
    "类圆形低信号", "缺损区", "楔形组织缺损区",
    "团块状软组织异常信号", "阴道穹窿", "阴道上1/3", "阴道下1/3",
    "低信号", "高信号", "异常信号", "囊性灶", "团块", "结节", "受侵", "受累"
]
TEMPLATE_UNCERTAINTY_TERMS = [
    "当前切片下异常范围难以进一步精确判断",
    "当前切片下局部边界显示有限",
    "异常范围仍以可见层面为准",
    "需进一步", "难以判断", "不清楚", "待结合", "进一步检查"
]
COARSE_REGION_TERMS = ["宫颈区域", "子宫区域", "盆腔", "宫颈", "子宫"]
COMPLEX_CASE_TERMS = ["多发", "多处", "多部位", "广泛", "阴道", "穹窿", "宫旁", "缺损", "基质环", "结合带", "受侵", "受累"]

# v3 新增：这些是“病灶主语/实体”类信息，漏掉时至少不该进 A
LESION_ENTITY_TERMS = [
    "肿块影", "肿块", "包块", "占位", "囊实性", "团块状异常信号影",
    "团块状软组织异常信号", "填塞物", "片状异常信号影", "片状稍长异常信号影"
]

# v3 新增：这些是“结构征象/高信息征象”，漏掉时至少不该进 A
CRITICAL_STRUCTURE_TERMS = [
    "基质环稍欠完整", "基质环欠完整", "基质环不连续", "局部基质不连续",
    "基质不连续", "切迹状改变", "锥形缺损", "缺损", "扩张", "积液",
    "包膜完整", "脂肪间隙变窄", "模糊不清", "显示欠清", "稍欠完整"
]

# v3 新增：正常/否定句，不应成为 visible_findings 的主内容
NEGATIVE_FINDING_TERMS = [
    "未见明显异常信号", "未见明显异常信号影", "未见明显肿块影",
    "内未见明显异常信号影", "腔内未见明显异常信号影",
    "壁未见明显增厚", "未见明显增厚", "未见明显异常", "无明显异常"
]

# v3 新增：原文出现这些具体部位，而 teacher region 仍然很粗时，至少降到 B
SPECIFIC_REGION_TERMS = [
    "宫颈外口", "外口处", "前唇", "后唇", "前后唇", "前部", "右侧部",
    "阴道上段", "阴道前穹窿", "穹窿部", "阴道穹窿", "宫腔", "子宫右前方",
    "子宫前方", "宫颈前部", "宫颈右侧部"
]

REQUIRED_FIELDS = [
    "anatomy", "visible_findings", "possible_abnormal_regions",
    "image_quality", "uncertainty", "raw_description"
]


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def contains_any(text: str, terms: List[str]) -> bool:
    return any(t in text for t in terms)


def list_to_text(x):
    if isinstance(x, list):
        return " ".join([str(i) for i in x if isinstance(i, str)])
    if isinstance(x, str):
        return x
    return ""


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    cleaned = text
    for ch in [" ", "\t", "\n", "，", "。", "；", ";", "、", ":", "：", ",", "(", ")", "（", "）"]:
        cleaned = cleaned.replace(ch, "")
    return cleaned


def count_term_hits(text: str, terms: List[str]) -> int:
    return sum(1 for t in terms if t in text)


def is_coarse_region(regions: List[str]) -> bool:
    if not regions:
        return True
    if len(regions) > 1:
        return False
    r = str(regions[0])
    return any(t in r for t in COARSE_REGION_TERMS)


def is_template_uncertainty(text: str) -> bool:
    return any(t in text for t in TEMPLATE_UNCERTAINTY_TERMS)


def is_mechanical_raw_desc(raw_desc: str, findings: List[str]) -> bool:
    if not raw_desc or not findings:
        return False
    raw_n = normalize_text(raw_desc)
    joined_variants = [
        "".join(findings),
        "；".join(findings),
        "。".join(findings),
        "，".join(findings),
    ]
    return any(raw_n == normalize_text(v) for v in joined_variants)


def is_complex_original(original: str) -> bool:
    positive_hits = count_term_hits(original, POSITIVE_TERMS)
    complex_hits = count_term_hits(original, COMPLEX_CASE_TERMS)
    return positive_hits >= 2 or complex_hits >= 2


def validate_structure(td: Dict[str, Any]) -> List[str]:
    errs = []
    for k in REQUIRED_FIELDS:
        if k not in td:
            errs.append(f"missing_field:{k}")
    if not isinstance(td.get("anatomy", []), list):
        errs.append("bad_type:anatomy")
    if not isinstance(td.get("visible_findings", []), list):
        errs.append("bad_type:visible_findings")
    if not isinstance(td.get("possible_abnormal_regions", []), list):
        errs.append("bad_type:possible_abnormal_regions")
    if not isinstance(td.get("image_quality", ""), str):
        errs.append("bad_type:image_quality")
    if not isinstance(td.get("uncertainty", ""), str):
        errs.append("bad_type:uncertainty")
    if not isinstance(td.get("raw_description", ""), str):
        errs.append("bad_type:raw_description")
    return errs


def findings_contain_negative_only(findings: List[str]) -> bool:
    if not findings:
        return False
    joined = " ".join(findings)
    return contains_any(joined, NEGATIVE_FINDING_TERMS)


def count_missing_terms(original: str, teacher_text: str, terms: List[str]) -> int:
    hits = 0
    for t in terms:
        if t in original and t not in teacher_text:
            hits += 1
    return hits


def judge_sample(row: Dict[str, Any]) -> Dict[str, Any]:
    td = row.get("teacher_draft", {})
    original = row.get("original_report", "") or ""

    notes = []
    hard_reject = []
    soft_cap_b = []

    structure_errs = validate_structure(td)
    if structure_errs:
        hard_reject.extend(structure_errs)

    anatomy_text = list_to_text(td.get("anatomy", []))
    findings = td.get("visible_findings", []) if isinstance(td.get("visible_findings", []), list) else []
    finding_text = list_to_text(findings)
    regions = td.get("possible_abnormal_regions", []) if isinstance(td.get("possible_abnormal_regions", []), list) else []
    region_text = list_to_text(regions)
    uncertainty_text = td.get("uncertainty", "") if isinstance(td.get("uncertainty", ""), str) else ""
    raw_desc = td.get("raw_description", "") if isinstance(td.get("raw_description", ""), str) else ""
    teacher_text = " ".join([anatomy_text, finding_text, region_text, uncertainty_text, raw_desc])

    if contains_any(teacher_text, HIGH_RISK_ORGANS) and not contains_any(original, HIGH_RISK_ORGANS):
        hard_reject.append("unsupported_organ_hallucination")
    if contains_any(teacher_text, UPGRADE_TERMS) and not contains_any(original, UPGRADE_TERMS):
        hard_reject.append("lesion_upgrade_without_support")

    original_has_positive = contains_any(original, POSITIVE_TERMS)
    teacher_has_positive = contains_any(teacher_text, POSITIVE_TERMS)
    if original_has_positive and not teacher_has_positive:
        hard_reject.append("positive_case_washed_out")

    original_complex = is_complex_original(original)
    score = 100

    preserved = 0
    for t in POSITIVE_TERMS:
        if t in original and t in teacher_text:
            preserved += 1

    if original_has_positive:
        if preserved == 0:
            score -= 25
            notes.append("no_key_positive_pattern_preserved")
        elif preserved == 1:
            score -= 10
            notes.append("only_partial_positive_pattern_preserved")

    if len(findings) == 0:
        if original_complex:
            hard_reject.append("complex_case_empty_findings")
        else:
            soft_cap_b.append("empty_findings_cap_b")
            score -= 8
            notes.append("too_sparse")

    if len(findings) == 1 and is_coarse_region(regions):
        soft_cap_b.append("single_finding_coarse_region_cap_b")

    if is_template_uncertainty(uncertainty_text):
        score -= 3
        notes.append("template_uncertainty_soft_penalty")
    if is_mechanical_raw_desc(raw_desc, findings):
        score -= 2
        notes.append("mechanical_raw_description_soft_penalty")

    if findings and ("未见明确异常征象" in uncertainty_text):
        score -= 20
        notes.append("uncertainty_conflicts_with_findings")
        if original_complex:
            soft_cap_b.append("conflict_uncertainty_cap_b")

    if len(findings) > 0 and len(regions) == 0:
        score -= 15
        notes.append("findings_without_regions")

    if original_complex and preserved <= 1:
        soft_cap_b.append("complex_case_under_preserved_cap_b")
        score -= 10
        notes.append("complex_case_under_preserved")

    # ===== v3 新规则 1：病灶实体主语漏保 =====
    missing_entity_hits = count_missing_terms(original, teacher_text, LESION_ENTITY_TERMS)
    if missing_entity_hits > 0:
        soft_cap_b.append("lesion_entity_missing_cap_b")
        score -= min(18, 8 + 4 * missing_entity_hits)
        notes.append(f"lesion_entity_missing:{missing_entity_hits}")

    # ===== v3 新规则 2：关键结构征象漏保 =====
    missing_structure_hits = count_missing_terms(original, teacher_text, CRITICAL_STRUCTURE_TERMS)
    if missing_structure_hits > 0:
        soft_cap_b.append("critical_structure_missing_cap_b")
        score -= min(18, 8 + 3 * missing_structure_hits)
        notes.append(f"critical_structure_missing:{missing_structure_hits}")

    # ===== v3 新规则 3：visible_findings 被正常否定句污染 =====
    if findings_contain_negative_only(findings):
        score -= 8
        notes.append("negative_statement_in_findings")
        if any(not contains_any(str(f), NEGATIVE_FINDING_TERMS) for f in findings):
            soft_cap_b.append("negative_finding_pollution_cap_b")

    # ===== v3 新规则 4：原文有具体部位，但 region 仍然过粗 =====
    if contains_any(original, SPECIFIC_REGION_TERMS) and is_coarse_region(regions):
        soft_cap_b.append("specific_region_lost_cap_b")
        score -= 8
        notes.append("specific_region_lost")

    score = max(0, min(100, score))

    if hard_reject:
        level = "C"
    else:
        if score >= 90 and not soft_cap_b:
            level = "A"
        elif score >= 65:
            level = "B"
        else:
            level = "C"

    return {
        "teacher_level": level,
        "judge_score": score,
        "judge_notes": list(dict.fromkeys(hard_reject + soft_cap_b + notes))
    }


def main():
    rows = load_jsonl(INPUT_JSONL)
    out_all = []
    A, B, C = [], [], []

    for row in rows:
        result = judge_sample(row)
        merged = dict(row)
        merged.update(result)
        out_all.append(merged)
        if result["teacher_level"] == "A":
            A.append(merged)
        elif result["teacher_level"] == "B":
            B.append(merged)
        else:
            C.append(merged)

    for path, subset in [(OUT_ALL, out_all), (OUT_A, A), (OUT_B, B), (OUT_C, C)]:
        with open(path, "w", encoding="utf-8") as f:
            for row in subset:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"all={len(out_all)} A={len(A)} B={len(B)} C={len(C)}")


if __name__ == "__main__":
    main()
