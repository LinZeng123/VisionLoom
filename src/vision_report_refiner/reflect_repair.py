import argparse
import json
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from .retriever import PelvicMRIRAGRetriever
except ImportError:  # pragma: no cover - allows direct script execution
    from retriever import PelvicMRIRAGRetriever

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers import __version__ as TRANSFORMERS_VERSION
    import torch
except Exception:  # pragma: no cover
    AutoModelForCausalLM = None
    AutoTokenizer = None
    TRANSFORMERS_VERSION = "unknown"
    torch = None


REPO_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = REPO_ROOT.parents[1]
DEFAULT_INPUT = "outputs/draft_stage1.jsonl"
DEFAULT_OUTPUT = "outputs/draft_stage2_refined.jsonl"
DEFAULT_KB = str(PROJECT_ROOT / "examples" / "knowledge_base.example.json")
DEFAULT_7B_PATH = "Qwen/Qwen2.5-7B-Instruct"

STRUCTURED_KEYS = [
    "anatomy",
    "visible_findings",
    "possible_abnormal_regions",
    "image_quality",
    "uncertainty",
    "raw_description",
]

TEMPLATE_PHRASE_PATTERNS = [
    "未见明显异常信号灶",
    "膀胱充盈尚可",
    "当前切片下所见异常主要基于当前可见层面",
    "宫颈后唇见团块状软组织肿块",
    "宫颈前唇见团块状软组织肿块",
    "宫颈基质环低信号破坏、中断",
]

NEGATIVE_FINDING_PATTERNS = [
    "未见明显异常",
    "未见明确异常",
    "未见明显受累",
    "余未见明确异常",
    "未见明显信号灶",
]

GENERIC_REGION_HINTS = ["区域", "部位"]

REGION_TO_FINDING_HINTS = {
    "宫颈后唇": ["后唇", "宫颈后唇"],
    "宫颈前唇": ["前唇", "宫颈前唇"],
    "宫颈管": ["宫颈管"],
    "宫颈基质环": ["基质环", "宫颈基质环"],
    "宫颈外口": ["外口", "宫颈外口"],
    "宫颈区域": ["宫颈"],
    "子宫内膜": ["内膜", "子宫内膜"],
    "阴道": ["阴道", "阴道壁"],
    "膀胱": ["膀胱"],
    "子宫肌层": ["肌层", "子宫肌层"],
    "子宫": ["子宫", "宫体"],
}


def normalize_space(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def normalize_list_text(value: Any) -> List[str]:
    if isinstance(value, list):
        return [normalize_space(v) for v in value if normalize_space(v)]
    if isinstance(value, str):
        value = normalize_space(value)
        return [value] if value else []
    return []


def join_text(parts: Sequence[str]) -> str:
    return "；".join([normalize_space(x) for x in parts if normalize_space(x)])


def dedupe_keep_order(items: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for item in items:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


def issue_signature(issue: Dict[str, Any]) -> Tuple[str, str, str]:
    return (
        str(issue.get("type", "")),
        str(issue.get("where", "")),
        str(issue.get("message", "")),
    )


def merge_issue_lists(rule_issues: Sequence[Dict[str, Any]], llm_issues: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    seen = set()
    for issue in list(rule_issues) + list(llm_issues):
        sig = issue_signature(issue)
        if sig in seen:
            continue
        merged.append(issue)
        seen.add(sig)
    return merged


@dataclass
class Issue:
    issue_type: str
    severity: str
    where: str
    message: str
    suggestion: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "type": self.issue_type,
            "severity": self.severity,
            "where": self.where,
            "message": self.message,
            "suggestion": self.suggestion,
        }


class DraftRouter:
    def route(self, draft: Dict[str, Any]) -> Dict[str, Any]:
        findings = normalize_list_text(draft.get("visible_findings"))
        regions = normalize_list_text(draft.get("possible_abnormal_regions"))
        template_hits = sum(
            1 for finding in findings for phrase in TEMPLATE_PHRASE_PATTERNS if phrase in finding
        )
        complexity = "high" if len(findings) >= 4 or len(regions) >= 5 else "medium"
        if template_hits >= 2:
            complexity = "high"
        return {
            "task": "pelvic_mri_structured_repair",
            "mode": "rule_reflect_plus_7b_reflect_plus_7b_rewrite",
            "flags": [
                "template_check",
                "region_anchor_check",
                "negative_pollution_check",
                "raw_alignment_check",
            ],
            "complexity": complexity,
            "template_hits": template_hits,
        }


class RuleReflector:
    def reflect(self, draft: Dict[str, Any], sanity_flags: Sequence[str]) -> List[Issue]:
        issues: List[Issue] = []
        findings = normalize_list_text(draft.get("visible_findings"))
        regions = normalize_list_text(draft.get("possible_abnormal_regions"))
        anatomy = normalize_list_text(draft.get("anatomy"))
        raw_description = normalize_space(draft.get("raw_description", ""))
        uncertainty = normalize_space(draft.get("uncertainty", ""))

        for idx, finding in enumerate(findings):
            if any(pattern in finding for pattern in NEGATIVE_FINDING_PATTERNS):
                issues.append(
                    Issue(
                        issue_type="negative_pollution",
                        severity="medium",
                        where=f"visible_findings[{idx}]",
                        message="可见征象中包含偏阴性或泛化描述，容易降低草稿信息密度。",
                        suggestion="若该句不直接支撑异常判断，优先删除或转移到 uncertainty/image_quality。",
                    )
                )

        for region in regions:
            hints = REGION_TO_FINDING_HINTS.get(region, [region])
            anchored = any(any(h in finding for h in hints) for finding in findings)
            if (not anchored) and any(generic in region for generic in GENERIC_REGION_HINTS):
                issues.append(
                    Issue(
                        issue_type="generic_region",
                        severity="low",
                        where="possible_abnormal_regions",
                        message=f"区域 `{region}` 过泛，缺少更具体的影像锚点。",
                        suggestion="若没有明确部位证据，可删除泛化区域或替换为更具体部位。",
                    )
                )
            elif (not anchored) and region not in anatomy:
                issues.append(
                    Issue(
                        issue_type="unanchored_region",
                        severity="medium",
                        where="possible_abnormal_regions",
                        message=f"区域 `{region}` 未被 visible_findings 明确支撑。",
                        suggestion="仅保留能被征象直接支撑的区域。",
                    )
                )

        template_hits = [
            phrase for finding in findings for phrase in TEMPLATE_PHRASE_PATTERNS if phrase in finding
        ]
        if len(template_hits) >= 2:
            issues.append(
                Issue(
                    issue_type="template_overuse",
                    severity="medium",
                    where="visible_findings/raw_description",
                    message="草稿存在较强模板短语复用，后续修正时应优先改写为病例特异表达。",
                    suggestion="保留核心影像征象，压缩固定尾句和高频套话。",
                )
            )

        if "raw_description_aligned_to_findings" not in sanity_flags:
            issues.append(
                Issue(
                    issue_type="raw_misalignment",
                    severity="medium",
                    where="raw_description",
                    message="raw_description 与 structured findings 可能未严格对齐。",
                    suggestion="按 visible_findings 重新串联 raw_description。",
                )
            )

        if raw_description:
            joined_findings = join_text(findings)
            if joined_findings and raw_description != joined_findings and len(findings) <= 2:
                issues.append(
                    Issue(
                        issue_type="style_inconsistency",
                        severity="low",
                        where="raw_description",
                        message="raw_description 与 findings 存在表达风格差异，可能影响后续统一修正。",
                        suggestion="尽量让 raw_description 只保留对 findings 的凝练重写。",
                    )
                )

        if uncertainty and any(phrase in uncertainty for phrase in ["当前切片下", "仍需结合连续层面"]):
            issues.append(
                Issue(
                    issue_type="uncertainty_template",
                    severity="low",
                    where="uncertainty",
                    message="uncertainty 仍带常见模板句，可在后处理阶段统一保留或压缩。",
                    suggestion="保留谨慎语气，但避免与具体征象重复。",
                )
            )

        if not findings:
            issues.append(
                Issue(
                    issue_type="empty_finding",
                    severity="high",
                    where="visible_findings",
                    message="草稿缺少核心可见征象，难以支撑后续修正。",
                    suggestion="该条需要回退到上游重新生成。",
                )
            )

        return issues


class RuleRepairer:
    def repair(self, draft: Dict[str, Any], issues: Sequence[Issue]) -> Tuple[Dict[str, Any], List[str]]:
        repaired = deepcopy(draft)
        notes: List[str] = []

        findings = normalize_list_text(repaired.get("visible_findings"))
        regions = normalize_list_text(repaired.get("possible_abnormal_regions"))
        anatomy = normalize_list_text(repaired.get("anatomy"))

        cleaned_findings = []
        for finding in findings:
            if any(pattern in finding for pattern in NEGATIVE_FINDING_PATTERNS):
                notes.append(f"移除阴性/泛化 finding: {finding}")
                continue
            cleaned_findings.append(finding)
        findings = dedupe_keep_order(cleaned_findings)

        cleaned_regions = []
        for region in regions:
            hints = REGION_TO_FINDING_HINTS.get(region, [region])
            anchored = any(any(h in finding for h in hints) for finding in findings)
            if anchored or region in anatomy:
                cleaned_regions.append(region)
                continue
            if any(generic in region for generic in GENERIC_REGION_HINTS):
                notes.append(f"移除泛化 region: {region}")
                continue
            cleaned_regions.append(region)
        regions = dedupe_keep_order(cleaned_regions)

        if "子宫内膜" not in anatomy and any("内膜" in finding for finding in findings):
            anatomy.append("子宫内膜")
            notes.append("根据 findings 补充 anatomy: 子宫内膜")
        if "阴道" not in anatomy and any("阴道" in finding for finding in findings):
            anatomy.append("阴道")
            notes.append("根据 findings 补充 anatomy: 阴道")

        raw_description = join_text(findings)
        if raw_description:
            repaired["raw_description"] = raw_description + "。"

        repaired["visible_findings"] = findings
        repaired["possible_abnormal_regions"] = regions
        repaired["anatomy"] = dedupe_keep_order(anatomy)
        repaired["image_quality"] = normalize_space(repaired.get("image_quality", "")) or "图像清晰度尚可。"
        repaired["uncertainty"] = normalize_space(repaired.get("uncertainty", ""))
        return repaired, notes


class LocalLLMBackend:
    def __init__(
        self,
        model_path: str,
        device_map: str = "auto",
        max_new_tokens: int = 1024,
    ):
        if AutoTokenizer is None or AutoModelForCausalLM is None or torch is None:
            raise RuntimeError("transformers/torch unavailable, cannot use local llm backend.")

        if not Path(model_path).exists():
            raise FileNotFoundError(f"Local LLM model path not found: {model_path}")

        dtype = None
        if torch.cuda.is_available():
            if torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16
            else:
                dtype = torch.float16

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=dtype,
                device_map=device_map,
                trust_remote_code=True,
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to load the local 7B model. "
                f"Current transformers version is {TRANSFORMERS_VERSION}. "
                "Qwen2.5-7B-Instruct typically needs a newer transformers release "
                "(the local config declares 4.43.1). "
                "Please upgrade transformers in the runtime environment, then rerun the script."
            ) from exc
        self.max_new_tokens = max_new_tokens

    def _input_device(self):
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def generate_json(self, system_prompt: str, user_prompt: str) -> Optional[Dict[str, Any]]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        if hasattr(self.tokenizer, "apply_chat_template"):
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            text = f"{system_prompt}\n\n{user_prompt}"

        inputs = self.tokenizer(text, return_tensors="pt").to(self._input_device())
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        generated = output_ids[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        return extract_first_json(text)


def extract_first_json(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except Exception:
        return None


def build_reflect_prompt(
    case_id: str,
    draft: Dict[str, Any],
    route: Dict[str, Any],
    retrieved_rules: Sequence[Dict[str, Any]],
    rule_issues: Sequence[Issue],
) -> Tuple[str, str]:
    kb_lines = []
    for item in retrieved_rules:
        kb_lines.append(
            f"- [{item.get('category')}] {item.get('feature_name')}: {item.get('repair_instruction')}"
        )

    rule_lines = []
    for issue in rule_issues:
        rule_lines.append(
            f"- {issue.issue_type} @ {issue.where}: {issue.message} -> {issue.suggestion}"
        )

    system_prompt = (
        "你是盆腔MRI结构化草稿的高级质控专家。"
        "请结合规则问题和外部知识，对草稿做第二层反思。"
        "重点检查：1. 是否有不被证据支持的异常；2. 是否遗漏已出现的重要部位和征象；"
        "3. 是否存在模板化误判；4. raw_description 是否准确概括 structured fields。"
        "不要发明新的病灶。"
        "输出必须是严格 JSON，格式为 "
        '{"issues":[{"type":"","severity":"","where":"","message":"","suggestion":""}],'
        '"decision":"accept_or_repair","summary":"","rewrite_focus":[""]}'
    )

    user_prompt = (
        f"病例ID: {case_id}\n"
        f"route: {json.dumps(route, ensure_ascii=False)}\n"
        f"draft: {json.dumps(draft, ensure_ascii=False)}\n"
        "检索到的知识约束:\n"
        + ("\n".join(kb_lines) if kb_lines else "- 无")
        + "\n规则反思发现的问题:\n"
        + ("\n".join(rule_lines) if rule_lines else "- 无")
        + "\n请输出第二层反思结果。"
    )
    return system_prompt, user_prompt


def build_repair_prompt(
    case_id: str,
    original_draft: Dict[str, Any],
    rule_repaired_draft: Dict[str, Any],
    retrieved_rules: Sequence[Dict[str, Any]],
    issues: Sequence[Dict[str, Any]],
) -> Tuple[str, str]:
    kb_lines = []
    for item in retrieved_rules:
        kb_lines.append(
            f"- [{item.get('category')}] {item.get('feature_name')}: {item.get('repair_instruction')}"
        )

    system_prompt = (
        "你是盆腔MRI结构化报告修正器。"
        "请基于原始草稿、规则修正版、问题列表和知识约束，输出一个更可靠的结构化结果，并额外写一段更自然的中文报告草稿。"
        "严格要求："
        "1. 不得虚构图像中未出现的病灶；"
        "2. 可删除无依据模板句；"
        "3. 若信息不足，宁可保守，不做确定性过度判断；"
        "4. structured_repair 必须包含 anatomy, visible_findings, possible_abnormal_regions, image_quality, uncertainty, raw_description 六个字段；"
        "5. raw_description 是对结构化字段的凝练串联，不要直接复制 issues。"
        "输出必须是严格 JSON，格式为 "
        '{"structured_repair":{"anatomy":[],"visible_findings":[],"possible_abnormal_regions":[],"image_quality":"","uncertainty":"","raw_description":""},'
        '"report_rewrite":"","repair_summary":""}'
    )

    user_prompt = (
        f"病例ID: {case_id}\n"
        f"原始草稿: {json.dumps(original_draft, ensure_ascii=False)}\n"
        f"规则修正版: {json.dumps(rule_repaired_draft, ensure_ascii=False)}\n"
        f"issues: {json.dumps(list(issues), ensure_ascii=False)}\n"
        "知识约束:\n"
        + ("\n".join(kb_lines) if kb_lines else "- 无")
        + "\n请输出最终修正后的 JSON。"
    )
    return system_prompt, user_prompt


def ensure_structured_schema(candidate: Dict[str, Any], fallback: Dict[str, Any]) -> Dict[str, Any]:
    repaired = deepcopy(fallback)
    for key in STRUCTURED_KEYS:
        if key in candidate:
            repaired[key] = candidate[key]

    repaired["anatomy"] = dedupe_keep_order(normalize_list_text(repaired.get("anatomy")))
    repaired["visible_findings"] = dedupe_keep_order(normalize_list_text(repaired.get("visible_findings")))
    repaired["possible_abnormal_regions"] = dedupe_keep_order(
        normalize_list_text(repaired.get("possible_abnormal_regions"))
    )
    repaired["image_quality"] = normalize_space(repaired.get("image_quality", "")) or "图像清晰度尚可。"
    repaired["uncertainty"] = normalize_space(repaired.get("uncertainty", ""))

    raw_description = repaired.get("raw_description", "")
    if isinstance(raw_description, list):
        raw_description = join_text(raw_description)
    raw_description = normalize_space(raw_description)
    if raw_description and not raw_description.endswith(("。", "；")):
        raw_description = raw_description + "。"
    repaired["raw_description"] = raw_description
    return repaired


def extract_repair_payload(llm_repair: Optional[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], str, str]:
    if not llm_repair:
        return None, "", ""

    structured = llm_repair.get("structured_repair")
    if not isinstance(structured, dict):
        if any(key in llm_repair for key in STRUCTURED_KEYS):
            structured = {key: llm_repair.get(key) for key in STRUCTURED_KEYS}
        else:
            structured = None

    report_rewrite = normalize_space(llm_repair.get("report_rewrite", ""))
    repair_summary = normalize_space(llm_repair.get("repair_summary", ""))
    return structured, report_rewrite, repair_summary


def build_llm_backend(args: argparse.Namespace) -> Optional[LocalLLMBackend]:
    if args.backend == "none":
        return None

    model_path = normalize_space(args.llm_model_path)
    if not model_path:
        default_path = Path(DEFAULT_7B_PATH)
        if default_path.exists():
            model_path = str(default_path)

    if args.backend in {"local", "auto"}:
        if not model_path:
            if args.backend == "auto":
                return None
            raise ValueError("--llm-model-path is required when --backend local and no default 7B path exists")
        return LocalLLMBackend(
            model_path=model_path,
            device_map=args.device_map,
            max_new_tokens=args.llm_max_new_tokens,
        )

    raise ValueError(f"Unsupported backend: {args.backend}")


def process_row(
    row: Dict[str, Any],
    router: DraftRouter,
    retriever: PelvicMRIRAGRetriever,
    reflector: RuleReflector,
    repairer: RuleRepairer,
    llm_backend: Optional[LocalLLMBackend],
    top_k_rules: int,
) -> Dict[str, Any]:
    original_draft = deepcopy(row.get("draft_3b_sanitized") or {})
    route = router.route(original_draft)
    rule_issues = reflector.reflect(original_draft, row.get("sanity_flags", []))
    retrieved_rules = retriever.retrieve(
        original_draft,
        verifier_flags=[issue.issue_type for issue in rule_issues],
        top_k=top_k_rules,
    )

    llm_reflect = None
    llm_reflect_issues: List[Dict[str, Any]] = []
    if llm_backend is not None:
        reflect_system_prompt, reflect_user_prompt = build_reflect_prompt(
            row.get("id", ""),
            original_draft,
            route,
            retrieved_rules,
            rule_issues,
        )
        llm_reflect = llm_backend.generate_json(reflect_system_prompt, reflect_user_prompt)
        if llm_reflect and isinstance(llm_reflect.get("issues"), list):
            for issue in llm_reflect["issues"]:
                if isinstance(issue, dict) and issue.get("type") and issue.get("message"):
                    llm_reflect_issues.append(
                        {
                            "type": issue.get("type", "llm_issue"),
                            "severity": issue.get("severity", "medium"),
                            "where": issue.get("where", "unknown"),
                            "message": issue.get("message", ""),
                            "suggestion": issue.get("suggestion", ""),
                        }
                    )

    rule_issue_dicts = [issue.to_dict() for issue in rule_issues]
    final_issues = merge_issue_lists(rule_issue_dicts, llm_reflect_issues)

    rule_repaired_draft, repair_notes = repairer.repair(original_draft, rule_issues)
    repaired_final = deepcopy(rule_repaired_draft)
    llm_repair = None
    llm_repair_summary = ""
    llm_report_rewrite = repaired_final.get("raw_description", "")

    if llm_backend is not None:
        repair_system_prompt, repair_user_prompt = build_repair_prompt(
            row.get("id", ""),
            original_draft,
            rule_repaired_draft,
            retrieved_rules,
            final_issues,
        )
        llm_repair = llm_backend.generate_json(repair_system_prompt, repair_user_prompt)
        structured_candidate, report_rewrite, repair_summary = extract_repair_payload(llm_repair)
        if structured_candidate:
            repaired_final = ensure_structured_schema(structured_candidate, rule_repaired_draft)
        if report_rewrite:
            llm_report_rewrite = report_rewrite
        llm_repair_summary = repair_summary

    output = deepcopy(row)
    output["stage2_route"] = route
    output["stage2_retrieved_rules"] = [
        {
            "id": item.get("id", ""),
            "category": item.get("category", ""),
            "feature_name": item.get("feature_name", ""),
            "repair_instruction": item.get("repair_instruction", ""),
            "score": item.get("_score", 0),
        }
        for item in retrieved_rules
    ]
    output["stage2_rule_issues"] = rule_issue_dicts
    output["stage2_llm_reflect"] = llm_reflect
    output["stage2_final_issues"] = final_issues
    output["stage2_rule_repair_notes"] = repair_notes
    output["stage2_llm_repair"] = llm_repair
    output["stage2_llm_repair_summary"] = llm_repair_summary
    output["stage2_report_rewrite"] = llm_report_rewrite
    output["draft_7b_reflected"] = repaired_final
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rule reflect + 7B reflect + 7B rewrite for pelvic MRI drafts.")
    parser.add_argument("--input-jsonl", default=DEFAULT_INPUT)
    parser.add_argument("--output-jsonl", default=DEFAULT_OUTPUT)
    parser.add_argument("--kb-path", default=DEFAULT_KB)
    parser.add_argument("--backend", choices=["none", "local", "auto"], default="auto")
    parser.add_argument("--llm-model-path", default=DEFAULT_7B_PATH)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--llm-max-new-tokens", type=int, default=1024)
    parser.add_argument("--top-k-rules", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_jsonl)
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    router = DraftRouter()
    retriever = PelvicMRIRAGRetriever(kb_path=args.kb_path)
    reflector = RuleReflector()
    repairer = RuleRepairer()
    llm_backend = build_llm_backend(args)

    processed = 0
    with input_path.open("r", encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            output = process_row(
                row=row,
                router=router,
                retriever=retriever,
                reflector=reflector,
                repairer=repairer,
                llm_backend=llm_backend,
                top_k_rules=args.top_k_rules,
            )
            fout.write(json.dumps(output, ensure_ascii=False) + "\n")
            processed += 1
            if args.limit and processed >= args.limit:
                break

    print(f"Processed {processed} rows -> {output_path}")


if __name__ == "__main__":
    main()
