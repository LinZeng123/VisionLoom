import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


BASE_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_ADAPTER_PATH = Path("checkpoints/lora-adapter")
DEFAULT_IMAGE_ROOT = Path("examples/images")
DEFAULT_INPUT_JSON = Path("examples/synthetic_samples.json")
DEFAULT_OUTPUT_JSONL = Path("outputs/draft_stage1.jsonl")

DEFAULT_INPUT_SPLIT = "all"
DEFAULT_NUM_SAMPLES = 0
DEFAULT_START_INDEX = 0
DEFAULT_MAX_NEW_TOKENS = 384
DEFAULT_RETRY_TIMES = 2
DEFAULT_DECODE_PRESET = "sample_low"
DEFAULT_SAMPLE_CANDIDATES = 3

REQUIRED_KEYS = [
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

DECODE_PRESETS: Dict[str, Dict[str, Any]] = {
    "greedy": {
        "do_sample": False,
        "repetition_penalty": 1.0,
    },
    "sample_low": {
        "do_sample": True,
        "temperature": 0.35,
        "top_p": 0.90,
        "repetition_penalty": 1.05,
    },
    "sample_diverse": {
        "do_sample": True,
        "temperature": 0.55,
        "top_p": 0.95,
        "repetition_penalty": 1.08,
    },
}

SYSTEM_PROMPT = (
    "你是一个盆腔MRI影像观察助手。"
    "你的任务不是生成最终医学报告，也不是下诊断，而是根据给定图像生成可供后续文本模型修订的结构化草稿。"
    "必须遵守以下规则："
    "1. 只输出一个JSON对象，不要输出解释、前后缀、Markdown或代码块。"
    "2. JSON只能包含以下6个键，且键名必须完全一致："
    "anatomy, visible_findings, possible_abnormal_regions, image_quality, uncertainty, raw_description。"
    "3. 不要臆测病理类型、分期、病因、治疗建议。"
    "4. 只能写图像中相对明确可见的结构和征象；不清楚时使用保守表达，不要补全。"
    "5. 不要把未见明显异常、正常、完整等大段阴性描述写进visible_findings。"
    "6. visible_findings只保留阳性、弱阳性、边界可疑但值得保留的征象。"
    "7. possible_abnormal_regions只写可能异常所在部位，不写明显正常部位。"
    "8. raw_description只能重组visible_findings中已有信息，不能新增信息。"
    "9. anatomy是字符串数组，写图像中明确涉及的解剖/结构名。"
    "10. visible_findings是字符串数组，每条尽量短，一条只表达一个局部征象或同一区域的一组紧密相关征象。"
    "11. possible_abnormal_regions是字符串数组，只写部位名，不写完整句。"
    "12. image_quality是一个简短字符串，只描述图像清晰度或膀胱充盈等观察条件。"
    "13. uncertainty是一个简短字符串，只表达当前切片有限、范围仍需结合连续层面判断这类保守不确定性。"
    "14. 如果某结构没有明确异常，不要为了凑字段而编造异常。"
    "15. 输出必须是合法JSON。"
)

USER_PROMPT = (
    "请根据这3张盆腔MRI图像，生成结构化草稿。"
    "输出要求：只输出JSON；不要输出最终报告；不要输出诊断结论；不要输出分期；不要解释原因。"
    "输出格式如下："
    '{"anatomy": ["..."], "visible_findings": ["..."], "possible_abnormal_regions": ["..."], '
    '"image_quality": "...", "uncertainty": "...", "raw_description": "..."}'
)

NEGATIVE_PATTERNS = [
    "未见明显异常",
    "未见异常",
    "无明显异常",
    "未见明显肿块",
    "未见明显受侵",
    "未见明显浸润",
    "壁不厚",
    "壁光滑",
    "基质环完整",
    "基质环尚完整",
    "浆膜面完整",
]

DEFAULT_IMAGE_QUALITY = "图像清晰度尚可。"
DEFAULT_UNCERTAINTY = "当前切片下所见异常主要基于当前可见层面，具体范围仍需结合连续层面综合判断。"

REGION_KEYWORDS: Dict[str, List[str]] = {
    "宫颈基质环": ["基质环"],
    "宫颈后唇": ["后唇"],
    "宫颈前唇": ["前唇"],
    "宫颈管": ["宫颈管", "宫颈内口", "宫颈外口", "管内"],
    "宫颈外口": ["外口"],
    "宫颈区域": ["宫颈"],
    "阴道穹窿": ["穹窿"],
    "阴道": ["阴道"],
    "结合带": ["结合带"],
    "子宫肌层": ["肌层", "肌壁", "肌壁间"],
    "子宫内膜": ["内膜", "宫腔"],
    "膀胱": ["膀胱"],
}

ANATOMY_CANDIDATES = [
    "宫颈基质环",
    "结合带",
    "子宫内膜",
    "宫腔",
    "子宫肌层",
    "子宫",
    "宫颈",
    "宫颈管",
    "宫颈内口",
    "宫颈外口",
    "膀胱",
    "阴道",
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate structured MRI drafts with safer decoding presets.")
    parser.add_argument("--adapter-path", type=Path, default=DEFAULT_ADAPTER_PATH)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--input-json", type=Path, default=DEFAULT_INPUT_JSON)
    parser.add_argument("--input-split", type=str, choices=["all", "train", "val", "test"], default=DEFAULT_INPUT_SPLIT)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUTPUT_JSONL)
    parser.add_argument("--num-samples", type=int, default=DEFAULT_NUM_SAMPLES)
    parser.add_argument("--start-index", type=int, default=DEFAULT_START_INDEX)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--retry-times", type=int, default=DEFAULT_RETRY_TIMES)
    parser.add_argument("--sample-candidates", type=int, default=DEFAULT_SAMPLE_CANDIDATES)
    parser.add_argument("--decode-preset", choices=sorted(DECODE_PRESETS), default=DEFAULT_DECODE_PRESET)
    parser.add_argument("--overwrite-output", action="store_true")
    return parser


def normalize_split_name(value: str) -> str:
    text = str(value).strip().lower()
    return text if text in {"train", "val", "test"} else "unknown"


def maybe_adjust_output_path_by_split(input_split: str, output_jsonl: Path) -> Path:
    """When output path is still the generic default, auto-route by split."""
    if output_jsonl != DEFAULT_OUTPUT_JSONL:
        return output_jsonl
    split = normalize_split_name(input_split)
    if split in {"train", "val", "test"}:
        return output_jsonl.parent / f"draft_621_{split}.jsonl"
    return output_jsonl


def normalize_images(row: Dict[str, Any], image_root: Path) -> List[str]:
    images = row.get("images")
    if isinstance(images, list) and images:
        raw_paths = [str(x) for x in images]
    else:
        image_path = row.get("image_path")
        if isinstance(image_path, list) and image_path:
            raw_paths = [str(x) for x in image_path]
        else:
            raise ValueError(f"样本缺少 images / image_path: {row}")

    normalized: List[str] = []
    for value in raw_paths:
        path = Path(value)
        if not path.is_absolute():
            path = image_root / path
        normalized.append(str(path))
    return normalized


def load_samples(input_json: Path, limit: int, start_index: int, split: str, image_root: Path) -> List[Dict[str, Any]]:
    if not input_json.exists():
        raise FileNotFoundError(f"输入文件不存在: {input_json}")

    with input_json.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        if split == "all":
            rows = []
            for key in ("train", "val", "test"):
                block = data.get(key, [])
                if isinstance(block, list):
                    rows.extend(block)
            if not rows:
                for value in data.values():
                    if isinstance(value, list):
                        rows.extend(value)
        else:
            rows = data.get(split, [])
            if not isinstance(rows, list):
                raise ValueError(f"在 {input_json.name} 中找不到 split={split!r} 的列表")
    else:
        raise ValueError("输入JSON格式不支持，只支持 list 或 {train/val/test} dict")

    selected = rows[start_index:] if limit <= 0 else rows[start_index : start_index + limit]
    samples: List[Dict[str, Any]] = []
    for index, row in enumerate(selected, start=start_index + 1):
        sample_id = str(row.get("id", f"case_{index:04d}")).strip()
        source_split = str(row.get("split", split if split != "all" else "unknown")).strip() or "unknown"
        samples.append(
            {
                "id": sample_id,
                "images": normalize_images(row, image_root),
                "source_split": source_split,
            }
        )
    return samples


def validate_split_purity(samples: List[Dict[str, Any]], requested_split: str) -> None:
    split = normalize_split_name(requested_split)
    if split not in {"train", "val", "test"}:
        return

    bad = [s for s in samples if normalize_split_name(s.get("source_split", "unknown")) != split]
    if not bad:
        return

    preview = ", ".join(
        f"{item.get('id', 'unknown')}:{item.get('source_split', 'unknown')}" for item in bad[:8]
    )
    raise ValueError(
        f"split纯度校验失败: 请求 split={split}，但样本中存在其他split。"
        f"\n示例: {preview}"
    )


def check_paths(samples: List[Dict[str, Any]]) -> None:
    missing: List[str] = []
    for sample in samples:
        for path in sample["images"]:
            if not Path(path).exists():
                missing.append(path)
    if missing:
        preview = "\n".join(f"  - {path}" for path in missing[:20])
        raise FileNotFoundError(f"存在无效图片路径:\n{preview}")


def make_sample_key(sample_id: str, source_split: str) -> str:
    return f"{normalize_split_name(source_split)}::{str(sample_id).strip()}"


def load_existing_ids(output_jsonl: Path) -> set:
    done_keys = set()
    if not output_jsonl.exists():
        return done_keys
    with output_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            sample_id = str(row.get("id", "")).strip()
            if not sample_id:
                continue
            source_split = str(row.get("source_split", "unknown"))
            done_keys.add(make_sample_key(sample_id=sample_id, source_split=source_split))
    return done_keys


def append_result(output_jsonl: Path, row: Dict[str, Any]) -> None:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_messages(image_paths: List[str], user_prompt: str) -> List[Dict[str, Any]]:
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [{"type": "text", "text": user_prompt}]
            + [{"type": "image", "image": image_path} for image_path in image_paths],
        },
    ]


def extract_json_text(full_text: str) -> str:
    text = full_text.strip()
    if text.startswith("```json"):
        text = text[len("```json") :].strip()
    if text.startswith("```"):
        text = text[len("```") :].strip()
    if text.endswith("```"):
        text = text[:-3].strip()

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        start = match.start()
        try:
            obj, _ = decoder.raw_decode(text[start:])
        except Exception:
            continue
        return json.dumps(obj, ensure_ascii=False)

    coarse_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if coarse_match:
        return coarse_match.group(0).strip()
    return text


def try_parse_json(text: str) -> Tuple[Any, str]:
    try:
        return json.loads(text), ""
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def ensure_list_of_str(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        items = []
        for item in value:
            normalized = str(item).strip()
            if normalized:
                items.append(normalized)
        return items
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        parts = re.split(r"[；;\n]+", text)
        return [part.strip(" ，。；;") for part in parts if part.strip(" ，。；;")]
    text = str(value).strip()
    return [text] if text else []


def ensure_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    text = str(value).strip()
    return text or default


def dedup_keep_order(items: List[str]) -> List[str]:
    seen = set()
    output = []
    for item in items:
        if item not in seen:
            seen.add(item)
            output.append(item)
    return output


def is_pure_negative_sentence(text: str) -> bool:
    sentence = text.strip()
    if not sentence:
        return True
    return any(pattern in sentence for pattern in NEGATIVE_PATTERNS)


def drop_negative_pollution(findings: List[str]) -> Tuple[List[str], List[str]]:
    clean: List[str] = []
    removed: List[str] = []
    for finding in findings:
        finding = finding.strip(" ，。；;")
        if not finding:
            continue
        if is_pure_negative_sentence(finding):
            removed.append(finding)
            continue
        clean.append(finding)
    return clean, removed


def rebuild_raw_description(findings: List[str]) -> str:
    normalized = [item.strip(" ，。；;") for item in findings if item.strip(" ，。；;")]
    if not normalized:
        return ""
    return "；".join(normalized) + "。"


def infer_regions_from_findings(findings: List[str]) -> List[str]:
    text = "；".join(findings)
    regions = []
    for region, keywords in REGION_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            regions.append(region)
    return dedup_keep_order(regions)


def filter_regions_by_findings(regions: List[str], findings: List[str]) -> Tuple[List[str], List[str]]:
    if not findings:
        return [], regions

    anchor_text = "；".join(findings)
    kept: List[str] = []
    removed: List[str] = []
    for region in regions:
        keywords = REGION_KEYWORDS.get(region, [region])
        if any(keyword in anchor_text for keyword in keywords):
            kept.append(region)
        else:
            removed.append(region)
    return dedup_keep_order(kept), removed


def sanitize_draft_fields(obj: Any) -> Tuple[Dict[str, Any], List[str]]:
    flags: List[str] = []
    if not isinstance(obj, dict):
        obj = {}
        flags.append("not_dict")

    draft = {key: obj.get(key) for key in REQUIRED_KEYS}
    draft["anatomy"] = dedup_keep_order(ensure_list_of_str(draft.get("anatomy")))
    draft["visible_findings"] = dedup_keep_order(ensure_list_of_str(draft.get("visible_findings")))
    draft["possible_abnormal_regions"] = dedup_keep_order(ensure_list_of_str(draft.get("possible_abnormal_regions")))
    draft["image_quality"] = ensure_str(draft.get("image_quality"), DEFAULT_IMAGE_QUALITY)
    draft["uncertainty"] = ensure_str(draft.get("uncertainty"), DEFAULT_UNCERTAINTY)
    draft["raw_description"] = ensure_str(draft.get("raw_description"), "")

    clean_findings, removed_negative = drop_negative_pollution(draft["visible_findings"])
    if removed_negative:
        flags.append("negative_pollution_visible_findings")
    draft["visible_findings"] = clean_findings

    if not draft["visible_findings"]:
        flags.append("empty_visible_findings")

    kept_regions, removed_regions = filter_regions_by_findings(
        draft["possible_abnormal_regions"], draft["visible_findings"]
    )
    if removed_regions:
        flags.append("region_unanchored_removed")

    inferred_regions = infer_regions_from_findings(draft["visible_findings"])
    merged_regions = dedup_keep_order(kept_regions + inferred_regions)
    if draft["visible_findings"] and not merged_regions:
        flags.append("empty_possible_regions_after_filter")
    draft["possible_abnormal_regions"] = merged_regions

    rebuilt_raw_description = rebuild_raw_description(draft["visible_findings"])
    if not draft["raw_description"]:
        draft["raw_description"] = rebuilt_raw_description
        if rebuilt_raw_description:
            flags.append("raw_description_rebuilt")
    elif rebuilt_raw_description and draft["raw_description"] != rebuilt_raw_description:
        draft["raw_description"] = rebuilt_raw_description
        flags.append("raw_description_aligned_to_findings")

    anchor_text = "；".join(
        draft["visible_findings"] + draft["possible_abnormal_regions"] + [draft["raw_description"]]
    )
    for anatomy in ANATOMY_CANDIDATES:
        if anatomy in anchor_text and anatomy not in draft["anatomy"]:
            draft["anatomy"].append(anatomy)
    draft["anatomy"] = dedup_keep_order(draft["anatomy"])
    if not draft["anatomy"]:
        flags.append("empty_anatomy")

    return draft, dedup_keep_order(flags)


def has_all_required_keys(obj: Any) -> Tuple[bool, List[str]]:
    if not isinstance(obj, dict):
        return False, list(REQUIRED_KEYS)
    missing = [key for key in REQUIRED_KEYS if key not in obj]
    return len(missing) == 0, missing


def score_draft_candidate(
    raw_output: str,
    parsed_json: Any,
    parse_error: str,
    sanitized_draft: Dict[str, Any],
    sanity_flags: List[str],
) -> Tuple[int, Dict[str, int]]:
    score = 0
    detail: Dict[str, int] = {}

    if not parse_error:
        score += 100
        detail["json_ok"] = 100
    else:
        detail["json_ok"] = 0

    schema_ok, missing_keys = has_all_required_keys(parsed_json)
    if schema_ok:
        score += 40
        detail["schema_ok"] = 40
    else:
        penalty = 10 * len(missing_keys)
        score -= penalty
        detail["schema_penalty"] = -penalty

    visible_findings = sanitized_draft.get("visible_findings", [])
    possible_regions = sanitized_draft.get("possible_abnormal_regions", [])
    anatomy = sanitized_draft.get("anatomy", [])
    raw_description = sanitized_draft.get("raw_description", "")

    finding_bonus = min(len(visible_findings), 4) * 12
    region_bonus = min(len(possible_regions), 4) * 6
    anatomy_bonus = min(len(anatomy), 6) * 2
    score += finding_bonus + region_bonus + anatomy_bonus
    detail["finding_bonus"] = finding_bonus
    detail["region_bonus"] = region_bonus
    detail["anatomy_bonus"] = anatomy_bonus

    if raw_description:
        score += 8
        detail["raw_description_bonus"] = 8

    if "empty_visible_findings" in sanity_flags:
        score -= 40
        detail["empty_visible_findings_penalty"] = -40
    if "negative_pollution_visible_findings" in sanity_flags:
        score -= 20
        detail["negative_pollution_penalty"] = -20
    if "region_unanchored_removed" in sanity_flags:
        score -= 8
        detail["region_unanchored_penalty"] = -8

    output_text = raw_output
    if isinstance(parsed_json, dict):
        output_text += " " + json.dumps(parsed_json, ensure_ascii=False)
    template_hits = sum(pattern in output_text for pattern in TEMPLATE_PHRASE_PATTERNS)
    if template_hits:
        template_penalty = template_hits * 6
        score -= template_penalty
        detail["template_penalty"] = -template_penalty

    return score, detail


def build_generation_kwargs(max_new_tokens: int, decode_preset: str) -> Dict[str, Any]:
    preset = DECODE_PRESETS[decode_preset]
    kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "use_cache": True,
        "do_sample": preset["do_sample"],
    }
    if preset["do_sample"]:
        kwargs["temperature"] = preset["temperature"]
        kwargs["top_p"] = preset["top_p"]
    if preset.get("repetition_penalty", 1.0) != 1.0:
        kwargs["repetition_penalty"] = preset["repetition_penalty"]
    return kwargs


def run_generation_once(
    model: PeftModel,
    processor: AutoProcessor,
    image_paths: List[str],
    user_prompt: str,
    decode_preset: str,
    max_new_tokens: int,
) -> str:
    messages = build_messages(image_paths, user_prompt)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )

    if torch.cuda.is_available():
        inputs = {key: value.to("cuda") for key, value in inputs.items()}

    generation_kwargs = build_generation_kwargs(max_new_tokens=max_new_tokens, decode_preset=decode_preset)

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, **generation_kwargs)

    input_token_len = inputs["input_ids"].shape[1]
    new_ids = generated_ids[:, input_token_len:]
    return processor.batch_decode(
        new_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]


def generate_best_of_n(
    model: PeftModel,
    processor: AutoProcessor,
    image_paths: List[str],
    user_prompt: str,
    decode_preset: str,
    max_new_tokens: int,
    sample_candidates: int,
) -> Dict[str, Any]:
    candidate_count = sample_candidates if DECODE_PRESETS[decode_preset]["do_sample"] else 1
    best_result: Dict[str, Any] = {}
    best_score: int | None = None

    for candidate_index in range(candidate_count):
        raw_output = run_generation_once(
            model=model,
            processor=processor,
            image_paths=image_paths,
            user_prompt=user_prompt,
            decode_preset=decode_preset,
            max_new_tokens=max_new_tokens,
        )
        extracted_json_text = extract_json_text(raw_output)
        parsed_json, parse_error = try_parse_json(extracted_json_text)
        sanitized_draft, sanity_flags = sanitize_draft_fields(parsed_json)
        candidate_score, candidate_score_detail = score_draft_candidate(
            raw_output=raw_output,
            parsed_json=parsed_json,
            parse_error=parse_error,
            sanitized_draft=sanitized_draft,
            sanity_flags=sanity_flags,
        )

        candidate_result = {
            "candidate_index": candidate_index,
            "raw_output": raw_output,
            "extracted_json_text": extracted_json_text,
            "parsed_json": parsed_json,
            "parse_error": parse_error,
            "sanitized_draft": sanitized_draft,
            "sanity_flags": sanity_flags,
            "candidate_score": candidate_score,
            "candidate_score_detail": candidate_score_detail,
        }
        if best_score is None or candidate_score > best_score:
            best_score = candidate_score
            best_result = candidate_result

    return best_result


def main() -> None:
    args = build_arg_parser().parse_args()
    args.output_jsonl = maybe_adjust_output_path_by_split(args.input_split, args.output_jsonl)

    if args.overwrite_output and args.output_jsonl.exists():
        args.output_jsonl.unlink()

    samples = load_samples(
        input_json=args.input_json,
        limit=args.num_samples,
        start_index=args.start_index,
        split=args.input_split,
        image_root=args.image_root,
    )
    if not samples:
        raise ValueError("没有可用样本，请检查输入文件、split 和样本数量设置。")

    validate_split_purity(samples, requested_split=args.input_split)
    check_paths(samples)
    done_ids = load_existing_ids(args.output_jsonl)

    print(f"待处理样本数: {len(samples)}")
    print(f"输入文件: {args.input_json}")
    print(f"输出文件: {args.output_jsonl}")
    print(f"解码预设: {args.decode_preset}")
    if DECODE_PRESETS[args.decode_preset]["do_sample"]:
        print(f"sample 候选数: {args.sample_candidates}")

    processor = AutoProcessor.from_pretrained(BASE_MODEL, trust_remote_code=True)
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, str(args.adapter_path))
    model.eval()

    success_json = 0
    success_schema = 0
    success_sanitized = 0
    processed = 0

    reminder_prompt = USER_PROMPT + " 再次提醒：只允许输出合法JSON，不允许输出任何额外说明。"

    for index, sample in enumerate(samples, start=1):
        sample_id = sample["id"]
        sample_split = sample.get("source_split", "unknown")
        sample_key = make_sample_key(sample_id=sample_id, source_split=sample_split)
        if sample_key in done_ids:
            print(f"[{index}/{len(samples)}] 跳过已存在样本: {sample_id}")
            continue

        print(f"\n===== [{index}/{len(samples)}] 正在生成: {sample_id} =====")

        raw_output = ""
        extracted_json_text = ""
        parsed_json = None
        parse_error = ""
        retry_used = 0
        selected_candidate_index = 0
        selected_candidate_score = None
        selected_candidate_score_detail: Dict[str, int] = {}
        sanitized_draft: Dict[str, Any] = {}
        sanity_flags: List[str] = []

        prompt_candidates = [USER_PROMPT] + [reminder_prompt] * args.retry_times
        for retry_index, prompt in enumerate(prompt_candidates):
            best_candidate = generate_best_of_n(
                model=model,
                processor=processor,
                image_paths=sample["images"],
                user_prompt=prompt,
                decode_preset=args.decode_preset,
                max_new_tokens=args.max_new_tokens,
                sample_candidates=args.sample_candidates,
            )
            raw_output = best_candidate["raw_output"]
            extracted_json_text = best_candidate["extracted_json_text"]
            parsed_json = best_candidate["parsed_json"]
            parse_error = best_candidate["parse_error"]
            sanitized_draft = best_candidate["sanitized_draft"]
            sanity_flags = best_candidate["sanity_flags"]
            selected_candidate_index = best_candidate["candidate_index"]
            selected_candidate_score = best_candidate["candidate_score"]
            selected_candidate_score_detail = best_candidate["candidate_score_detail"]
            retry_used = retry_index
            if not parse_error:
                break

        success_json += int(not parse_error)
        schema_ok, missing_keys = has_all_required_keys(parsed_json)
        success_schema += int(schema_ok)
        success_sanitized += int(bool(sanitized_draft.get("visible_findings")))
        processed += 1

        result = {
            "id": sample_id,
            "source_split": sample.get("source_split", "unknown"),
            "images": sample["images"],
            "decode_preset": args.decode_preset,
            "sample_candidates": args.sample_candidates if DECODE_PRESETS[args.decode_preset]["do_sample"] else 1,
            "generation_config": build_generation_kwargs(
                max_new_tokens=args.max_new_tokens,
                decode_preset=args.decode_preset,
            ),
            "draft_3b_raw": parsed_json,
            "draft_3b_sanitized": sanitized_draft,
            "parse_error": parse_error or None,
            "missing_keys": missing_keys,
            "sanity_flags": sanity_flags,
            "retry_used": retry_used,
            "selected_candidate_index": selected_candidate_index,
            "selected_candidate_score": selected_candidate_score,
            "selected_candidate_score_detail": selected_candidate_score_detail,
            "raw_output": raw_output,
            "extracted_json_text": extracted_json_text,
        }
        append_result(args.output_jsonl, result)

        print("模型输出:")
        print(raw_output)
        print("清洗后:")
        print(json.dumps(sanitized_draft, ensure_ascii=False, indent=2))
        if parse_error:
            print("JSON解析失败:", parse_error)
        elif missing_keys:
            print("缺失字段:", missing_keys)
        if sanity_flags:
            print("清洗标记:", sanity_flags)
        if selected_candidate_score is not None:
            print(f"selected candidate: {selected_candidate_index}, score={selected_candidate_score}")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = {
        "processed": processed,
        "json_parse_success": success_json,
        "json_parse_rate": round(success_json / processed, 4) if processed else 0.0,
        "schema_success": success_schema,
        "schema_success_rate": round(success_schema / processed, 4) if processed else 0.0,
        "non_empty_sanitized_findings": success_sanitized,
        "non_empty_sanitized_findings_rate": round(success_sanitized / processed, 4) if processed else 0.0,
        "decode_preset": args.decode_preset,
        "output_jsonl": str(args.output_jsonl),
    }

    print("\n===== Summary =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
