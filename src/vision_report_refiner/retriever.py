import json
import jieba
from pathlib import Path
from rank_bm25 import BM25Okapi


class PelvicMRIRAGRetriever:
    """
    v3 unified retriever for pelvic MRI RAG.

    Supports a merged knowledge base with:
    - handbook_principles
    - anatomy_lexicon
    - dataset_patterns
    - generation_rules
    - guideline_patterns

    Retrieval strategy:
    1) build a normalized flat rule list
    2) BM25 over rich text fields
    3) anatomy/region overlap boosting
    4) query-side trigger boosting
    5) category diversity in final top-k
    """

    def __init__(self, kb_path="examples/knowledge_base.example.json"):
        self.kb_path = Path(kb_path)
        self.rules = []
        self.corpus_tokenized = []
        self.bm25 = None
        self._load_knowledge_base()

    def _append_rule(self, rule: dict):
        self.rules.append(rule)

    def _load_knowledge_base(self):
        with open(self.kb_path, "r", encoding="utf-8") as f:
            kb = json.load(f)

        # 1) handbook principles -> generic guidance rules
        for hp in kb.get("handbook_principles", []):
            self._append_rule({
                "id": hp.get("id", ""),
                "category": "Handbook Principle",
                "feature_name": hp.get("title", ""),
                "aliases": [hp.get("title", "")],
                "allowed_regions": [],
                "standard_expression": hp.get("summary_cn", ""),
                "forbidden_expressions": [],
                "uncertainty_rule": "",
                "guideline_source": "Reference Handbook of Gynecologic Pelvic MRI",
                "repair_instruction": hp.get("summary_cn", ""),
                "priority": 0.7,
            })

        # 2) anatomy lexicon
        for ax in kb.get("anatomy_lexicon", []):
            aliases = ax.get("aliases_cn", [])
            self._append_rule({
                "id": ax.get("id", ""),
                "category": "Anatomy Lexicon",
                "feature_name": ax.get("feature", ""),
                "aliases": aliases,
                "allowed_regions": ax.get("allowed_regions", []),
                "standard_expression": "；".join(aliases),
                "forbidden_expressions": [],
                "uncertainty_rule": "",
                "guideline_source": "Handbook Anatomy",
                "repair_instruction": f"若草稿涉及[{ax.get('feature','')}], 优先使用其稳定的中文解剖名，并尽量把位置限制在: {', '.join(ax.get('allowed_regions', []))}。说明: {ax.get('notes_cn', '')}",
                "priority": 1.0,
            })

        # 3) dataset patterns
        for dp in kb.get("dataset_patterns", []):
            phrasings = dp.get("preferred_phrasing_cn", [])
            self._append_rule({
                "id": dp.get("id", ""),
                "category": "Dataset Pattern",
                "feature_name": dp.get("pattern_cn", dp.get("normalized_feature", "")),
                "aliases": [dp.get("normalized_feature", ""), dp.get("pattern_cn", "")],
                "allowed_regions": [],
                "standard_expression": "；".join(phrasings),
                "forbidden_expressions": [],
                "uncertainty_rule": "",
                "guideline_source": "Train Dataset Patterns",
                "repair_instruction": f"若草稿与[{dp.get('pattern_cn','')}]相关，优先采用这些规范中文表述: {'；'.join(phrasings)}",
                "priority": 1.2,
            })

        # 4) generation rules
        for gr in kb.get("generation_rules", []):
            self._append_rule({
                "id": gr.get("id", ""),
                "category": "Generation Rule",
                "feature_name": gr.get("feature", ""),
                "aliases": [gr.get("feature", ""), gr.get("trigger", "")],
                "allowed_regions": [],
                "standard_expression": gr.get("rule_cn", ""),
                "forbidden_expressions": [],
                "uncertainty_rule": "",
                "guideline_source": "Internal Generation Guardrail",
                "repair_instruction": gr.get("rule_cn", ""),
                "priority": 1.1,
            })

        # 5) guideline patterns (v1)
        for gp in kb.get("guideline_patterns", []):
            self._append_rule({
                "id": gp.get("id", ""),
                "category": gp.get("category", "Guideline Pattern"),
                "feature_name": gp.get("feature_name", ""),
                "aliases": gp.get("aliases", []),
                "allowed_regions": gp.get("allowed_regions", []),
                "standard_expression": gp.get("standard_expression", ""),
                "forbidden_expressions": gp.get("forbidden_expressions", []),
                "uncertainty_rule": gp.get("uncertainty_rule", ""),
                "guideline_source": gp.get("guideline_source", "Guideline"),
                "repair_instruction": gp.get("repair_instruction", ""),
                "priority": 1.4,
            })

        # Build BM25 corpus using richer fields than earlier versions
        for rule in self.rules:
            text = " ".join([
                rule.get("category", ""),
                rule.get("feature_name", ""),
                " ".join(rule.get("aliases", [])),
                " ".join(rule.get("allowed_regions", [])),
                rule.get("standard_expression", ""),
                " ".join(rule.get("forbidden_expressions", [])),
                rule.get("uncertainty_rule", ""),
                rule.get("guideline_source", ""),
                rule.get("repair_instruction", ""),
            ])
            self.corpus_tokenized.append(list(jieba.cut(text)))

        if self.corpus_tokenized:
            self.bm25 = BM25Okapi(self.corpus_tokenized)

    @staticmethod
    def _safe_join(v):
        if isinstance(v, list):
            return " ".join([str(x) for x in v if isinstance(x, (str, int, float))])
        if isinstance(v, str):
            return v
        return ""

    def build_query(self, draft_json: dict, verifier_flags=None):
        anatomy = self._safe_join(draft_json.get("anatomy", []))
        findings = self._safe_join(draft_json.get("visible_findings", []))
        regions = self._safe_join(draft_json.get("possible_abnormal_regions", []))
        image_quality = self._safe_join(draft_json.get("image_quality", ""))
        uncertainty = self._safe_join(draft_json.get("uncertainty", ""))
        raw_description = self._safe_join(draft_json.get("raw_description", ""))

        flags_text = ""
        if verifier_flags:
            flags_text = " ".join([str(x) for x in verifier_flags])

        query_text = " ".join([
            anatomy, findings, regions, image_quality, uncertainty, raw_description, flags_text
        ]).strip()
        return query_text

    def retrieve(self, draft_json: dict, verifier_flags=None, top_k=5, per_category_limit=2):
        if not self.rules or self.bm25 is None:
            return []

        query_text = self.build_query(draft_json, verifier_flags=verifier_flags)
        if not query_text:
            return []

        draft_anatomy = self._safe_join(draft_json.get("anatomy", []))
        draft_regions = self._safe_join(draft_json.get("possible_abnormal_regions", []))
        draft_findings = self._safe_join(draft_json.get("visible_findings", []))
        draft_uncertainty = self._safe_join(draft_json.get("uncertainty", ""))

        query_tokens = list(jieba.cut(query_text))
        scores = self.bm25.get_scores(query_tokens)

        scored = []
        for rule, score in zip(self.rules, scores):
            if score <= 0:
                continue

            score = float(score) * float(rule.get("priority", 1.0))

            # anatomy / region overlap boosting
            allowed = rule.get("allowed_regions", [])
            if allowed and (draft_anatomy or draft_regions):
                hit = any(x and ((x in draft_anatomy) or (x in draft_regions)) for x in allowed)
                if hit:
                    score *= 1.6
                else:
                    score *= 0.5

            # alias trigger boosting
            aliases = rule.get("aliases", [])
            if any(a and ((a in draft_findings) or (a in draft_anatomy) or (a in draft_regions) or (a in draft_uncertainty)) for a in aliases):
                score *= 1.4

            # special boosting for uncertainty / generation control when relevant
            category = rule.get("category", "")
            flags_text = " ".join(verifier_flags or [])
            if "Generation Rule" in category and ("finding_without_region" in flags_text or "generic_description" in flags_text):
                score *= 1.5
            if "uncertain" in draft_uncertainty.lower() or "无法" in draft_uncertainty or "不确定" in draft_uncertainty:
                if "uncertainty" in category.lower() or "Generation Rule" in category:
                    score *= 1.3

            rule_copy = dict(rule)
            rule_copy["_score"] = round(score, 4)
            scored.append(rule_copy)

        scored.sort(key=lambda x: x["_score"], reverse=True)

        # Diversity-aware selection
        final = []
        category_count = {}
        seen_ids = set()

        for item in scored:
            rid = item.get("id", "")
            cat = item.get("category", "Other")
            if rid in seen_ids:
                continue
            if category_count.get(cat, 0) >= per_category_limit:
                continue
            final.append(item)
            seen_ids.add(rid)
            category_count[cat] = category_count.get(cat, 0) + 1
            if len(final) >= top_k:
                break

        return final


if __name__ == "__main__":
    retriever = PelvicMRIRAGRetriever()
    test_draft = {
        "anatomy": ["宫颈后唇", "结合带", "子宫肌层"],
        "visible_findings": ["边缘模糊", "团块状稍高信号影", "类圆形低信号影"],
        "possible_abnormal_regions": ["宫颈后唇"],
        "image_quality": "moderate",
        "uncertainty": "cannot determine specific abnormalities",
        "raw_description": "宫颈后唇局部异常信号，边界显示欠清。"
    }
    test_flags = ["generic_description", "finding_without_region"]

    top_rules = retriever.retrieve(test_draft, verifier_flags=test_flags, top_k=5)
    print("检索结果:")
    for i, r in enumerate(top_rules, 1):
        print(f"{i}. [{r.get('category')}] {r.get('feature_name')} | score={r.get('_score')}")
        print(f"   source={r.get('guideline_source')}")
        print(f"   instruction={r.get('repair_instruction')}")
