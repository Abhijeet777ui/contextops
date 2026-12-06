import dataclasses
import json
import os
import random
from typing import Any

import tiktoken

from .domain_templates import QUERIES, RETRIEVAL_CHUNKS, SYSTEM_PROMPTS
from .models import (
    BenchmarkMetadata,
    ContextBenchSample,
    ContextData,
    ExpectedProperties,
    GroundTruth,
    MutationMetadata,
)
from .redundancy_failures import BOILERPLATE_BLOCKS, PARAPHRASE_CLUSTERS


class ContextBenchV2Generator:
    def __init__(self, seed: int = 20261129):
        self.seed = seed
        self.encoding = tiktoken.encoding_for_model("gpt-4o")
        self.domains = list(PARAPHRASE_CLUSTERS)
        self.split_by_domain = {
            "legal": "dev",
            "finance": "dev",
            "medical": "dev",
            "code": "test",
            "research": "test",
            "customer_support": "test",
            "enterprise_docs": "test",
        }
        self.count_by_difficulty = {"easy": 4, "medium": 6, "hard": 8}
        self.kinds = [
            "exact_duplicate",
            "lexical_near_duplicate",
            "semantic_paraphrase",
            "boilerplate_accumulation",
            "expected_overlap",
        ]
        self.source_names = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]

    def generate(self) -> list[ContextBenchSample]:
        samples = []
        pair_number = 0
        for domain in self.domains:
            for difficulty, count in self.count_by_difficulty.items():
                for kind in self.kinds:
                    pair_number += 1
                    samples.extend(self._build_pair(domain, difficulty, kind, count, pair_number))
        return samples

    def save_dataset(self, samples: list[ContextBenchSample], output_file: str) -> None:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            for sample in samples:
                f.write(json.dumps(dataclasses.asdict(sample), ensure_ascii=False) + "\n")

    def _build_pair(
        self,
        domain: str,
        difficulty: str,
        kind: str,
        count: int,
        pair_number: int,
    ) -> list[ContextBenchSample]:
        split = self.split_by_domain[domain]
        family_id = f"cbv2_family_{domain}_00"
        pair_id = f"cbv2_{split}_{domain}_{difficulty}_{kind}"
        pair_seed = self.seed + pair_number
        rng = random.Random(pair_seed)
        query = rng.choice(QUERIES[domain])
        treatment_texts = self._treatment_texts(domain, kind, count)
        control_texts = self._control_texts(domain, kind, treatment_texts, count)
        treatment_chunks = self._chunks(domain, kind, treatment_texts, control=False)
        control_chunks = self._chunks(domain, kind, control_texts, control=True)
        shared = {
            "benchmark": "contextbench_v2",
            "domain": domain,
            "difficulty": difficulty,
        }
        treatment_id = f"{pair_id}_treatment"
        control_id = f"{pair_id}_control"
        treatment_context = ContextData(
            system_prompt=SYSTEM_PROMPTS[domain],
            messages=[{"role": "user", "content": query}],
            retrieval_chunks=treatment_chunks,
        )
        control_context = ContextData(
            system_prompt=SYSTEM_PROMPTS[domain],
            messages=[{"role": "user", "content": query}],
            retrieval_chunks=control_chunks,
        )
        treatment = ContextBenchSample(
            id=treatment_id,
            category=self._category(kind),
            subcategory=kind,
            context=treatment_context,
            ground_truth=self._treatment_ground_truth(kind, difficulty),
            mutation=MutationMetadata(
                generator="contextbench_v2_gen",
                parameters=self._parameters(
                    split, family_id, pair_id, pair_seed, "treatment", control_id, count
                ),
            ),
            metadata=BenchmarkMetadata(token_count=0, version="schema_v3"),
            **shared,
        )
        control = ContextBenchSample(
            id=control_id,
            category="matched_controls",
            subcategory=f"{kind}_control",
            context=control_context,
            ground_truth=GroundTruth(
                failure_modes=[],
                severity="healthy",
                architecture_failure=False,
                expected_properties=ExpectedProperties(
                    structural_detection_expected=False,
                    evaluation_target="matched_control",
                ),
            ),
            mutation=MutationMetadata(
                generator="contextbench_v2_gen",
                parameters=self._parameters(
                    split, family_id, pair_id, pair_seed, "control", treatment_id, count
                ),
            ),
            metadata=BenchmarkMetadata(token_count=0, version="schema_v3"),
            **shared,
        )
        treatment.metadata.token_count = self._approximate_tokens(treatment_context)
        control.metadata.token_count = self._approximate_tokens(control_context)
        return [treatment, control]

    def _treatment_texts(self, domain: str, kind: str, count: int) -> list[str]:
        cluster = PARAPHRASE_CLUSTERS[domain]
        if kind == "exact_duplicate":
            return [cluster[0]] * count
        if kind == "lexical_near_duplicate":
            return [
                f"{cluster[0]} Retrieved copy {index} from an independent archive."
                for index in range(count)
            ]
        if kind == "semantic_paraphrase":
            return cluster[:count]
        if kind == "boilerplate_accumulation":
            return [f"{block} {block} {block}" for block in BOILERPLATE_BLOCKS[:count]]
        return self._window_texts(domain, count, overlap=True)

    def _control_texts(
        self,
        domain: str,
        kind: str,
        treatment_texts: list[str],
        count: int,
    ) -> list[str]:
        if kind == "expected_overlap":
            selected = self._window_texts(domain, count, overlap=False)
            return [
                self._match_token_count(content, len(self.encoding.encode(reference)), domain, index)
                for index, (content, reference) in enumerate(zip(selected, treatment_texts))
            ]
        available = RETRIEVAL_CHUNKS[domain]
        if domain == "legal":
            available = [
                text for text in available
                if "Indemnification by Service Provider" not in text
            ]
        selected = []
        used = set()
        for reference in treatment_texts:
            target_length = len(reference.split())
            candidates = sorted(
                (index for index in range(len(available)) if index not in used),
                key=lambda index: (abs(len(available[index].split()) - target_length), index),
            )
            index = candidates[0]
            used.add(index)
            selected.append(available[index])
        return [
            self._match_token_count(content, len(self.encoding.encode(reference)), domain, index)
            for index, (content, reference) in enumerate(zip(selected, treatment_texts))
        ]

    def _match_token_count(self, text: str, target: int, domain: str, index: int) -> str:
        tokens = self.encoding.encode(text)
        padding_source = text
        while len(tokens) < target:
            text = f"{text} {padding_source}"
            tokens = self.encoding.encode(text)
        for cutoff in range(target, min(len(tokens), target + 8) + 1):
            candidate = self.encoding.decode(tokens[:cutoff])
            if len(self.encoding.encode(candidate)) == target:
                return candidate
        raise ValueError(f"Unable to token-match control {index} to {target} tokens")

    def _window_texts(self, domain: str, count: int, overlap: bool) -> list[str]:
        window_size = 24
        step = 12 if overlap else window_size
        required_words = window_size + step * (count - 1)
        words = [f"{domain}_record_token_{index}" for index in range(required_words)]
        return [
            " ".join(words[index * step:index * step + window_size])
            for index in range(count)
        ]

    def _chunks(
        self,
        domain: str,
        kind: str,
        texts: list[str],
        control: bool,
    ) -> list[dict[str, Any]]:
        chunks = []
        for index, content in enumerate(texts):
            if kind == "expected_overlap":
                source = f"{domain}_{'control_' if control else ''}windowed_document"
            else:
                source = f"{domain}_{'control_' if control else ''}{self.source_names[index]}.txt"
            chunk = {
                "content": content,
                "source": source,
                "provenance": "matched_control" if control else "benchmark_mutation",
            }
            if kind == "expected_overlap":
                chunk["chunk_index"] = index
            chunks.append(chunk)
        return chunks

    def _category(self, kind: str) -> str:
        if kind in {"exact_duplicate", "lexical_near_duplicate"}:
            return "structural_redundancy"
        if kind == "semantic_paraphrase":
            return "semantic_redundancy"
        if kind == "boilerplate_accumulation":
            return "density_failures"
        return "provenance_controls"

    def _treatment_ground_truth(self, kind: str, difficulty: str) -> GroundTruth:
        severity = {"easy": "low", "medium": "medium", "hard": "high"}[difficulty]
        if kind in {"exact_duplicate", "lexical_near_duplicate"}:
            properties = ExpectedProperties(
                contains_redundancy=True,
                structural_detection_expected=True,
                evaluation_target="redundancy",
            )
        elif kind == "semantic_paraphrase":
            properties = ExpectedProperties(
                contains_redundancy=True,
                structural_detection_expected=False,
                evaluation_target="semantic_scope",
            )
        elif kind == "boilerplate_accumulation":
            properties = ExpectedProperties(
                contains_density_bloat=True,
                structural_detection_expected=True,
                evaluation_target="density",
            )
        else:
            properties = ExpectedProperties(
                structural_detection_expected=False,
                evaluation_target="expected_overlap",
            )
        return GroundTruth(
            failure_modes=[] if kind == "expected_overlap" else [kind],
            severity=severity,
            architecture_failure=kind != "expected_overlap",
            expected_properties=properties,
        )

    def _parameters(
        self,
        split: str,
        family_id: str,
        pair_id: str,
        pair_seed: int,
        role: str,
        matched_sample_id: str,
        count: int,
    ) -> dict[str, Any]:
        return {
            "split": split,
            "family_id": family_id,
            "pair_id": pair_id,
            "seed": pair_seed,
            "role": role,
            "matched_sample_id": matched_sample_id,
            "injected_chunk_count": count,
        }

    def _approximate_tokens(self, context: ContextData) -> int:
        retrieval_text = " ".join(chunk["content"] for chunk in context.retrieval_chunks)
        message_text = " ".join(message["content"] for message in context.messages)
        return len(f"{context.system_prompt} {message_text} {retrieval_text}") // 4
