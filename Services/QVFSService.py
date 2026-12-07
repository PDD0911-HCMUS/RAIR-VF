import math
import re
from typing import Any, Dict, Iterable, List, Optional


class QVFS:
    """
    Query-aware Visual Fact Selection (QVFS).

    Scores candidate visual facts with:
      score(f | q, c_i) =
          alpha * sim_clip_text(q, f)
        + beta  * lexical_overlap(q, f)
        + gamma * discriminativeness(f, candidates)
        - delta * contradiction_penalty(f, q)

    This implementation follows the MIRU RAIR-VF formulation:
    - lexical overlap is normalized by query tokens;
    - discriminativeness is fact-level rarity over retrieved candidates;
    - contradiction is a binary penalty.

    The service expects an embedding service with embed_texts(texts), which is
    already provided by VisDialGPTCLIPService.
    """

    DEFAULT_STOPWORDS = {
        "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "with",
        "is", "are", "was", "were", "be", "being", "been", "this", "that",
        "there", "it", "he", "she", "they", "them", "his", "her", "their",
        "image", "photo", "picture", "visual", "facts", "additional",
    }

    DEFAULT_CONTRADICTION_PAIRS = [
        ("inside", "outside"),
        ("indoor", "outdoor"),
        ("indoors", "outdoors"),
        ("day", "night"),
        ("black", "white"),
        ("standing", "sitting"),
        ("sitting", "lying"),
        ("laying", "standing"),
        ("grass", "floor"),
    ]

    def __init__(
        self,
        embedding_service: Any,
        top_m: int = 4,
        alpha: float = 0.5,
        beta: float = 0.3,
        gamma: float = 0.2,
        delta: float = 0.5,
        stopwords: Optional[set[str]] = None,
        contradiction_pairs: Optional[List[tuple[str, str]]] = None,
        discriminative_version: str = "log_idf_v2",
        contradiction_version: str = "scoped_v2",
    ) -> None:
        self.embedding_service = embedding_service
        self.top_m = top_m
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.stopwords = stopwords or self.DEFAULT_STOPWORDS
        self.contradiction_pairs = contradiction_pairs or self.DEFAULT_CONTRADICTION_PAIRS
        if discriminative_version not in {"log_idf_v2", "linear_v1"}:
            raise ValueError("Unsupported discriminativeness version")
        if contradiction_version not in {"scoped_v2", "token_overlap_v1"}:
            raise ValueError("Unsupported contradiction version")
        self.discriminative_version = discriminative_version
        self.contradiction_version = contradiction_version

    def tokenize(self, text: Any) -> set[str]:
        return {
            token
            for token in re.findall(r"[a-z0-9]+", str(text or "").lower())
            if len(token) > 2 and token not in self.stopwords
        }

    @staticmethod
    def dedupe_keep_order(items: Iterable[Any]) -> List[str]:
        seen = set()
        result = []
        for item in items:
            clean = " ".join(str(item or "").strip().split())
            key = clean.lower()
            if not clean or key in seen:
                continue
            seen.add(key)
            result.append(clean)
        return result

    def evidence_facts(self, candidate: Dict[str, Any]) -> List[str]:
        return self.dedupe_keep_order(
            [
                *(candidate.get("visual_facts") or []),
                *(candidate.get("positive_facts") or []),
                *(candidate.get("negative_facts") or []),
                *(candidate.get("uncertain_facts") or []),
            ]
        )

    @staticmethod
    def lexical_overlap_score(query_tokens: set[str], fact_tokens: set[str]) -> float:
        if not query_tokens:
            return 0.0
        return len(query_tokens & fact_tokens) / len(query_tokens)

    def contradiction_penalty(self, query_tokens: set[str], fact_tokens: set[str]) -> float:
        if isinstance(query_tokens, str) and isinstance(fact_tokens, str):
            if self.contradiction_version == "scoped_v2":
                return self._scoped_contradiction(query_tokens, fact_tokens)
            query_tokens, fact_tokens = self.tokenize(query_tokens), self.tokenize(fact_tokens)
        for left, right in self.contradiction_pairs:
            if left in query_tokens and right in fact_tokens:
                return 1.0
            if right in query_tokens and left in fact_tokens:
                return 1.0

        negation_tokens = {"no", "not", "without"}
        if query_tokens & fact_tokens and fact_tokens & negation_tokens:
            return 1.0
        return 0.0

    def _claims(self, text: str) -> Dict[tuple[str, str], set[bool]]:
        aliases = {"laying": "lying", "indoors": "indoor", "outdoors": "outdoor"}
        words = [aliases.get(word, word) for word in re.findall(r"[a-z0-9]+|[.,;!?]", text.lower())]
        concepts = {aliases.get(word, word) for pair in self.contradiction_pairs for word in pair}
        ignored = self.stopwords | {"no", "not", "without", "other", "visible", "only"}
        nouns = [word for word in words if word not in ignored | concepts and len(word) > 2 and word.isalnum()]
        claims: Dict[tuple[str, str], set[bool]] = {}
        for index, word in enumerate(words):
            if word in ignored or not word.isalnum():
                continue
            prior = words[max(0, index - 3):index]
            for boundary in (".", ",", ";", "!", "?"):
                if boundary in prior:
                    prior = prior[prior.index(boundary) + 1:]
            negated = any(cue in prior for cue in ("no", "not", "without"))
            if "not" in prior and "only" in prior:
                negated = False
            anchor = ""
            if word in {"black", "white"}:
                following = words[index + 1:index + 5]
                for value in following:
                    if not value.isalnum():
                        break
                    if value not in ignored | concepts:
                        anchor = value
                        break
            elif word in {"standing", "sitting", "lying", "grass", "floor"}:
                anchor = nouns[0] if nouns else ""
            claims.setdefault((word, anchor), set()).add(negated)
        return claims

    def _scoped_contradiction(self, query: str, fact: str) -> float:
        """Conservative lexical heuristic, not an NLI or full entity-scope parser."""
        query_claims, fact_claims = self._claims(query), self._claims(fact)
        if query_claims == fact_claims:
            return 0.0
        for claim in query_claims.keys() & fact_claims.keys():
            if len(query_claims[claim]) == len(fact_claims[claim]) == 1 and query_claims[claim] != fact_claims[claim]:
                return 1.0
        aliases = {"laying": "lying", "indoors": "indoor", "outdoors": "outdoor"}
        for left, right in self.contradiction_pairs:
            left, right = aliases.get(left, left), aliases.get(right, right)
            for (word, anchor), polarity in query_claims.items():
                opposite = right if word == left else left if word == right else None
                if opposite is None or polarity != {False}:
                    continue
                # Both concepts in one phrase may be compatible, e.g. a black-and-white shirt.
                if query_claims.get((opposite, anchor)) == {False} or fact_claims.get((word, anchor)) == {False}:
                    continue
                if fact_claims.get((opposite, anchor)) == {False}:
                    return 1.0
        return 0.0

    def normalized_fact_key(self, fact: str) -> str:
        return " ".join(sorted(self.tokenize(fact)))

    def fact_document_frequency(
        self,
        evidence: List[Dict[str, Any]],
    ) -> Dict[str, int]:
        fact_df: Dict[str, int] = {}
        for candidate in evidence:
            candidate_fact_keys = {
                self.normalized_fact_key(fact)
                for fact in self.evidence_facts(candidate)
            }
            for key in candidate_fact_keys:
                if key:
                    fact_df[key] = fact_df.get(key, 0) + 1
        return fact_df

    def discriminativeness_score(
        self,
        fact: str,
        fact_df: Dict[str, int],
        num_candidates: int,
    ) -> float:
        if num_candidates <= 1:
            return 0.0

        key = self.normalized_fact_key(fact)
        df = max(1, min(num_candidates, fact_df.get(key, 1)))
        if self.discriminative_version == "linear_v1":
            return 1.0 - (df - 1) / (num_candidates - 1)
        return math.log(num_candidates / df) / math.log(num_candidates)

    def sim_clip_text(self, query: str, facts: List[str]) -> Dict[str, float]:
        if not facts:
            return {}

        embeddings = self.embedding_service.embed_texts([query, *facts])
        query_embedding = embeddings[0]
        fact_embeddings = embeddings[1:]
        similarities = (fact_embeddings @ query_embedding).tolist()
        return {
            fact: max(0.0, min(1.0, (float(score) + 1.0) / 2.0))
            for fact, score in zip(facts, similarities)
        }

    def score_fact(
        self,
        query_tokens: set[str],
        fact: str,
        clip_scores: Dict[str, float],
        fact_df: Dict[str, int],
        num_candidates: int,
        query_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        fact_tokens = self.tokenize(fact)
        components = {
            "clip": clip_scores.get(fact, 0.0),
            "lexical": self.lexical_overlap_score(query_tokens, fact_tokens),
            "discriminative": self.discriminativeness_score(
                fact=fact,
                fact_df=fact_df,
                num_candidates=num_candidates,
            ),
            "contradiction": self.contradiction_penalty(query_text, fact) if query_text is not None
            else self.contradiction_penalty(query_tokens, fact_tokens),
        }
        score = (
            self.alpha * components["clip"]
            + self.beta * components["lexical"]
            + self.gamma * components["discriminative"]
            - self.delta * components["contradiction"]
        )
        return {
            "fact": fact,
            "score": score,
            "components": components,
        }

    def select(self, query: str, evidence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if self.top_m <= 0:
            return evidence

        all_facts = self.dedupe_keep_order(
            fact
            for candidate in evidence
            for fact in self.evidence_facts(candidate)
        )
        clip_scores = self.sim_clip_text(query, all_facts)
        query_tokens = self.tokenize(query)
        num_candidates = len(evidence)
        fact_df = self.fact_document_frequency(evidence)

        selected_evidence = []
        for candidate in evidence:
            facts = self.evidence_facts(candidate)
            scored_facts = [
                self.score_fact(
                    query_tokens=query_tokens,
                    fact=fact,
                    clip_scores=clip_scores,
                    fact_df=fact_df,
                    num_candidates=num_candidates,
                    query_text=query,
                )
                for fact in facts
            ]
            scored_facts.sort(key=lambda item: item["score"], reverse=True)

            selected_facts = [item["fact"] for item in scored_facts[: self.top_m]]
            selected_set = set(selected_facts)

            item = dict(candidate)
            item["visual_facts"] = selected_facts
            item["positive_facts"] = [
                fact for fact in candidate.get("positive_facts", []) if fact in selected_set
            ]
            item["negative_facts"] = [
                fact for fact in candidate.get("negative_facts", []) if fact in selected_set
            ]
            item["uncertain_facts"] = [
                fact for fact in candidate.get("uncertain_facts", []) if fact in selected_set
            ]
            item["enriched_caption"] = (
                f"{candidate.get('caption', '')}. Selected visual facts: "
                + "; ".join(selected_facts)
                if selected_facts
                else candidate.get("caption", "")
            )
            item["qvfs"] = {
                "discriminative_version": self.discriminative_version,
                "contradiction_version": self.contradiction_version,
                "original_fact_count": len(facts),
                "selected_fact_count": len(selected_facts),
                "selected": scored_facts[: self.top_m],
                "weights": {
                    "alpha": self.alpha,
                    "beta": self.beta,
                    "gamma": self.gamma,
                    "delta": self.delta,
                },
            }
            selected_evidence.append(item)

        return selected_evidence


# Backward-compatible aliases for earlier experiment imports.
QAFS = QVFS
QASF = QVFS
