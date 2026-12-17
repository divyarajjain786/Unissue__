"""Semantic department routing for CivicConnect.

Uses Param 2 Embedding for vector generation, deterministic stdlib
preprocessing for adversarial robustness, civic-mean-centered cosine
similarity, clause-level multi-issue detection, and non-blocking
ward-aware repeat advisories (zero extra models).
"""

from __future__ import annotations

import csv
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable

from src.database import ComplaintDatabase
from src.embedding import Param2EmbeddingClient, cosine
from src.preprocessor import preprocess_complaint

MANUAL_REVIEW = "Manual Review"

CLAUSE_SPLIT_RE = re.compile(
    r"(?:[;।|]"
    r"|,\s*(?:and|while|but|also)\b"
    r"|\s+(?:and|while|also|plus|as\s+well\s+as|along\s+with|aur"
    r"|और|तथा|साथ\s+ही|एवं|आणि|तसेच|এবং|আরও|மற்றும்|மேலும்|మరియు"
    r"|અને|ಮತ್ತು|ഒപ്പം|ਅਤੇ|اور|ଏବଂ|আৰু)\s+)",
    re.I,
)


def _mean_vector(vectors: list[list[float]]) -> list[float]:
    dim = len(vectors[0])
    inv = 1.0 / len(vectors)
    return [sum(vec[i] for vec in vectors) * inv for i in range(dim)]


def _sub_vector(a: list[float], b: list[float]) -> list[float]:
    return [x - y for x, y in zip(a, b)]


def _word_char_count(text: str) -> int:
    return sum(1 for ch in text if unicodedata.category(ch)[0] in ("L", "M"))


def split_clauses(text: str, *, max_clauses: int = 4) -> list[str]:
    """Split multi-problem complaints on punctuation and multilingual conjunctions."""
    parts = [part.strip(" ,.;:।|") for part in CLAUSE_SPLIT_RE.split(text)]
    good = [part for part in parts if _word_char_count(part) >= 12 and len(part.split()) >= 3]
    return good[:max_clauses] if len(good) >= 2 else []


class ComplaintEngine:
    """Preprocess, embed, classify civic complaints, defer uncertain cases, and flag repeats."""

    def __init__(
        self,
        embedding_client: Param2EmbeddingClient,
        database: ComplaintDatabase,
        *,
        top_k: int = 5,
        temperature: float = 0.12,
        match_floor: float = 0.0,
        min_similarity: float = 0.55,
        min_confidence: float = 0.40,
        min_margin: float = 0.04,
        multi_issue_threshold: float = 0.55,
        multi_issue_gap: float = 0.02,
        use_centering: bool = True,
        check_clauses: bool = True,
        clause_min_similarity: float = 0.65,
        clause_min_confidence: float = 0.55,
        clause_min_margin: float = 0.08,
        max_clauses: int = 4,
        enable_repeat_flag: bool = True,
        repeat_threshold: float = 0.86,
        repeat_window_hours: int = 72,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        if not -1.0 <= match_floor <= 1.0:
            raise ValueError("match_floor must be between -1 and 1.")
        if max_clauses < 2:
            raise ValueError("max_clauses must be at least 2.")
        if repeat_window_hours < 1:
            raise ValueError("repeat_window_hours must be at least 1.")
        for name, value in {
            "min_similarity": min_similarity,
            "min_confidence": min_confidence,
            "min_margin": min_margin,
            "multi_issue_threshold": multi_issue_threshold,
            "multi_issue_gap": multi_issue_gap,
            "clause_min_similarity": clause_min_similarity,
            "clause_min_confidence": clause_min_confidence,
            "clause_min_margin": clause_min_margin,
            "repeat_threshold": repeat_threshold,
        }.items():
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1.")

        self.embedding_client = embedding_client
        self.database = database
        self.top_k = top_k
        self.temperature = temperature
        self.match_floor = match_floor
        self.min_similarity = min_similarity
        self.min_confidence = min_confidence
        self.min_margin = min_margin
        self.multi_issue_threshold = multi_issue_threshold
        self.multi_issue_gap = multi_issue_gap
        self.use_centering = use_centering
        self.check_clauses = check_clauses
        self.clause_min_similarity = clause_min_similarity
        self.clause_min_confidence = clause_min_confidence
        self.clause_min_margin = clause_min_margin
        self.max_clauses = max_clauses
        self.enable_repeat_flag = enable_repeat_flag
        self.repeat_threshold = repeat_threshold
        self.repeat_window_hours = repeat_window_hours

        self._center_sig: tuple[tuple[int, str], ...] | None = None
        self._civic_mean: list[float] | None = None
        self._centered_refs: list[list[float]] = []

    def _get_centering_state(
        self,
        references: list[dict[str, Any]],
    ) -> tuple[list[float] | None, list[list[float]]]:
        sig = tuple((int(r["id"]), str(r.get("department") or "")) for r in references)
        if sig == self._center_sig:
            return self._civic_mean, self._centered_refs

        civic_vecs = [r["embedding"] for r in references if r.get("department") != MANUAL_REVIEW]
        if len(civic_vecs) < 2:
            self._center_sig = sig
            self._civic_mean = None
            self._centered_refs = []
            return None, []

        mean_vec = _mean_vector(civic_vecs)
        centered = [_sub_vector(r["embedding"], mean_vec) for r in references]
        self._center_sig = sig
        self._civic_mean = mean_vec
        self._centered_refs = centered
        return mean_vec, centered

    @staticmethod
    def _rank_records(
        query_embedding: list[float],
        records: list[dict[str, Any]],
        *,
        civic_mean: list[float] | None = None,
        centered_refs: list[list[float]] | None = None,
    ) -> tuple[float, list[dict[str, Any]]]:
        """Return (max_raw_similarity_across_all_refs, ranked_matches)."""
        use_ctr = (
            civic_mean is not None
            and centered_refs is not None
            and len(centered_refs) == len(records)
        )
        centered_q = _sub_vector(query_embedding, civic_mean) if use_ctr else None  # type: ignore[arg-type]

        raw_top = -1.0
        ranked: list[dict[str, Any]] = []
        for idx, record in enumerate(records):
            raw_score = cosine(query_embedding, record["embedding"])
            if raw_score > raw_top:
                raw_top = raw_score
            rank_score = (
                cosine(centered_q, centered_refs[idx])  # type: ignore[arg-type]
                if use_ctr
                else raw_score
            )
            ranked.append(
                {
                    "id": record["id"],
                    "complaint_text": record["complaint_text"],
                    "department": record.get("department"),
                    "language": record.get("language"),
                    "similarity": rank_score,
                    "raw_similarity": raw_score,
                }
            )
        ranked.sort(key=lambda item: item["similarity"], reverse=True)
        return raw_top, ranked

    def _classify(
        self,
        query_embedding: list[float],
        *,
        top_k: int,
        min_similarity: float,
        min_confidence: float,
        min_margin: float,
        multi_issue_threshold: float,
        multi_issue_gap: float,
        use_centering: bool | None = None,
        match_floor: float | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        references = self.database.get_reference_complaints()
        if not references:
            return {
                "routed_department": MANUAL_REVIEW,
                "predicted_department": MANUAL_REVIEW,
                "suggested_department": None,
                "confidence": 0.0,
                "margin": 0.0,
                "top_similarity": 0.0,
                "centered_top_similarity": None,
                "use_centering": False,
                "department_scores": {},
                "multi_issue_candidates": [],
                "matches": [],
                "needs_review": True,
                "review_reason": "No labelled reference complaints have been imported yet.",
            }

        ctr_enabled = self.use_centering if use_centering is None else use_centering
        floor = self.match_floor if match_floor is None else match_floor
        temp = self.temperature if temperature is None else temperature

        civic_mean, centered_refs = (
            self._get_centering_state(references) if ctr_enabled else (None, [])
        )
        raw_top, ranked = self._rank_records(
            query_embedding,
            references,
            civic_mean=civic_mean,
            centered_refs=centered_refs if civic_mean is not None else None,
        )
        matches = ranked[:top_k]
        rank_top = matches[0]["similarity"]
        eligible = [match for match in matches if match["similarity"] >= floor]

        if not eligible:
            return {
                "routed_department": MANUAL_REVIEW,
                "predicted_department": MANUAL_REVIEW,
                "suggested_department": None,
                "confidence": 0.0,
                "margin": 0.0,
                "top_similarity": raw_top,
                "centered_top_similarity": rank_top if civic_mean is not None else None,
                "use_centering": civic_mean is not None,
                "department_scores": {},
                "multi_issue_candidates": [],
                "matches": matches,
                "needs_review": True,
                "review_reason": (
                    f"Best similarity ({rank_top:.2f}) fell below the matching floor ({floor:.2f})."
                ),
            }

        # Temperature-scaled softmax prevents weak common-department clusters
        # from outweighing a single strong rare-department match.
        dept_weights: dict[str, float] = {}
        dept_counts: dict[str, int] = {}
        dept_best: dict[str, float] = {}
        for match in eligible:
            dept = str(match["department"])
            weight = math.exp((match["similarity"] - rank_top) / temp)
            dept_weights[dept] = dept_weights.get(dept, 0.0) + weight
            dept_counts[dept] = dept_counts.get(dept, 0) + 1
            dept_best[dept] = max(dept_best.get(dept, -1.0), match["similarity"])

        total_weight = sum(dept_weights.values())
        sorted_depts = sorted(dept_weights.items(), key=lambda item: item[1], reverse=True)
        winner, winning_weight = sorted_depts[0]
        runner_up_weight = sorted_depts[1][1] if len(sorted_depts) > 1 else 0.0
        confidence = winning_weight / total_weight
        margin = (winning_weight - runner_up_weight) / total_weight

        department_scores = {
            dept: {
                "score": weight / total_weight,
                "matching_examples": dept_counts[dept],
                "best_similarity": dept_best[dept],
            }
            for dept, weight in sorted_depts
        }

        strong_civic = [
            (dept, sim)
            for dept, sim in sorted(dept_best.items(), key=lambda item: item[1], reverse=True)
            if dept != MANUAL_REVIEW
            and sim >= multi_issue_threshold
            and (rank_top - sim) <= multi_issue_gap
        ]
        multi_issue_candidates = [dept for dept, _ in strong_civic] if len(strong_civic) >= 2 else []

        reasons: list[str] = []
        if winner == MANUAL_REVIEW:
            reasons.append(
                "Closest match belongs to the Manual Review category (out-of-domain, vague, or misleading)"
            )
        if raw_top < min_similarity:
            reasons.append(
                f"Best raw similarity ({raw_top:.2f}) is below minimum threshold ({min_similarity:.2f})"
            )
        if confidence < min_confidence:
            reasons.append(
                f"Vote confidence ({confidence:.0%}) is below threshold ({min_confidence:.0%})"
            )
        if margin < min_margin:
            reasons.append(f"Leading departments are too close (margin {margin:.0%})")
        if multi_issue_candidates:
            reasons.append(f"Possible multi-department complaint: {', '.join(multi_issue_candidates)}")

        needs_review = bool(reasons)
        routed_department = MANUAL_REVIEW if needs_review else winner
        suggested_department = next((dept for dept, _ in sorted_depts if dept != MANUAL_REVIEW), None)

        return {
            "routed_department": routed_department,
            "predicted_department": routed_department,
            "suggested_department": suggested_department,
            "confidence": confidence,
            "margin": margin,
            "top_similarity": raw_top,
            "centered_top_similarity": rank_top if civic_mean is not None else None,
            "use_centering": civic_mean is not None,
            "department_scores": department_scores,
            "multi_issue_candidates": multi_issue_candidates,
            "matches": matches,
            "needs_review": needs_review,
            "review_reason": "; ".join(reasons) if reasons else None,
        }

    def _run_clause_multi_issue_check(
        self,
        cleaned_text: str,
        *,
        top_k: int,
        use_centering: bool | None,
        match_floor: float | None,
        temperature: float | None,
    ) -> tuple[list[str], list[dict[str, Any]], int]:
        """Probe individual clauses to catch dual-department complaints."""
        clauses = split_clauses(cleaned_text, max_clauses=self.max_clauses)
        if not clauses:
            return [], [], 0

        clause_depts: set[str] = set()
        clause_findings: list[dict[str, Any]] = []
        fresh_calls = 0

        for clause in clauses:
            vec, cached = self.embedding_client.embed_with_meta(clause)
            if not cached:
                fresh_calls += 1
            c_res = self._classify(
                vec,
                top_k=top_k,
                min_similarity=self.min_similarity,
                min_confidence=self.clause_min_confidence,
                min_margin=self.clause_min_margin,
                multi_issue_threshold=1.0,
                multi_issue_gap=0.0,
                use_centering=use_centering,
                match_floor=match_floor,
                temperature=temperature,
            )
            dept = c_res["routed_department"]
            accepted = (
                not c_res["needs_review"]
                and dept != MANUAL_REVIEW
                and c_res["top_similarity"] >= self.clause_min_similarity
            )
            if accepted:
                clause_depts.add(dept)
            clause_findings.append(
                {
                    "clause": clause,
                    "department": dept,
                    "raw_similarity": round(float(c_res["top_similarity"]), 4),
                    "confidence": round(float(c_res["confidence"]), 4),
                    "accepted": accepted,
                }
            )

        return (sorted(clause_depts) if len(clause_depts) >= 2 else []), clause_findings, fresh_calls

    def _find_repeat_alerts(
        self,
        query_embedding: list[float],
        *,
        routed_department: str,
        language: str | None = None,
        ward: str | None = None,
        limit: int = 3,
    ) -> dict[str, Any]:
        """Non-blocking, ward- and time-aware repeat advisory (0 extra API calls)."""
        empty: dict[str, Any] = {
            "repeat_flag": None,
            "repeat_of_id": None,
            "repeat_alerts": [],
            "other_ward_matches": [],
        }
        if not self.enable_repeat_flag or routed_department == MANUAL_REVIEW:
            return empty

        candidates = self.database.get_recent_submitted_for_repeats(
            department=routed_department,
            window_hours=self.repeat_window_hours,
        )
        q_ward = " ".join((ward or "").lower().split())
        q_lang = (language or "").strip().lower()

        alerts: list[dict[str, Any]] = []
        other_ward: list[dict[str, Any]] = []
        for rec in candidates:
            emb = rec["embedding"]
            if len(emb) != len(query_embedding):
                continue
            raw_sim = cosine(query_embedding, emb)
            if raw_sim < self.repeat_threshold:
                continue

            c_ward = " ".join((rec.get("ward") or "").lower().split())
            c_lang = (rec.get("language") or "").strip().lower()
            cross_lingual = (
                bool(q_lang)
                and bool(c_lang)
                and q_lang != c_lang
                and q_lang != "other / code-mixed"
                and c_lang != "other / code-mixed"
            )
            if q_ward and c_ward and q_ward != c_ward:
                ward_status = "different_ward"
            elif q_ward and c_ward:
                ward_status = "same_ward"
            else:
                ward_status = "unverified_location"

            entry = {
                "id": int(rec["id"]),
                "complaint_text": rec["complaint_text"],
                "department": rec["department"],
                "language": rec.get("language"),
                "ward": rec.get("ward"),
                "created_at": rec.get("created_at"),
                "raw_similarity": round(raw_sim, 4),
                "ward_status": ward_status,
                "cross_lingual": cross_lingual,
            }
            if ward_status == "different_ward":
                other_ward.append(entry)
            else:
                alerts.append(entry)

        alerts.sort(
            key=lambda x: (x["ward_status"] == "same_ward", x["raw_similarity"]),
            reverse=True,
        )
        other_ward.sort(key=lambda x: x["raw_similarity"], reverse=True)
        alerts = alerts[:limit]
        other_ward = other_ward[:limit]

        if not alerts:
            return {**empty, "other_ward_matches": other_ward}

        top = alerts[0]
        repeat_flag = (
            "possible_repeat"
            if top["ward_status"] == "same_ward"
            else "possible_repeat_unverified_location"
        )
        return {
            "repeat_flag": repeat_flag,
            "repeat_of_id": top["id"],
            "repeat_alerts": alerts,
            "other_ward_matches": other_ward,
        }

    def analyze_complaint(
        self,
        complaint_text: str,
        *,
        language: str | None = None,
        ward: str | None = None,
        top_k: int | None = None,
        min_similarity: float | None = None,
        min_confidence: float | None = None,
        min_margin: float | None = None,
        multi_issue_threshold: float | None = None,
        multi_issue_gap: float | None = None,
        use_centering: bool | None = None,
        match_floor: float | None = None,
        temperature: float | None = None,
        check_clauses: bool | None = None,
    ) -> tuple[dict[str, Any], list[float] | None]:
        """Preprocess and classify a complaint without persisting it."""
        prep = preprocess_complaint(complaint_text, run_gates=True)

        if prep.hard_manual_review:
            return (
                {
                    "complaint_text": prep.raw_text.strip(),
                    "cleaned_text": prep.cleaned_text,
                    "routed_department": MANUAL_REVIEW,
                    "predicted_department": MANUAL_REVIEW,
                    "suggested_department": None,
                    "confidence": 0.0,
                    "margin": 0.0,
                    "top_similarity": 0.0,
                    "centered_top_similarity": None,
                    "use_centering": self.use_centering if use_centering is None else use_centering,
                    "department_scores": {},
                    "multi_issue_candidates": [],
                    "clause_findings": [],
                    "matches": [],
                    "repeat_flag": None,
                    "repeat_of_id": None,
                    "repeat_alerts": [],
                    "other_ward_matches": [],
                    "needs_review": True,
                    "review_reason": "; ".join(prep.reasons) or "Flagged by input guardrails.",
                    "preprocessing": prep.to_dict(),
                    "api_called": False,
                    "http_calls": 0,
                    "clause_api_calls": 0,
                    "from_cache": False,
                    "prefiltered": True,
                },
                None,
            )

        selected_k = top_k if top_k is not None else self.top_k
        query_embedding, from_cache = self.embedding_client.embed_with_meta(prep.cleaned_text)
        classification = self._classify(
            query_embedding,
            top_k=selected_k,
            min_similarity=min_similarity if min_similarity is not None else self.min_similarity,
            min_confidence=min_confidence if min_confidence is not None else self.min_confidence,
            min_margin=min_margin if min_margin is not None else self.min_margin,
            multi_issue_threshold=(
                multi_issue_threshold if multi_issue_threshold is not None else self.multi_issue_threshold
            ),
            multi_issue_gap=multi_issue_gap if multi_issue_gap is not None else self.multi_issue_gap,
            use_centering=use_centering,
            match_floor=match_floor,
            temperature=temperature,
        )

        clause_findings: list[dict[str, Any]] = []
        clause_api_calls = 0
        run_clauses = self.check_clauses if check_clauses is None else check_clauses
        if run_clauses and not classification["needs_review"]:
            detected_depts, clause_findings, clause_api_calls = self._run_clause_multi_issue_check(
                prep.cleaned_text,
                top_k=selected_k,
                use_centering=use_centering,
                match_floor=match_floor,
                temperature=temperature,
            )
            if detected_depts:
                classification["needs_review"] = True
                classification["routed_department"] = MANUAL_REVIEW
                classification["predicted_department"] = MANUAL_REVIEW
                classification["multi_issue_candidates"] = detected_depts
                classification["review_reason"] = (
                    "Multi-department complaint detected across clauses: "
                    + ", ".join(detected_depts)
                )

        # Runs after clause escalation so Manual Review tickets are never flagged as repeats.
        repeat_info = self._find_repeat_alerts(
            query_embedding,
            routed_department=classification["routed_department"],
            language=language,
            ward=ward,
        )

        total_http_calls = (0 if from_cache else 1) + clause_api_calls
        return (
            {
                "complaint_text": prep.raw_text.strip(),
                "cleaned_text": prep.cleaned_text,
                **classification,
                **repeat_info,
                "clause_findings": clause_findings,
                "preprocessing": prep.to_dict(),
                "api_called": total_http_calls > 0,
                "http_calls": total_http_calls,
                "clause_api_calls": clause_api_calls,
                "from_cache": total_http_calls == 0,
                "prefiltered": False,
            },
            query_embedding,
        )

    def submit_complaint(
        self,
        complaint_text: str,
        language: str | None = None,
        ward: str | None = None,
        **threshold_overrides: Any,
    ) -> dict[str, Any]:
        """Preprocess, classify, check repeat advisory, and persist a citizen complaint."""
        result, embedding = self.analyze_complaint(
            complaint_text,
            language=language,
            ward=ward,
            **threshold_overrides,
        )
        status = "manual_review" if result["needs_review"] else "routed"

        complaint_id = self.database.add_submitted_complaint(
            complaint_text=result["complaint_text"],
            cleaned_text=result["cleaned_text"],
            embedding=embedding,
            department=result["routed_department"],
            suggested_department=result.get("suggested_department"),
            language=language,
            ward=ward,
            status=status,
            review_reason=result.get("review_reason"),
            flags=result["preprocessing"]["flags"],
            top_similarity=None if result["prefiltered"] else result["top_similarity"],
            confidence=None if result["prefiltered"] else result["confidence"],
            margin=None if result["prefiltered"] else result["margin"],
            api_called=result["api_called"],
            repeat_of_id=result.get("repeat_of_id"),
            repeat_flag=result.get("repeat_flag"),
        )
        result["complaint_id"] = complaint_id
        result["status"] = status
        result["language"] = language
        result["ward"] = (ward or "").strip() or None
        return result

    def import_labelled_csv(
        self,
        csv_path: str | Path,
        *,
        text_column: str = "complaint_text",
        department_column: str = "department",
        language_column: str = "language",
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> int:
        """Normalize, embed, and atomically import labelled CSV reference examples."""
        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset not found: {path}")

        rows: list[dict[str, str | None]] = []
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if (
                not reader.fieldnames
                or text_column not in reader.fieldnames
                or department_column not in reader.fieldnames
            ):
                raise ValueError(
                    f"CSV must contain '{text_column}' and '{department_column}' columns."
                )
            for line_number, row in enumerate(reader, start=2):
                raw_text = (row.get(text_column) or "").strip()
                department = (row.get(department_column) or "").strip()
                if not raw_text or not department:
                    raise ValueError(
                        f"Missing complaint text or department on CSV line {line_number}."
                    )
                prep = preprocess_complaint(raw_text, run_gates=False)
                if not prep.cleaned_text:
                    raise ValueError(
                        f"Complaint text became empty after cleaning on CSV line {line_number}."
                    )
                rows.append(
                    {
                        "complaint_text": raw_text,
                        "cleaned_text": prep.cleaned_text,
                        "department": department,
                        "language": (row.get(language_column) or "").strip() or None,
                    }
                )

        if not rows:
            raise ValueError("CSV contains no complaint rows.")

        vectors = self.embedding_client.embed_documents(
            [str(row["cleaned_text"]) for row in rows],
            progress_callback=progress_callback,
        )
        records = [{**row, "embedding": vector} for row, vector in zip(rows, vectors)]
        return self.database.add_reference_complaints(records)  