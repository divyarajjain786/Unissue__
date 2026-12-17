"""Offline evaluation runner for CivicConnect.

Runs inside an isolated temporary SQLite database so production tickets in
`data/civicconnect.db` are never touched. Computes overall/civic accuracy,
per-class precision/recall/F1, confusion matrix, slice & language breakdowns,
cross-lingual top-1 retrieval accuracy, guardrail savings, latency stats,
and an optional raw-text (no preprocessing) ablation.

Usage:
    python evaluate.py
    python evaluate.py --ref data/complaints.csv --eval data/eval_complaints.csv --output data/eval_report.json
    python evaluate.py --no-cache
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.complaint_engine import MANUAL_REVIEW, ComplaintEngine
from src.database import ComplaintDatabase
from src.embedding import Param2EmbeddingClient

DEFAULT_REF_CSV = Path("data/complaints.csv")
DEFAULT_EVAL_CSV = Path("data/eval_complaints.csv")
DEFAULT_OUTPUT_JSON = Path("data/eval_report.json")
DEFAULT_CACHE_PATH = Path("data/embedding_cache.json")


class _DiskCachedEmbeddingClient:
    """Thin wrapper around Param2EmbeddingClient with optional JSON disk cache."""

    def __init__(
        self,
        base_client: Param2EmbeddingClient,
        cache_path: Path | None = None,
    ) -> None:
        self._base = base_client
        self._cache_path = cache_path
        self._disk_cache: dict[str, list[float]] = {}
        self.fresh_latencies_ms: list[float] = []
        self.fresh_calls: int = 0
        self.cache_hits: int = 0

        if cache_path and cache_path.is_file():
            try:
                loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._disk_cache = loaded
            except Exception:
                self._disk_cache = {}

    @property
    def model(self) -> str:
        return self._base.model

    def embed_with_meta(self, text: str) -> tuple[list[float], bool]:
        key = text.strip()
        if self._cache_path is not None and key in self._disk_cache:
            self.cache_hits += 1
            return self._disk_cache[key], True

        start = time.perf_counter()
        vec, from_mem_cache = self._base.embed_with_meta(key)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        if from_mem_cache:
            self.cache_hits += 1
        else:
            self.fresh_calls += 1
            self.fresh_latencies_ms.append(elapsed_ms)

        if self._cache_path is not None:
            self._disk_cache[key] = vec
        return vec, from_mem_cache

    def embed(self, text: str) -> list[float]:
        vec, _ = self.embed_with_meta(text)
        return vec

    def embed_documents(
        self,
        texts: list[str],
        *,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        total = len(texts)
        for idx, text in enumerate(texts, start=1):
            vectors.append(self.embed(text))
            if progress_callback is not None:
                progress_callback(idx, total)
        return vectors

    def save_cache(self) -> None:
        if self._cache_path is None:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_path.write_text(
            json.dumps(self._disk_cache, ensure_ascii=False),
            encoding="utf-8",
        )


def _load_eval_rows(eval_csv: Path) -> list[dict[str, str]]:
    if not eval_csv.is_file():
        raise FileNotFoundError(f"Evaluation CSV not found: {eval_csv}")

    rows: list[dict[str, str]] = []
    with eval_csv.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or "complaint_text" not in reader.fieldnames:
            raise ValueError("Evaluation CSV must contain a 'complaint_text' column.")
        expected_col = (
            "expected_department"
            if "expected_department" in reader.fieldnames
            else "department"
        )
        if expected_col not in reader.fieldnames:
            raise ValueError(
                "Evaluation CSV must contain 'expected_department' or 'department'."
            )

        for idx, row in enumerate(reader, start=1):
            text = (row.get("complaint_text") or "").strip()
            expected = (row.get(expected_col) or "").strip()
            if not text or not expected:
                continue
            rows.append(
                {
                    "id": str(idx),
                    "complaint_text": text,
                    "expected": expected,
                    "language": (row.get("language") or "Unknown").strip() or "Unknown",
                    "slice": (row.get("slice") or "general").strip() or "general",
                    "notes": (row.get("notes") or "").strip(),
                }
            )
    if not rows:
        raise ValueError(f"No valid evaluation rows found in {eval_csv}.")
    return rows


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(k)
    high = math.ceil(k)
    if low == high:
        return ordered[int(k)]
    return ordered[low] + (ordered[high] - ordered[low]) * (k - low)


def _compute_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    total = len(y_true)
    correct = sum(t == p for t, p in zip(y_true, y_pred))
    labels = sorted(set(y_true) | set(y_pred))

    per_class: dict[str, dict[str, Any]] = {}
    f1_values: list[float] = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        support = sum(1 for t in y_true if t == label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2.0 * precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        per_class[label] = {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        if support > 0:
            f1_values.append(f1)

    civic_indices = [i for i, t in enumerate(y_true) if t != MANUAL_REVIEW]
    mr_indices = [i for i, t in enumerate(y_true) if t == MANUAL_REVIEW]

    civic_correct = sum(1 for i in civic_indices if y_pred[i] == y_true[i])
    false_escalations = sum(1 for i in civic_indices if y_pred[i] == MANUAL_REVIEW)
    direct_misroutes = sum(
        1 for i in civic_indices if y_pred[i] != y_true[i] and y_pred[i] != MANUAL_REVIEW
    )
    mr_caught = sum(1 for i in mr_indices if y_pred[i] == MANUAL_REVIEW)

    civic_n = len(civic_indices)
    mr_n = len(mr_indices)

    return {
        "total": total,
        "correct": correct,
        "overall_accuracy": correct / total if total else 0.0,
        "civic_total": civic_n,
        "civic_accuracy": civic_correct / civic_n if civic_n else 0.0,
        "false_escalations": false_escalations,
        "false_escalation_rate": false_escalations / civic_n if civic_n else 0.0,
        "direct_misroutes": direct_misroutes,
        "direct_misroute_rate": direct_misroutes / civic_n if civic_n else 0.0,
        "manual_review_total": mr_n,
        "manual_review_recall": mr_caught / mr_n if mr_n else 0.0,
        "macro_f1": sum(f1_values) / len(f1_values) if f1_values else 0.0,
        "per_class": per_class,
    }


def _build_confusion_matrix(y_true: list[str], y_pred: list[str]) -> dict[str, dict[str, int]]:
    labels = sorted(set(y_true) | set(y_pred))
    matrix: dict[str, dict[str, int]] = {
        exp: {pred: 0 for pred in labels} for exp in labels
    }
    for exp, pred in zip(y_true, y_pred):
        matrix[exp][pred] += 1
    return matrix


def run_evaluation(
    ref_csv: str | Path = DEFAULT_REF_CSV,
    eval_csv: str | Path = DEFAULT_EVAL_CSV,
    *,
    output_json: str | Path | None = DEFAULT_OUTPUT_JSON,
    embedding_client: Param2EmbeddingClient | None = None,
    use_disk_cache: bool = True,
    cache_path: str | Path = DEFAULT_CACHE_PATH,
    run_ablation: bool = True,
    min_similarity: float = 0.55,
    min_confidence: float = 0.40,
    min_margin: float = 0.04,
    multi_issue_threshold: float = 0.55,
    multi_issue_gap: float = 0.02,
    use_centering: bool = True,
    check_clauses: bool = True,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run full offline evaluation and optionally save JSON report."""
    ref_path = Path(ref_csv)
    eval_path = Path(eval_csv)
    eval_rows = _load_eval_rows(eval_path)

    base_client = embedding_client or Param2EmbeddingClient()
    cached_client = _DiskCachedEmbeddingClient(
        base_client,
        cache_path=Path(cache_path) if use_disk_cache else None,
    )

    total_steps = len(eval_rows) * (2 if run_ablation else 1) + 1
    step = 0

    def _tick(msg: str) -> None:
        nonlocal step
        step += 1
        if progress_callback is not None:
            progress_callback(step, total_steps, msg)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_db = ComplaintDatabase(Path(tmp_dir) / "eval.db")
        engine = ComplaintEngine(
            cached_client,  # type: ignore[arg-type]
            tmp_db,
            min_similarity=min_similarity,
            min_confidence=min_confidence,
            min_margin=min_margin,
            multi_issue_threshold=multi_issue_threshold,
            multi_issue_gap=multi_issue_gap,
            use_centering=use_centering,
            check_clauses=check_clauses,
        )

        ref_count = engine.import_labelled_csv(ref_path)
        _tick(f"Embedded {ref_count} reference complaints")

        y_true: list[str] = []
        y_pred: list[str] = []
        y_raw_pred: list[str] = []
        prefiltered_flags: list[bool] = []
        mistakes: list[dict[str, Any]] = []

        slice_stats: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"count": 0, "correct": 0, "raw_correct": 0, "prefiltered": 0}
        )
        lang_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"count": 0, "correct": 0})
        xl_total = 0
        xl_correct = 0

        adv_total = 0
        adv_caught = 0
        adv_blocked_zero_api = 0
        adv_raw_caught = 0
        api_calls_saved = 0

        for row in eval_rows:
            text = row["complaint_text"]
            expected = row["expected"]
            lang = row["language"]
            slice_name = row["slice"]

            result, _ = engine.analyze_complaint(
                text,
                language=lang,
                min_similarity=min_similarity,
                min_confidence=min_confidence,
                min_margin=min_margin,
                multi_issue_threshold=multi_issue_threshold,
                multi_issue_gap=multi_issue_gap,
                use_centering=use_centering,
                check_clauses=check_clauses,
            )
            pred = str(result["routed_department"])
            is_prefiltered = bool(result.get("prefiltered"))

            y_true.append(expected)
            y_pred.append(pred)
            prefiltered_flags.append(is_prefiltered)

            if is_prefiltered:
                api_calls_saved += 1

            if slice_name == "adversarial":
                adv_total += 1
                if pred == MANUAL_REVIEW:
                    adv_caught += 1
                if is_prefiltered:
                    adv_blocked_zero_api += 1

            s_entry = slice_stats[slice_name]
            s_entry["count"] += 1
            if pred == expected:
                s_entry["correct"] += 1
            if is_prefiltered:
                s_entry["prefiltered"] += 1

            l_entry = lang_stats[lang]
            l_entry["count"] += 1
            if pred == expected:
                l_entry["correct"] += 1

            # Cross-lingual top-1 retrieval check (civic queries matched to a different language)
            matches = result.get("matches") or []
            if matches and expected != MANUAL_REVIEW:
                top_match = matches[0]
                match_lang = (top_match.get("language") or "").strip().lower()
                query_lang = lang.strip().lower()
                if (
                    match_lang
                    and query_lang
                    and match_lang != query_lang
                    and query_lang != "other / code-mixed"
                    and match_lang != "other / code-mixed"
                ):
                    xl_total += 1
                    if top_match.get("department") == expected:
                        xl_correct += 1

            _tick(f"Evaluated {row['id']}/{len(eval_rows)}")

            raw_pred: str | None = None
            if run_ablation:
                raw_vec, _ = cached_client.embed_with_meta(text)
                raw_cls = engine._classify(
                    raw_vec,
                    top_k=engine.top_k,
                    min_similarity=min_similarity,
                    min_confidence=min_confidence,
                    min_margin=min_margin,
                    multi_issue_threshold=multi_issue_threshold,
                    multi_issue_gap=multi_issue_gap,
                    use_centering=use_centering,
                )
                raw_pred = str(raw_cls["routed_department"])
                y_raw_pred.append(raw_pred)
                if raw_pred == expected:
                    s_entry["raw_correct"] += 1
                if slice_name == "adversarial" and raw_pred == MANUAL_REVIEW:
                    adv_raw_caught += 1
                _tick(f"Ablation {row['id']}/{len(eval_rows)}")

            if pred != expected:
                mistakes.append(
                    {
                        "id": int(row["id"]),
                        "slice": slice_name,
                        "language": lang,
                        "expected": expected,
                        "predicted": pred,
                        "raw_predicted": raw_pred,
                        "complaint_text": text,
                        "top_similarity": (
                            None if is_prefiltered else round(float(result.get("top_similarity", 0.0)), 4)
                        ),
                        "confidence": (
                            None if is_prefiltered else round(float(result.get("confidence", 0.0)), 4)
                        ),
                        "review_reason": result.get("review_reason"),
                    }
                )

    cached_client.save_cache()

    metrics = _compute_metrics(y_true, y_pred)
    ablation_raw = _compute_metrics(y_true, y_raw_pred) if run_ablation else None

    by_slice: list[dict[str, Any]] = []
    for name, st in sorted(slice_stats.items(), key=lambda kv: (-kv[1]["count"], kv[0])):
        acc = st["correct"] / st["count"] if st["count"] else 0.0
        entry: dict[str, Any] = {
            "slice": name,
            "count": st["count"],
            "correct": st["correct"],
            "accuracy": acc,
            "prefiltered": st["prefiltered"],
        }
        if run_ablation:
            raw_acc = st["raw_correct"] / st["count"] if st["count"] else 0.0
            entry["raw_accuracy"] = raw_acc
            entry["delta"] = acc - raw_acc
        by_slice.append(entry)

    by_language = [
        {
            "language": lang,
            "count": st["count"],
            "correct": st["correct"],
            "accuracy": st["correct"] / st["count"] if st["count"] else 0.0,
        }
        for lang, st in sorted(lang_stats.items(), key=lambda kv: (-kv[1]["count"], kv[0]))
    ]

    latencies = cached_client.fresh_latencies_ms
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "model": cached_client.model,
        "reference_csv": str(ref_path),
        "eval_csv": str(eval_path),
        "reference_count": ref_count,
        "config": {
            "min_similarity": min_similarity,
            "min_confidence": min_confidence,
            "min_margin": min_margin,
            "multi_issue_threshold": multi_issue_threshold,
            "multi_issue_gap": multi_issue_gap,
            "use_centering": use_centering,
            "check_clauses": check_clauses,
            "top_k": 5,
            "temperature": 0.12,
        },
        "metrics": metrics,
        "ablation_raw": ablation_raw,
        "guardrails": {
            "adversarial_total": adv_total,
            "adversarial_caught": adv_caught,
            "adversarial_blocked_zero_api": adv_blocked_zero_api,
            "adversarial_raw_caught": adv_raw_caught if run_ablation else None,
            "api_calls_saved": api_calls_saved,
        },
        "latency_and_calls": {
            "mean_ms": statistics.mean(latencies) if latencies else 0.0,
            "p50_ms": _percentile(latencies, 50),
            "p95_ms": _percentile(latencies, 95),
            "fresh_api_calls": cached_client.fresh_calls,
            "cache_hits": cached_client.cache_hits,
        },
        "cross_lingual_retrieval": {
            "cross_lingual_top1_matches": xl_total,
            "correct": xl_correct,
            "accuracy": xl_correct / xl_total if xl_total else 0.0,
        },
        "by_slice": by_slice,
        "by_language": by_language,
        "confusion_matrix": _build_confusion_matrix(y_true, y_pred),
        "mistakes": mistakes,
    }

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return report


def _print_summary(report: dict[str, Any]) -> None:
    m = report["metrics"]
    g = report["guardrails"]
    lat = report["latency_and_calls"]
    print(f"Model: {report['model']} | Ref rows: {report['reference_count']} | Eval rows: {m['total']}")
    print(f"Overall accuracy:       {m['overall_accuracy']:.1%} ({m['correct']}/{m['total']})")
    print(f"Civic accuracy:         {m['civic_accuracy']:.1%} (n={m['civic_total']})")
    print(f"False escalations:      {m['false_escalation_rate']:.1%} ({m['false_escalations']})")
    print(f"Direct misroutes:       {m['direct_misroute_rate']:.1%} ({m['direct_misroutes']})")
    print(f"Manual Review recall:   {m['manual_review_recall']:.1%} (n={m['manual_review_total']})")
    print(f"Macro F1:               {m['macro_f1']:.1%}")
    print(
        f"Adversarial blocked:    {g['adversarial_blocked_zero_api']}/{g['adversarial_total']} "
        f"(0 API calls) | Caught total: {g['adversarial_caught']}/{g['adversarial_total']}"
    )
    print(
        f"Latency (fresh calls):  mean={lat['mean_ms']:.0f}ms p50={lat['p50_ms']:.0f}ms "
        f"p95={lat['p95_ms']:.0f}ms | fresh={lat['fresh_api_calls']} cache_hits={lat['cache_hits']}"
    )
    print(f"Mistakes:               {len(report['mistakes'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CivicConnect on a held-out CSV.")
    parser.add_argument("--ref", type=Path, default=DEFAULT_REF_CSV, help="Reference CSV path")
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL_CSV, help="Eval CSV path")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_JSON, help="Output JSON path")
    parser.add_argument("--no-cache", action="store_true", help="Disable disk embedding cache")
    parser.add_argument("--no-ablation", action="store_true", help="Skip raw-text ablation")
    parser.add_argument("--no-centering", action="store_true", help="Disable civic mean-centering")
    parser.add_argument("--no-clauses", action="store_true", help="Disable clause multi-issue check")
    parser.add_argument("--min-similarity", type=float, default=0.55)
    parser.add_argument("--min-confidence", type=float, default=0.40)
    parser.add_argument("--min-margin", type=float, default=0.04)
    parser.add_argument("--multi-issue-threshold", type=float, default=0.55)
    parser.add_argument("--multi-issue-gap", type=float, default=0.02)
    args = parser.parse_args()

    report = run_evaluation(
        args.ref,
        args.eval,
        output_json=args.output,
        use_disk_cache=not args.no_cache,
        run_ablation=not args.no_ablation,
        use_centering=not args.no_centering,
        check_clauses=not args.no_clauses,
        min_similarity=args.min_similarity,
        min_confidence=args.min_confidence,
        min_margin=args.min_margin,
        multi_issue_threshold=args.multi_issue_threshold,
        multi_issue_gap=args.multi_issue_gap,
    )
    _print_summary(report)
    print(f"Saved report to {args.output}")


if __name__ == "__main__":
    main()