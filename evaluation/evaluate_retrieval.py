"""Retrieval evaluation: Hit@K and MRR with an optional rule-rerank ablation."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.rag_service import RagService  # noqa: E402

EVAL_PATH = ROOT / "evaluation" / "eval_set.json"


def load_eval_items(path: Path = EVAL_PATH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def _is_relevant(hit: dict, expected_prefixes: list[str]) -> bool:
    return any(hit["id"].startswith(prefix) for prefix in expected_prefixes)


def evaluate(service: RagService | None = None, use_rerank: bool = True, top_k: int = 5) -> dict:
    service = service or RagService()
    items = load_eval_items()
    details = []
    hit_at = {1: 0, 3: 0, 5: 0}
    mrr_total = 0.0

    for item in items:
        hits = service.search(item["question"], top_k=top_k, use_rerank=use_rerank)
        rank = None
        for index, hit in enumerate(hits, start=1):
            if _is_relevant(hit, item["expected_sources"]):
                rank = index
                break
        if rank:
            for k in hit_at:
                if rank <= k:
                    hit_at[k] += 1
            mrr_total += 1.0 / rank
        details.append({
            "id": item["id"],
            "question": item["question"],
            "rank": rank,
            "top_ids": [hit["id"] for hit in hits[:3]],
        })

    total = len(items)
    return {
        "mode": f"{service.retriever.backend}{'+rerank' if use_rerank else '_no_rerank'}",
        "queries": total,
        "hit_at_1": round(hit_at[1] / total, 4) if total else 0.0,
        "hit_at_3": round(hit_at[3] / total, 4) if total else 0.0,
        "hit_at_5": round(hit_at[5] / total, 4) if total else 0.0,
        "mrr": round(mrr_total / total, 4) if total else 0.0,
        "details": details,
    }


def print_report(result: dict, verbose: bool = True) -> None:
    print(f"\nMode: {result['mode']} | queries={result['queries']}")
    print(
        f"Hit@1={result['hit_at_1']:.1%}  "
        f"Hit@3={result['hit_at_3']:.1%}  "
        f"Hit@5={result['hit_at_5']:.1%}  "
        f"MRR={result['mrr']:.3f}"
    )
    if verbose:
        for item in result["details"]:
            status = f"HIT@{item['rank']}" if item["rank"] else "MISS"
            print(f"  {status:6s} {item['id']} {item['question']} -> {', '.join(item['top_ids'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate JD knowledge-base retrieval.")
    parser.add_argument("--no-rerank", action="store_true", help="disable rule rerank")
    parser.add_argument("--ablation", action="store_true", help="compare with/without rule rerank")
    args = parser.parse_args()

    service = RagService()
    print(f"Knowledge base: {service.stats()}")
    if args.ablation:
        print_report(evaluate(service, use_rerank=False), verbose=False)
        print_report(evaluate(service, use_rerank=True), verbose=True)
    else:
        print_report(evaluate(service, use_rerank=not args.no_rerank), verbose=True)


if __name__ == "__main__":
    main()
