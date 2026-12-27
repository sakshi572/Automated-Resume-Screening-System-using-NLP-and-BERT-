"""Compare automated resume screening ranking against a manual ranking.

Computes:
  - Spearman's rank correlation (rho)
  - Kendall's tau (tau)
  - Top-K overlap (default K=3)
  - Side-by-side rank comparison table

Usage:
  python scripts/compare_rankings.py
  python scripts/compare_rankings.py --tfidf   # force TF-IDF fallback mode
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scipy.stats import kendalltau, spearmanr

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import SAMPLES_DIR
from backend.extractor import extract_jd_requirements, load_skills_catalog
from backend.matcher import SemanticMatcher
from backend.parser import parse_resume_bytes
from backend.scorer import score_candidate


def compare(
    samples_dir: Path = SAMPLES_DIR,
    manual_file: Path | None = None,
    force_tfidf: bool = False,
    top_k: int = 3,
) -> dict:
    manual_path = manual_file or (samples_dir / "manual_ranking.json")
    if not manual_path.exists():
        raise FileNotFoundError(
            f"Manual ranking file not found at {manual_path}. "
            "Run `python scripts/generate_samples.py` first."
        )

    manual_data = json.loads(manual_path.read_text(encoding="utf-8"))
    jd_path = samples_dir / manual_data.get("job_description_file", "sample_job_description.txt")
    jd_text = jd_path.read_text(encoding="utf-8")

    catalog = load_skills_catalog()
    jd_reqs = extract_jd_requirements(jd_text, catalog=catalog)
    matcher = SemanticMatcher(auto_load=not force_tfidf, force_tfidf=force_tfidf)

    results = []
    manual_rank_map = {
        entry["filename"]: int(entry["manual_rank"])
        for entry in manual_data["candidates"]
    }

    for entry in manual_data["candidates"]:
        fname = entry["filename"]
        fpath = samples_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Sample resume missing: {fpath}")
        text = parse_resume_bytes(fname, fpath.read_bytes())
        scored = score_candidate(
            job_description=jd_text,
            resume_text=text,
            filename=fname,
            matcher=matcher,
            catalog=catalog,
            jd_requirements=jd_reqs,
        )
        results.append(scored)

    results.sort(
        key=lambda c: (
            -c["total_score"],
            -c["scores"]["skills"],
            -c["experience"]["total_years"],
            c["original_filename"].lower(),
        )
    )

    rows = []
    manual_ranks = []
    system_ranks = []
    for sys_rank, cand in enumerate(results, start=1):
        fname = cand["original_filename"]
        man_rank = manual_rank_map[fname]
        manual_ranks.append(man_rank)
        system_ranks.append(sys_rank)
        rows.append(
            {
                "filename": fname,
                "name": cand["display_name"],
                "system_rank": sys_rank,
                "manual_rank": man_rank,
                "diff": man_rank - sys_rank,
                "total_score": cand["total_score"],
                "skills": cand["scores"]["skills"],
                "similarity": cand["scores"]["similarity"],
                "experience": cand["scores"]["experience"],
                "certifications": cand["scores"]["certifications"],
                "exp_years": cand["experience"]["total_years"],
            }
        )

    rho, rho_p = spearmanr(manual_ranks, system_ranks)
    tau, tau_p = kendalltau(manual_ranks, system_ranks)

    k = min(top_k, len(rows))
    sys_topk = {r["filename"] for r in rows if r["system_rank"] <= k}
    man_topk = {r["filename"] for r in rows if r["manual_rank"] <= k}
    overlap = len(sys_topk & man_topk)

    return {
        "method": matcher.method,
        "spearman_rho": round(float(rho), 4),
        "spearman_p": round(float(rho_p), 4),
        "kendall_tau": round(float(tau), 4),
        "kendall_p": round(float(tau_p), 4),
        "top_k": k,
        "top_k_overlap": overlap,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare system ranking with manual ranking (Spearman rho & Kendall tau)."
    )
    parser.add_argument("--samples-dir", type=Path, default=SAMPLES_DIR)
    parser.add_argument("--manual-file", type=Path, default=None)
    parser.add_argument("--tfidf", action="store_true", help="Force TF-IDF fallback mode")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    report = compare(
        samples_dir=args.samples_dir,
        manual_file=args.manual_file,
        force_tfidf=args.tfidf,
        top_k=args.top_k,
    )

    print(f"\nSimilarity Method: {report['method']}")
    print("=" * 92)
    print(f"{'Sys':>3} {'Man':>3} {'Diff':>5} {'Total':>7} {'Sk':>5} {'Sim':>5} {'Exp':>5} {'Cert':>5} {'Yrs':>5}  Candidate (File)")
    print("-" * 92)
    for r in report["rows"]:
        print(
            f"{r['system_rank']:>3} {r['manual_rank']:>3} {r['diff']:>+5} "
            f"{r['total_score']:>7.2f} {r['skills']:>5.1f} {r['similarity']:>5.1f} "
            f"{r['experience']:>5.1f} {r['certifications']:>5.1f} {r['exp_years']:>5.1f}  "
            f"{r['name']} ({r['filename']})"
        )
    print("=" * 92)
    print(f"Spearman's rho: {report['spearman_rho']:.4f} (p={report['spearman_p']:.4f})")
    print(f"Kendall's tau:  {report['kendall_tau']:.4f} (p={report['kendall_p']:.4f})")
    print(f"Top-{report['top_k']} overlap:  {report['top_k_overlap']} / {report['top_k']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
