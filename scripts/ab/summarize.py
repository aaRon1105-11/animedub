"""Table of the A/B metrics: baseline + every finished work/ab/abN variant.

Usage: python work/ab/summarize.py  (writes work/ab/summary.md and prints it)
"""
import json
import statistics as st
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # repo root (scripts/ab/..)
RUNS = [("baseline 38f028d", ROOT / "work" / "witchhat03_653_120")] + [
    (p.name, p) for p in sorted((ROOT / "work" / "ab").glob("ab[0-9]*")) if p.is_dir()]


def _med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 3) if xs else None


def row(name, wd):
    rep = wd / "eval" / "report.json"
    if not rep.is_file():
        return None
    r = json.loads(rep.read_text(encoding="utf-8"))
    lines = r["lines"]
    pairs = [(l["our_f0_range_st"], l["ja_f0_range_st"]) for l in lines
             if l.get("our_f0_range_st") is not None and l.get("ja_f0_range_st") is not None]
    job = json.loads((wd / "job.json").read_text(encoding="utf-8"))
    segs = [s for s in job["segments"] if s.get("kind", "speech") == "speech" and s.get("en")]
    routes = {}
    for s in segs:
        k = (s.get("tts_params") or {}).get("route", "audio")
        routes[k] = routes.get(k, 0) + 1
    reranked = sum(1 for s in segs if (s.get("tts_params") or {}).get("rerank"))
    return {
        "variant": name,
        "settings": job.get("settings") or {},
        "lines": len(lines),
        "f0_r": r["summary"]["prosody"]["f0_range_corr_vs_ja"],
        "energy_med": _med([l.get("energy_contour_corr") for l in lines]),
        "energy_mean": r["summary"]["prosody"]["energy_contour_corr_mean"],
        "ecapa": r["summary"]["voice"]["mean_cos_vs_ja"],
        "dur_ratio_med": r["summary"]["timing"]["dur_ratio_ja_median"],
        "f0_range_med_ours_ja": (_med([a for a, _ in pairs]), _med([b for _, b in pairs])),
        "f0_abs_err_st": _med([abs(a - b) for a, b in pairs]),
        "onset_med_ms": r["summary"]["timing"]["onset_abs_median_ms"],
        "chrf": (r["summary"].get("translation") or {}).get("chrf_mean")
                or _med([l.get("chrf") for l in lines]),
        "routes": routes,
        "reranked": reranked,
    }


def main():
    rows = [x for n, wd in RUNS if (x := row(n, wd))]
    head = ("| variant | lines | f0-range r | energy med | energy mean | ECAPA | dur ratio med "
            "| f0 range med ours/JA (st) | |f0 range err| med | onset med ms | routes | reranked |")
    out = [head, "|" + "---|" * 12]
    for x in rows:
        o, j = x["f0_range_med_ours_ja"]
        out.append(f"| {x['variant']} | {x['lines']} | {x['f0_r']:.3f} | {x['energy_med']} | "
                   f"{x['energy_mean']:.3f} | {x['ecapa']:.3f} | {x['dur_ratio_med']} | {o}/{j} | "
                   f"{x['f0_abs_err_st']} | {x['onset_med_ms']} | {x['routes']} | {x['reranked']} |")
    out.append("")
    for x in rows:
        out.append(f"- {x['variant']}: settings {x['settings']}")
    text = "\n".join(out)
    (ROOT / "work" / "ab" / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
