"""Replay every logged GPT-5.4 run with its logged answers, without calling an LLM.

Each agent's prompt depends only on its question and depth, never on cache
contents, so the sequence of answers in a run is independent of the backend.
Feeding a run's logged answers back through the current code in the same order
therefore re-executes the run exactly, and lets the corrected harness and
baselines be applied to the original GPT-5.4 outputs.

    PYTHONHASHSEED=0 python experiments/replay_round2.py --verify   # old code: must match logs
    PYTHONHASHSEED=0 python experiments/replay_round2.py            # writes results/round3_replay/

PYTHONHASHSEED must be 0, as in the logged runs: BIC breaks ties among its
deepest eviction candidates with a hash of the state text (Methods).
"""
import argparse, json, os, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT), str(_ROOT / "src")]
import experiments.run_round2 as rr  # noqa: E402
from experiments.harness import run_instrumented  # noqa: E402
from experiments.research_decomposition import TaskConfig  # noqa: E402

SRC = _ROOT / "experiments" / "results" / "round2"
DST = _ROOT / "experiments" / "results" / "round3_replay"
KEYS = ("query_success_rate", "nonempty_success_rate",
        "semantic_reconstruction_quality", "reconstruction_quality")


def replay(rec):
    spec = rr.EXPERIMENTS[rec["experiment"]]
    answers = iter([p["original"] for p in rec["text_pairs"]])
    llm = lambda prompt: next(answers)  # noqa: E731
    cfg = TaskConfig(branching_factor=spec["branching"], max_depth=spec["depth"],
                     response_tokens=spec["max_tokens"], mode="llm", llm_callable=llm,
                     seed=rec["seed"], question=spec["question"],
                     access_order=rec["access_order"],
                     deterministic_content=spec.get("deterministic_content", False))
    backend = rr.build_backend(rec["backend"], rec["cache_size"], rr.make_executor(llm, spec["prompt"]))
    m = run_instrumented(rec["backend"], backend, cfg, log_text_pairs=True).to_dict()
    out = dict(rec)
    out.update(quality=m["quality"], text_pairs=m["text_pairs"], evictions=m.get("evictions", rec["evictions"]),
               replayed_from=rec.get("finished_utc"), final_cache_size=getattr(backend, "memory_size", None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true",
                    help="compare every replayed metric and per-agent score with the logs")
    a = ap.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("set PYTHONHASHSEED=0")
    DST.mkdir(exist_ok=True)
    bad = n = 0
    for f in sorted(SRC.glob("*.jsonl")):
        out = []
        for line in open(f):
            rec = json.loads(line)
            if not rec.get("valid", True):
                continue
            new = replay(rec); n += 1
            if a.verify:
                same = all(abs(rec["quality"][k] - new["quality"][k]) < 1e-4 for k in KEYS) and all(
                    p["category"] == q["category"] and abs(p["tfidf_cosine"] - q["tfidf_cosine"]) < 1e-4
                    for p, q in zip(rec["text_pairs"], new["text_pairs"]))
                if not same:
                    bad += 1
                    print("differs:", f.name, rec["backend"], rec["cache_size"], rec["seed"])
            out.append(new)
        if not a.verify:
            (DST / f.name).write_text("".join(json.dumps(r) + "\n" for r in out))
    print(f"{n} runs replayed" + (f"; {bad} differ from the logs" if a.verify else f"; written to {DST}"))


if __name__ == "__main__":
    main()
