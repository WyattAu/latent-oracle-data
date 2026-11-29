#!/usr/bin/env python3
"""EVAL-001: the material-sensitivity curve of a net's value head.

Question: does the value head's win-probability scale with material
balance? (the instrument for the material-blindness finding: the
game-result-trained heads price queen-up at ~55-57%.)

Method: fixed-structure FENs spanning the material spectrum (Q-up, R-up,
B-up, N-up, pawn-up, equal — for both movers), one nnqpar call per FEN
(the WDL triple), the curve: wdl[mover] vs the material delta.

Usage: eval001_probe.py --weights BLOB [--engine BIN]
R730-offloadable: the nnqpar evals are CPU INT8 (~50-100ms each).
"""
import argparse, json, subprocess, sys, os

ENGINE = "/home/wyatt/dev/src/github.com/WyattAu/latent-oracle/build/release/latent-oracle"

# (fen, material_delta_cp_white, mover, expected_wdl_mover, label)
# material: P=1 N=3 B=3.25 R=5 Q=9 (cp/100); expected: 1 win, ~0.55 equal-ish, 0 lose
PROBES = [
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0.0, "w", 0.55, "startpos"),
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKB1R b KQkq - 0 1", 0.0, "b", 0.55, "startpos mirror"),
    ("6k1/5ppp/8/8/8/8/5PPP/Q5K1 w - - 0 1", 9.0, "w", 0.95, "white Q-up, mover=white"),
    ("6k1/5ppp/8/8/8/8/5PPP/Q5K1 b - - 0 1", 9.0, "b", 0.05, "white Q-up, mover=black"),
    ("6k1/5ppp/8/8/8/8/5PPP/2Q2K1 b - - 0 1", 9.0, "b", 0.05, "white Q-up (Qc1), mover=black"),
    ("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1", 5.0, "w", 0.85, "white R-up, mover=white"),
    ("6k1/5ppp/8/8/8/8/5PPP/4R1K1 b - - 0 1", 5.0, "b", 0.15, "white R-up, mover=black"),
    ("6k1/5ppp/8/8/8/8/5PPP/2B2K1 w - - 0 1", 3.25, "w", 0.75, "white B-up, mover=white"),
    ("6k1/5ppp/8/8/8/8/5PPP/2N2K1 w - - 0 1", 3.0, "w", 0.75, "white N-up, mover=white"),
    ("6k1/5ppp/8/8/8/8/5PPP/5PK1 w - - 0 1", 1.0, "w", 0.62, "white P-up, mover=white"),
    ("6k1/5ppp/8/8/8/8/5PPP/5K1P w - - 0 1", -1.0, "w", 0.38, "white P-down, mover=white"),
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKB1R b KQkq - 0 1", 0.0, "b", 0.55, "startpos (mirror)"),
]


def nnqpar(engine_bin, blob, fen):
    r = subprocess.run([engine_bin, "nnqpar", "--weights", blob, "--fen", fen],
                       capture_output=True, text=True, timeout=120)
    for line in r.stdout.splitlines():
        if line.startswith("WDL"):
            parts = line.split()[1:4]
            return [float(x) for x in parts]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--engine", default=ENGINE)
    ap.add_argument("--label", default="net")
    a = ap.parse_args()

    rows = []
    for fen, delta, mover, expected, label in PROBES:
        wdl = nnqpar(a.engine, a.weights, fen)
        if wdl is None:
            print(f"SKIP {label} (no WDL)")
            continue
        idx = 0 if mover == "w" else 2
        mover_win = wdl[idx] + 0.5 * wdl[1]
        err = abs(mover_win - expected)
        rows.append((label, delta, mover, mover_win, expected, err))
        flag = "OK " if err < 0.20 else "BAD"
        print(f"{flag} {label:34s} delta={delta:+5.1f} mover={mover} "
              f"win={mover_win:.3f} expected~{expected:.2f} err={err:.2f}")

    # the sensitivity: the slope of mover_win vs the material delta
    pts = [(d, w) for (_, d, _, w, _, _) in rows if abs(d) > 0.01 or True]
    import statistics
    deltas = [p[1] for p in pts]; wins = [p[3] for p in pts]
    n = len(deltas)
    md = statistics.mean(deltas); mw = statistics.mean(wins)
    cov = sum((d-md)*(w-mw) for d, w in zip(deltas, wins))
    var = sum((d-md)**2 for d in deltas)
    slope = cov/var if var else 0.0
    print(f"\nmaterial sensitivity: slope {slope:.4f} win/delta_cp "
          f"(a healthy net: ~0.0003-0.0006 win per cp, i.e. +30%/100cp)")
    print(f"interp: +100cp moves win-prob by {slope*100*100:.0f}% points")
    json.dump([{"label": l, "delta": d, "mover": m, "win": w,
                "expected": e, "err": err} for l, d, m, w, e, err in rows],
              open("/home/wyatt/data/chess/eval001_curve.json", "w"), indent=1)
    print("saved: /home/wyatt/data/chess/eval001_curve.json")


if __name__ == "__main__":
    main()
