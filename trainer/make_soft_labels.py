#!/usr/bin/env python3
"""Soft policy labels from Stockfish multiPV (the 'AV softened' idea).

The measured unlearnability of single-SF-move targets (match 0.035) is
because a deep-SF best move is often the ONLY winning move — the policy
CE pushes the net toward an unreachable point. DeepNoc's own BC-9M (65.7%)
trained on *game moves* — soft by construction.

This script: for each BC-slice position, run SF multiPV=K at fixed nodes;
convert the multipv cp scores into a soft target distribution
(w = softmax over cp with temperature τ), and emit a jsonl of
{fen, best, soft: [[uci, p], ...]} pairs. The trainer mixes soft targets
with the hard game-move target: CE = (1−α)·CE(hard) + α·CE(soft).
"""
import argparse, subprocess, json, sys
import chess

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", default="/home/wyatt/tools/chess/stockfish/stockfish-ubuntu-x86-64-avx2")
    ap.add_argument("--nodes", type=int, default=200_000)
    ap.add_argument("--multipv", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=120.0,
                    help="cp->probability temperature (cp/τ softmax)")
    ap.add_argument("--alpha-soft", type=float, default=0.5,
                    help="mix: α·soft + (1−α)·hard-game-move")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("input_jsonl", nargs="?", default="")
    args = ap.parse_args()

    proc = subprocess.Popen([args.sf], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, bufsize=1)
    proc.stdin.write("uci\nisready\nsetoption name MultiPV value %d\n" % args.multipv)
    proc.stdin.flush()
    for line in proc.stdout:
        if line.startswith("readyok"): break

    import math
    out_n = 0
    if not args.input_jsonl:
        return
    with open(args.input_jsonl) as f:
        for line in f:
            try:
                p = json.loads(line)
            except Exception:
                continue
            fen = p["fen"]
            proc.stdin.write(f"position fen {fen}\ngo nodes {args.nodes}\n")
            proc.stdin.flush()
            moves = []
            best_cp = None
            for out in proc.stdout:
                if out.startswith("bestmove"): break
                if " multipv " in out and " score cp " in out:
                    try:
                        idx = int(out.split(" multipv ")[1].split()[0])
                        cp = int(out.split(" score cp ")[1].split()[0])
                        pv_move = out.split(" pv ")[1].split()[0] if " pv " in out else None
                    except (ValueError, IndexError):
                        continue
                    if idx == 1: best_cp = cp
                    cp_mover = cp if " w " in fen else -cp  # FEN turn handling below
                    moves.append((idx, pv_move, cp))
            # softmax over (cp − best_cp)/τ
            soft = []
            for idx, pv, cp in sorted(moves):
                w = math.exp(-(cp - (best_cp or 0)) / args.temperature)
                soft.append((pv, w))
            z = sum(w for _, w in soft) or 1.0
            soft = [(mv, w / z) for mv, w in soft]
            best_uci = soft[0][0] if soft else None
            rec = {"fen": fen, "best": best_uci, "soft": soft,
                   "alpha": args.alpha_soft, "nodes": args.nodes}
            with open(args.out, "a") as g:
                g.write(json.dumps(rec) + "\n")
            out_n += 1
            if args.limit and out_n >= args.limit: break
    proc.stdin.write("quit\n"); proc.stdin.flush(); proc.terminate()
    print(f"wrote {out_n} soft-labelled positions -> {args.out}")

if __name__ == "__main__":
    main()
