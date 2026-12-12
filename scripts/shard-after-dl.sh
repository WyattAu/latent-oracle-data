#!/bin/bash
# D-05: shard the Nov 2026 Lichess dump once the download completes.
# Waits for dl-status.txt, runs lo-data shard with estate defaults,
# then lo-data writes the INFRA-006 manifest automatically.
DL=/fast/quant-data/lichess
LOG=$DL/shard.log
BIN=$HOME/.cache/cargo-target-quant/release/lo-data

while [ ! -f "$DL/dl-status.txt" ]; do sleep 60; done
echo "=== shard run start $(date -u +%FT%TZ) ===" > "$LOG"
cd "$HOME/dev/src/github.com/WyattAu/latent-oracle-data"
mkdir -p "$DL/shards"
"$BIN" shard \
  --in "$DL/lichess_db_standard_rated_2026-11.pgn.zst" \
  --out "$DL/shards" \
  --min-elo 2000 \
  --min-ply 8 \
  --max-ply 120 \
  --max-positions 20000000 \
  --min-tc 120 \
  --max-tc 3600 >> "$LOG" 2>&1
echo "exit=$?" >> "$LOG"
"$BIN" info "$DL/shards/bc.shard" >> "$LOG" 2>&1
echo "=== shard run end $(date -u +%FT%TZ) ===" >> "$LOG"
