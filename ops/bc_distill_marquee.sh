#!/bin/bash
# THE COMPOUND: 450M human-move pass + --distill1ply (the marquee + Loop B)
# 4 chained slices, --init-from the previous net, distill on every step.
set -u
PY=/home/wyatt/.venvs/chess/bin/python
D=/home/wyatt/data/shards/bc_sub
R=/home/wyatt/data/runs/bcpool_distill_marquee
LOG=$D/../bcpool_distill_marquee.log
ENG=/home/wyatt/dev/src/github.com/WyattAu/latent-oracle/build/release/latent-oracle
SF=/home/wyatt/tools/chess/stockfish/stockfish-ubuntu-x86-64-avx2
T=/home/wyatt/tools/chess
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$LOG"; }
mkdir -p $R

declare -a SLICES=("$D/slice0.full.shard" "$D/slice1.full.shard" "$D/slice2.full.shard" "$D/slice3.full.shard")
declare -a STEPS=(117187 117187 101562 75499)
INIT=""

for idx in 0 1 2 3; do
  SH=${SLICES[$idx]}; ST=${STEPS[$idx]}
  OUT=$R/e$idx
  NET=$OUT/net_e0_ema.bin
  if [ -f "$NET" ]; then log "e$idx already trained ($NET)"; INIT=$OUT/net_e0.pt; continue; fi
  log "=== e$idx: $SH, steps=$ST, init=${INIT:-scratch} ==="
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY /home/wyatt/dev/src/github.com/WyattAu/latent-oracle-data/trainer/train.py \
    --shard $SH --out $OUT \
    --d 256 --layers 8 --heads 8 --dff 1024 --dpol 128 \
    --epochs 1 --steps $ST --batch 256 --lr 3e-4 --rank-mirror \
    --distill1ply 16 --distill-weight 0.1 \
    ${INIT:+--init-from $INIT --lr-ft 3e-4} >> $LOG 2>&1 || { log "e$idx training FAILED"; exit 1; }
  log "e$idx training done"
  INIT=$OUT/net_e0.pt
done

log "compound marquee training complete; laddering vs champ"
NET=$R/e3/net_e0_ema.bin
$T/fastchess -engine cmd=$ENG name=compound option.WeightsFile=$NET \
  -engine cmd=$ENG name=champ option.WeightsFile=/home/wyatt/data/runs/bc/net_q_v2.bin \
  -each proto=uci tc=15+0.2 -openings file=$T/openings.epd format=epd order=random \
  -games 250 -rounds 125 -repeat -concurrency 6 \
  -pgnout file=$D/sprt/compound-vs-champ.pgn > $D/sprt/compound-vs-champ.txt 2>&1
log "compound-vs-champ ladder done"

$T/fastchess -engine cmd=$ENG name=compound option.WeightsFile=$NET \
  -engine cmd=$SF name=sf2000 option.UCI_LimitStrength=true option.UCI_Elo=2000 \
  -each proto=uci tc=15+0.2 -openings file=$T/openings.epd format=epd order=random \
  -games 250 -rounds 125 -repeat -concurrency 6 \
  -pgnout file=$D/sprt/compound-vs-sf2000.pgn > $D/sprt/compound-vs-sf2000.txt 2>&1
log "compound-vs-sf2000 ladder done"
log "=== COMPOUND MARQUEE COMPLETE ==="
