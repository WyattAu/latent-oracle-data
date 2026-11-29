#!/bin/bash
# 38M BC pool + distill + mirror TOGETHER (the combined ablation)
set -u
PY=/home/wyatt/.venvs/chess/bin/python
D=/home/wyatt/data/shards
R=/home/wyatt/data/runs/compound38m
LOG=$D/../compound38m.log
ENG=/home/wyatt/dev/src/github.com/WyattAu/latent-oracle/build/release/latent-oracle
T=/home/wyatt/tools/chess
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$LOG"; }
mkdir -p $R

log "compound38m: BC pool 38M + distill 16 + rank-mirror, batch 384, fp32"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY /home/wyatt/dev/src/github.com/WyattAu/latent-oracle-data/trainer/train.py \
  --shard $D/chessbench_bc40m.shard --out $R \
  --d 256 --layers 8 --heads 8 --dff 1024 --dpol 128 \
  --epochs 1 --steps 98750 --batch 384 --lr 3e-4 --fp32 \
  --rank-mirror --distill1ply 16 --distill-weight 0.1 >> $LOG 2>&1 || { log "training FAILED"; exit 1; }
log "training done"

NET=$R/net_e0_ema.bin
log "ladder: compound38m vs bcpool (the no-ablation control)"
$T/fastchess -engine cmd=$ENG name=compound38m option.WeightsFile=$NET \
  -engine cmd=$ENG name=bcpool option.WeightsFile=$D/runs/bcpool_1ep/net_e0_ema.bin \
  -each proto=uci tc=15+0.2 -openings file=$T/openings.epd format=epd order=random \
  -games 150 -rounds 75 -repeat -concurrency 6 \
  -pgnout file=$D/sprt/compound38m-vs-bcpool.pgn > $D/sprt/compound38m-vs-bcpool.txt 2>&1
log "compound38m-vs-bcpool done"

log "ladder: compound38m vs champ"
$T/fastchess -engine cmd=$ENG name=compound38m option.WeightsFile=$NET \
  -engine cmd=$ENG name=champ option.WeightsFile=$D/runs/bc/net_q_v2.bin \
  -each proto=uci tc=15+0.2 -openings file=$T/openings.epd format=epd order=random \
  -games 150 -rounds 75 -repeat -concurrency 6 \
  -pgnout file=$D/sprt/compound38m-vs-champ.pgn > $D/sprt/compound38m-vs-champ.txt 2>&1
log "compound38m-vs-champ done"
log "=== compound38m complete ==="
