#!/bin/bash
set -u
D=/home/wyatt/data
ENG=/home/wyatt/dev/src/github.com/WyattAu/latent-oracle/build/release/latent-oracle
T=/home/wyatt/tools/chess
SF=$T/stockfish/stockfish-ubuntu-x86-64-avx2
NET=$D/runs/bc_marquee/e3/net_e0_ema.bin
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$D/sprt/marquee_ladders.log"; }

log "Gate 1 ladder: bcpool450 vs champ (250 games)"
$T/fastchess -engine cmd=$ENG name=bcpool450 option.WeightsFile=$NET \
  -engine cmd=$ENG name=champ option.WeightsFile=$D/runs/bc/net_q_v2.bin \
  -each proto=uci tc=15+0.2 -openings file=$T/openings.epd format=epd order=random \
  -games 250 -rounds 125 -repeat -concurrency 6 \
  -pgnout file=$D/sprt/bcpool450-vs-champ.pgn > $D/sprt/bcpool450-vs-champ.txt 2>&1
log "Gate 1 ladder done"

log "SF-limit ladder: bcpool450 vs SF2000 (250 games)"
$T/fastchess -engine cmd=$ENG name=bcpool450 option.WeightsFile=$NET \
  -engine cmd=$SF name=sf2000 option.UCI_LimitStrength=true option.UCI_Elo=2000 \
  -each proto=uci tc=15+0.2 -openings file=$T/openings.epd format=epd order=random \
  -games 250 -rounds 125 -repeat -concurrency 6 \
  -pgnout file=$D/sprt/bcpool450-vs-sf2000.pgn > $D/sprt/bcpool450-vs-sf2000.txt 2>&1
log "SF-limit ladder done"

# Gate 2: INT8 export + parity + ladder
log "Gate 2: INT8 export"
PY=/home/wyatt/.venvs/chess/bin/python
EXP=/home/wyatt/dev/src/github.com/WyattAu/latent-oracle-data/trainer/export_int8.py
INT8=$D/runs/bc_marquee/e3/net_e0_int8.bin
$PY $EXP --net ${NET%.bin}.pt --out $INT8 >> $D/sprt/marquee_ladders.log 2>&1 \
  && log "INT8 exported" || { log "INT8 export FAILED"; exit 1; }
log "INT8 parity spot-check"
$T/fastchess -engine cmd=$ENG name=rc-int8 option.WeightsFile=$INT8 \
  -engine cmd=$ENG name=rc-fp32 option.WeightsFile=$NET \
  -each proto=uci tc=15+0.2 -openings file=$T/openings.epd format=epd order=random \
  -games 100 -rounds 50 -repeat -concurrency 6 \
  -pgnout file=$D/sprt/rc-int8-vs-fp32.pgn > $D/sprt/rc-int8-vs-fp32.txt 2>&1
log "INT8 parity ladder done"
log "=== marquee ladders complete ==="
