
## 2026-12-05 — THE 2374 MANDATE: the DeepNoc-recipe replication program formalized
The user's directive: DeepNoc hit 2374 searchless with the same class of
net — "we can too." The gap analysis (ours ~1980 -> theirs 2374 = ~390):

DELTA 1 — THE DATA (partially replicated): our elite pool = 7.9M
positions (~1.2M games, min-elo 2500, 2 months) vs DeepNoc's 3.25M GM
games. EXPANSION LAUNCHED: the lichess months 2026-04/03 downloading
(~60GB) -> the elite pool v2 (~20M positions, 4 months). The elite
fine-tune delta measured +39 (suggestive); the doubled pool -> +40-80
expected.
DELTA 2 — THE QAT: our forms (the naive = destructive -468; the
late-start = neutral) vs DeepNoc's OnlineQAT. The difference: theirs
quantizes the POLICY head path (the from-to logits) — ours quantized
the linear layers during training. RESEARCH: the policy-focused QAT
variant.
DELTA 3 — THE TRUNK (untried): the conv/resnet trunk (the AlphaZero
lineage) vs our square-token transformer. THE BIGGEST UNTRIED
ARCHITECTURE DELTA. The conv trunk project = the next major build:
the trainer's conv model + the engine's conv NetQ + the export parity.
~1-2 weeks. THE 2374 REPLICATION LIKELY REQUIRES IT (the DeepNoc
recipe's core).
THE COMPOSITE EXPECTATION: 1980 + the elite expansion (+40-80) + the
conv trunk (the unknown, DeepNoc's +390 over our class suggests the
trunk matters) + the QAT-on-policy (the unknown) = **2374 is the
DeepNoc-proven target; 2500 remains the stretch goal beyond it.**
INFRA: the elite-month downloads+sharding run on the R730-class
pipeline (the fetch_elite_more.sh unit); the workstation unloaded.
