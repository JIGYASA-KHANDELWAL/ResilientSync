# ResilientSync
AI-Assisted Semantic and Priority-Aware Data Synchronization Framework for Disconnected Environments

## Purpose
Research prototype for disaster response and remote operations. Three independent SQLite replicas exchange immutable operations during simulated contacts. AI ranks transmissions; it does not delete reports or decide which reports are true. This is not a production emergency response system.

## Setup and reproducibility
Use Python 3.11 on macOS (the development platform). From the project root, activate the existing environment with `source .venv/bin/activate`. For a fresh compatible machine, create a virtual environment with `python3.11 -m venv .venv`, activate it and install `python -m pip install -r requirements-lock.txt`. The lock file must be generated from the verified original environment; platform-specific wheels may require adjustments. Keep NumPy 1.26.4 and PyArrow 17.0.0 for the tested dependency configuration.

For a fresh installation without model files, run the following with internet access for the two pretrained downloads:

```sh
python semantic_engine.py --download
python conflict_detector.py --download
python priority_model.py --train
```

The training data are synthetic; the trained MLP is stored at `models/urgency.pt`. The pretrained models are stored in `models/minilm/` and `models/nli/`. Preserve these artifacts for exact model reuse; downloading a model again without a pinned revision may retrieve changed weights.

## Run locally
```sh
python -m pip check
python -m pytest tests/ -q
python verify_project.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m streamlit run app.py --server.address 127.0.0.1
```
Open http://localhost:8501. Choose Isolated demo and Load demonstration dataset. Select devices, connectivity, bandwidth, duration, interruption and scheduling policy. Run synchronization, inspect the audit and use the AI analysis tabs. To reset the demo, stop the app and rename `data/demo` if it exists; never delete the original data. Run from the project root.

## Architecture
```mermaid
flowchart TD
 UI[Streamlit dashboard] --> ARCS[Scheduling policies]
 ARCS --> SB[Sentence-BERT embeddings]
 ARCS --> MLP[PyTorch urgency MLP]
 ARCS --> NLI[DeBERTa NLI]
 ARCS --> NET[Simulated contact budget]
 NET --> DB[Operation exchange and vector clocks]
 DB --> A[SQLite A]
 DB --> B[SQLite B]
 DB --> C[SQLite C]
```
`database.py` stores records, operation logs and clocks. `version_control.py` compares and merges vector clocks. `sync_engine.py` provides basic exchange. `network_simulator.py` enforces shared payload budgets and interruption limits. `semantic_engine.py`, `priority_model.py` and `conflict_detector.py` provide local inference. `arcs.py` ranks operations. `dashboard_utils.py` supplies demo data and topology. `benchmark.py` evaluates policies and ablations.

## ARCS
Let scarcity L = min(1,2048/max(1,capacity_bytes)). Score = ((0.50+0.15L)U + 0.20C + 0.15A + (0.15-0.15L)(1-R))/(size/512)^(0.25+0.50L). U is critical probability plus half moderate probability; C is maximum bidirectional NLI contradiction; R is maximum nonnegative cosine similarity adjusted by (1-C_pair); A is age in seconds divided by 86400 and clipped to [0,1]. Context matches category and normalized location and excludes the same record ID. Weights are heuristics. Ranking is recomputed per transmission direction. No operation is dropped by score.

## Evaluation
```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python benchmark.py --seeds 3 --output results/benchmark_reproduction
```
Five policies (FIFO, fit-aware FIFO, rule-based, urgency-only, ARCS), five ablations, five scenarios, three seeds: 150 trials. Four contact opportunities per trial. The benchmark exports trials.csv, summary.csv and nine HTML graphs. Labels are manually assigned to 12 synthetic source reports and two receiver context reports. Compare first-contact critical delivery, overall delivery, critical delay in contacts, utilization, contradiction and redundancy delivery, convergence and scheduling time. Report actual results including negative findings. No statistical significance or universal superiority is established.

## Limitations and future work
Single-computer network simulation; no physical transport, encryption/authentication protocol, fragmentation or guaranteed starvation freedom. Receiver context is directly accessible. Forward direction is served first. Operation payload size excludes protocol overhead and inference time. Models are English-language experimental classifiers; scores are not verified truth or medical triage. Temporal changes may look contradictory. Small synthetic dataset and repeated insertion-order seeds limit generalization. Eventual convergence requires sufficient future contacts and surviving copies. Same-record concurrent heads are preserved until explicit resolution; representative records are deterministic projections. SQLite triggers are not cryptographic tamper protection. Future work: real peer transport, authenticated exchange, context summaries, fragmentation, fairness, larger independent datasets and field evaluation.

## References
- Sentence-BERT: https://arxiv.org/abs/1908.10084
- MiniLM model: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- DeBERTaV3: https://arxiv.org/abs/2111.09543
- NLI model: https://huggingface.co/cross-encoder/nli-deberta-v3-small
- Lamport logical clocks: https://doi.org/10.1145/359545.359563

Review model licenses and attribution before redistribution. Do not publish private records or credentials.
