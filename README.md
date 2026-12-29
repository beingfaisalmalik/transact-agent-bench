# TransactAgent & TransactAgent-Bench

Official reference implementation and reproducible benchmark suite for the IEEE research manuscript:

> **TransactAgent: Risk-Bounded Transactional Semantics, Bipartite State-Context Causal Provenance, and Provable Rollback for Concurrent Multi-Agent Enterprise Systems**

## Repository Structure

- `code/transact_agent.py` — Core transactional runtime:
  - `BipartiteCausalDAG`: Unified storage-state ($\mathcal{V}_S$) and agent prompt-context ($\mathcal{V}_C$) causal provenance graph.
  - `EpistemicRiskBlastGate` (`ERBG`): Pre-commit risk-blast evaluation and Two-Phase Irreversible Staging (`2PIS`).
  - `MinCutCompensator`: $O(|\mathcal{V}| + |\mathcal{E}|)$ reverse-topological minimal causal-cut compensation and surgical context-window provenance sanitization.
  - `CounterfactualReplayer` (`CGCR`): Symbolic invariant-negation guard injection for bounded counterfactual replay.
- `code/enterprise_domains.py` — Three concurrent multi-agent enterprise domains (`ERP-O2C`, `Fin-Settle`, `HIMS-Care`) with formal invariant verifiers $\Phi(S)$ and heterogeneous tool reversibility ($\kappa \in \{0, \kappa_c, \infty\}$).
- `code/run_experiments.py` — Full reproducible experimental evaluation ($1,800$ episodes $\times$ $6$ methods, component-wise ablations, fault-rate sweeps, $\tau$-threshold Pareto sweeps, paired significance tests, and scalability benchmarks).
- `code/generate_figures.py` — Generates all IEEE publication vector PDF and 300 DPI PNG figures directly from `results/all_experimental_results.json`.
- `paper/main.tex` & `paper/references.bib` — Complete two-column IEEE (`IEEEtran`) LaTeX manuscript and bibliography.

## Reproducing All Tables and Figures

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy scipy matplotlib
.\.venv\Scripts\python.exe .\code\run_experiments.py
.\.venv\Scripts\python.exe .\code\generate_figures.py
```
