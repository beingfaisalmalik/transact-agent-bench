# Cover Letter for IEEE Journal Submission

**Date:** December 29, 2026

**To:** Editor-in-Chief  
*IEEE Transactions on Artificial Intelligence* (or *IEEE Transactions on Services Computing* / *IEEE Intelligent Systems*)

**Subject:** Manuscript Submission — *"TransactAgent: Risk-Bounded Transactional Semantics, Bipartite State-Context Causal Provenance, and Provable Rollback for Concurrent Multi-Agent Enterprise Systems"*

Dear Editor-in-Chief,

Please find enclosed our original research manuscript titled **"TransactAgent: Risk-Bounded Transactional Semantics, Bipartite State-Context Causal Provenance, and Provable Rollback for Concurrent Multi-Agent Enterprise Systems"** for consideration for publication as a Regular Paper.

### Scientific Motivation and Novelty
Autonomous Large Language Model (LLM) multi-agent systems are rapidly transitioning from read-only assistants to active workflow executors across Enterprise Resource Planning (ERP), financial settlement, and healthcare information management systems (HIMS). However, non-deterministic LLM tool invocations frequently collide with strict operational invariants. Existing agentic frameworks lack transactional state isolation, and even recent reactive Saga adaptations for LLMs leave concurrent workflows exposed to poisoned natural-language memories across sibling agents and irreversible external side effects.

This manuscript makes four novel contributions:
1. **Bipartite State-Context Transactional Calculus ($\mathcal{G}_{\mathrm{SC}}$):** We formalize a new concurrency anomaly unique to stateful LLM multi-agent systems—*In-Context Semantic Dirty Reads (ICSDR)*—and unify external storage mutation lineage ($\mathcal{V}_S$) with cross-agent prompt-context read provenance ($\mathcal{V}_C$).
2. **Pre-Commit Epistemic Risk-Blast Gating (ERBG) & Two-Phase Irreversible Staging (2PIS):** We couple semantic-entropy uncertainty estimates with normalized action reversibility costs ($\kappa \in \{0, \kappa_c, \infty\}$) and causal fan-out to intercept high-risk calls pre-commit while gating non-compensable external webhooks behind deterministic invariant barriers.
3. **Formal Safety & Rollback Completeness Guarantees:** We develop $O(|\mathcal{V}| + |\mathcal{E}|)$ `MinCut-Rollback` with surgical prompt-context provenance sanitization and Constraint-Guided Counterfactual Replay (CGCR), proving *Zero Deterministic Irreversible Violations* (Theorem 1) and *State-Context Causal Rollback Completeness* (Theorem 2).
4. **Reproducible Multi-Domain Evaluation (`TransactAgent-Bench`):** Across 1,800 concurrent multi-agent episodes (5,400 sub-workflows) spanning ERP Order-to-Cash, Multi-Currency Financial Settlement, and Clinical HIMS domains, `TransactAgent` achieves a **96.31%** valid completion rate (+57.25 percentage points over reactive Saga baselines) with **0.00%** residual state corruption, **0.00%** irreversible safety violations, an **88.2%** reduction in unwind penalties, and sub-2 ms coordination latency.

### Ethical and Submission Declarations
- This manuscript is original, has not been published previously, and is not currently under consideration for publication elsewhere (aside from an optional preprint archive policy compliant with IEEE guidelines).
- All experimental software, simulation scripts, random seeds, and figure generation pipelines (`TransactAgent-Bench`) are openly available at https://github.com/beingfaisalmalik/transact-agent-bench for full reproducibility.
- The author declares no competing financial conflicts of interest.

Thank you very much for your time and consideration of our manuscript. We look forward to the reviewers' constructive feedback.

Sincerely,

**Muhammad Faisal**  
Head of Software Engineering & Independent Researcher  
Email: beingfaisalmalik@gmail.com
