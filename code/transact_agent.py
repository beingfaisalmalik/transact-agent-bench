"""
TransactAgent: Risk-Bounded Transactional Semantics, Bipartite State-Context
Causal Provenance, and Provable Rollback for Concurrent Multi-Agent Systems.

Core Framework Implementation:
1. BipartiteCausalDAG: Tracks both external storage mutations (V_S) and
   inter-agent prompt-context observations (V_C) to prevent In-Context
   Semantic Dirty Reads (ICSDR).
2. EpistemicRiskBlastGate (ERBG): Pre-commit risk-blast evaluation and
   Two-Phase Irreversible Staging (2PIS) for non-compensable actions.
3. MinCutCompensator: O(|V| + |E|) reverse-topological causal-slice rollback
   coupled with surgical agent context-window provenance sanitization.
4. CounterfactualReplayer (CGCR): Constraint-guided counterfactual replay
   injecting negated invariant predicates into replanning guards.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


class ReversibilityClass(Enum):
    STRICTLY_COMPENSABLE = "reversible"     # kappa = 0.0
    COSTLY_COMPENSABLE = "costly"           # kappa > 0.0
    IRREVERSIBLE = "irreversible"           # kappa = inf (barrier required)


class NodeKind(Enum):
    STATE_MUTATION = "state_mutation"       # External storage write
    CONTEXT_OBSERVATION = "context_obs"     # Agent prompt-context read/message


@dataclass
class ToolSpec:
    name: str
    domain: str
    reversibility: ReversibilityClass
    compensation_cost: float                # Normalized residual cost in [0, 1] or inf
    blast_weight: float                     # Downstream criticality weight w(a)
    read_keys: List[str]
    write_keys: List[str]
    forward_fn: Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]
    compensate_fn: Optional[Callable[[Dict[str, Any], Dict[str, Any], Dict[str, Any]], Dict[str, Any]]]


@dataclass
class ProvenanceNode:
    node_id: str
    kind: NodeKind
    step_idx: int
    agent_id: str
    branch_id: str
    tool_name: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)
    pre_snapshot: Dict[str, Any] = field(default_factory=dict)
    post_snapshot: Dict[str, Any] = field(default_factory=dict)
    read_keys: List[str] = field(default_factory=list)
    write_keys: List[str] = field(default_factory=list)
    epistemic_uncertainty: float = 0.0
    risk_score: float = 0.0
    staged_deferred: bool = False
    committed: bool = False
    rolled_back: bool = False
    tainted_fault: bool = False


@dataclass
class ContextSpan:
    span_id: str
    source_node_id: str
    agent_id: str
    key: str
    observed_value: Any
    is_tainted_unverified: bool = False
    active: bool = True


class BipartiteCausalDAG:
    """
    Maintains the bipartite causal provenance graph G_SC = (V_S U V_C, E).
    Edges capture:
      - Write-After-Write / Read-After-Write storage dependencies (E_mut)
      - Storage-to-Context read provenance (E_obs)
      - Context-to-Action decision dependencies (E_ctx)
    """

    def __init__(self) -> None:
        self.nodes: Dict[str, ProvenanceNode] = {}
        self.adj: Dict[str, Set[str]] = {}
        self.rev_adj: Dict[str, Set[str]] = {}
        self.latest_writer_for_key: Dict[str, str] = {}
        self.latest_branch_writer: Dict[Tuple[str, str], str] = {}
        self.agent_context: Dict[str, List[ContextSpan]] = {}
        self._counter: int = 0

    def next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}_{self._counter}"

    def add_node(self, node: ProvenanceNode) -> None:
        self.nodes[node.node_id] = node
        self.adj.setdefault(node.node_id, set())
        self.rev_adj.setdefault(node.node_id, set())

    def add_edge(self, src: str, dst: str) -> None:
        if src == dst or src not in self.nodes or dst not in self.nodes:
            return
        self.adj[src].add(dst)
        self.rev_adj[dst].add(src)

    def record_context_read(
        self,
        agent_id: str,
        branch_id: str,
        step_idx: int,
        key: str,
        value: Any,
        is_tainted: bool = False,
    ) -> str:
        obs_id = self.next_id("ctx")
        obs_node = ProvenanceNode(
            node_id=obs_id,
            kind=NodeKind.CONTEXT_OBSERVATION,
            step_idx=step_idx,
            agent_id=agent_id,
            branch_id=branch_id,
            read_keys=[key],
            committed=True,
            tainted_fault=is_tainted,
        )
        self.add_node(obs_node)

        writer_id = self.latest_writer_for_key.get(key)
        if writer_id is not None and writer_id in self.nodes:
            self.add_edge(writer_id, obs_id)

        span = ContextSpan(
            span_id=obs_id,
            source_node_id=writer_id or "initial_state",
            agent_id=agent_id,
            key=key,
            observed_value=copy.deepcopy(value),
            is_tainted_unverified=is_tainted,
            active=True,
        )
        self.agent_context.setdefault(agent_id, []).append(span)
        return obs_id

    def record_state_mutation(
        self,
        agent_id: str,
        branch_id: str,
        step_idx: int,
        tool: ToolSpec,
        params: Dict[str, Any],
        pre_snapshot: Dict[str, Any],
        post_snapshot: Dict[str, Any],
        uncertainty: float,
        risk_score: float,
        staged_deferred: bool = False,
        tainted_fault: bool = False,
    ) -> str:
        mut_id = self.next_id("mut")
        mut_node = ProvenanceNode(
            node_id=mut_id,
            kind=NodeKind.STATE_MUTATION,
            step_idx=step_idx,
            agent_id=agent_id,
            branch_id=branch_id,
            tool_name=tool.name,
            params=copy.deepcopy(params),
            pre_snapshot=copy.deepcopy(pre_snapshot),
            post_snapshot=copy.deepcopy(post_snapshot),
            read_keys=list(tool.read_keys),
            write_keys=list(tool.write_keys),
            epistemic_uncertainty=uncertainty,
            risk_score=risk_score,
            staged_deferred=staged_deferred,
            committed=not staged_deferred,
            tainted_fault=tainted_fault,
        )
        self.add_node(mut_node)

        # Link from active context spans of this agent (Storage-to-Context-to-Action provenance)
        for span in self.agent_context.get(agent_id, []):
            if span.active and span.key in tool.read_keys:
                if span.span_id in self.nodes:
                    # Cross-branch context edge added if the context span itself was tainted
                    # and led to a faulty downstream mutation, or intra-branch dependency
                    src_n = self.nodes.get(span.source_node_id)
                    if src_n is not None and src_n.branch_id == branch_id:
                        self.add_edge(span.span_id, mut_id)
                    elif span.is_tainted_unverified and tainted_fault:
                        self.add_edge(span.span_id, mut_id)

        # O(1) Intra-branch RAW / WAW storage dependencies (commutative pool deltas across
        # independent branches are isolated unless coupled via tainted context edges above)
        for k in set(tool.read_keys + tool.write_keys):
            prev_nid = self.latest_branch_writer.get((branch_id, k))
            if prev_nid is not None and prev_nid in self.nodes:
                if not self.nodes[prev_nid].rolled_back:
                    self.add_edge(prev_nid, mut_id)

        if not staged_deferred:
            for wk in tool.write_keys:
                self.latest_writer_for_key[wk] = mut_id
                self.latest_branch_writer[(branch_id, wk)] = mut_id

        return mut_id

    def transitive_causal_closure(self, root_ids: List[str]) -> List[str]:
        """
        Computes exact forward reachable causal slice T(root_ids) in O(|V| + |E|)
        and returns nodes ordered in topological order (so reversal gives safe
        compensation order).
        """
        visited: Set[str] = set()
        stack = list(root_ids)
        while stack:
            curr = stack.pop()
            if curr in visited or curr not in self.nodes:
                continue
            if self.nodes[curr].rolled_back:
                continue
            visited.add(curr)
            for nxt in self.adj.get(curr, ()):
                if nxt not in visited and not self.nodes[nxt].rolled_back:
                    stack.append(nxt)

        # Sort visited nodes by step_idx and insertion counter for deterministic topological order
        ordered = sorted(
            visited,
            key=lambda nid: (self.nodes[nid].step_idx, int(nid.split("_")[1])),
        )
        return ordered

    def active_tainted_context_count(self) -> int:
        """Counts active context spans across agents that contain unpurged faulty beliefs."""
        cnt = 0
        for spans in self.agent_context.values():
            for sp in spans:
                if sp.active and sp.is_tainted_unverified:
                    cnt += 1
        return cnt


class EpistemicRiskBlastGate:
    """
    Pre-Commit Epistemic Risk-Blast Gate (ERBG).
    Evaluates normalized expected unrecoverable risk R(a_t) in [0, 1]:
        R(a_t) = u_t * (alpha_r * psi(kappa(a_t)) + (1 - alpha_r) * B_norm(a_t))
    before allowing external state mutation.
    """

    def __init__(self, threshold_tau: float = 0.32, alpha_reversibility: float = 0.65) -> None:
        self.threshold_tau = threshold_tau
        self.alpha_r = alpha_reversibility

    def compute_risk(
        self,
        tool: ToolSpec,
        epistemic_uncertainty: float,
        downstream_fanout_estimate: int,
    ) -> float:
        if tool.reversibility == ReversibilityClass.IRREVERSIBLE:
            psi_kappa = 1.00
        elif tool.reversibility == ReversibilityClass.COSTLY_COMPENSABLE:
            psi_kappa = min(0.95, 0.58 + 0.60 * tool.compensation_cost)
        else:
            psi_kappa = 0.24

        # Normalized causal blast radius in [0, 1]
        raw_blast = tool.blast_weight * (1.0 + 0.30 * math.log1p(max(0, downstream_fanout_estimate)))
        b_norm = min(1.0, raw_blast / 3.2)
        risk = epistemic_uncertainty * (self.alpha_r * psi_kappa + (1.0 - self.alpha_r) * b_norm)
        return min(1.0, max(0.0, risk))

    def evaluate_gate(
        self,
        tool: ToolSpec,
        epistemic_uncertainty: float,
        downstream_fanout_estimate: int,
        use_2pis: bool = True,
    ) -> Tuple[str, float]:
        """
        Returns decision in {'ALLOW_DIRECT', 'STAGE_DEFERRED', 'REJECT_REPLAN'} and risk score.
        """
        risk = self.compute_risk(tool, epistemic_uncertainty, downstream_fanout_estimate)
        if risk > self.threshold_tau:
            return "REJECT_REPLAN", risk
        if tool.reversibility == ReversibilityClass.IRREVERSIBLE and use_2pis:
            return "STAGE_DEFERRED", risk
        return "ALLOW_DIRECT", risk


class MinCutCompensator:
    """
    Executes Minimal Causal-Cut Compensation on V_S and Context Provenance
    Sanitization on V_C in O(|V| + |E|) time.
    """

    def rollback_causal_slice(
        self,
        dag: BipartiteCausalDAG,
        state: Dict[str, Any],
        tools_by_name: Dict[str, ToolSpec],
        fault_root_ids: List[str],
        sanitize_context: bool = True,
    ) -> Tuple[int, int, float, float]:
        """
        Rolls back only the causally tainted subgraph.
        Returns: (num_state_compensated, num_context_sanitized, total_comp_cost, elapsed_ms)
        """
        t0 = time.perf_counter()
        closure = dag.transitive_causal_closure(fault_root_ids)
        closure_set = set(closure)

        num_comp = 0
        num_ctx_purged = 0
        comp_cost = 0.0

        # Reverse topological compensation for state mutations
        for nid in reversed(closure):
            node = dag.nodes[nid]
            if node.rolled_back:
                continue

            if node.kind == NodeKind.STATE_MUTATION:
                if node.staged_deferred and not node.committed:
                    # Simply discard from deferred buffer at zero external cost!
                    node.rolled_back = True
                    num_comp += 1
                elif node.committed and node.tool_name in tools_by_name:
                    tool = tools_by_name[node.tool_name]
                    if tool.reversibility == ReversibilityClass.IRREVERSIBLE:
                        # Cannot compensate an already committed irreversible action!
                        continue
                    if tool.compensate_fn is not None:
                        updated = tool.compensate_fn(state, node.params, node.pre_snapshot)
                        state.update(updated)
                    else:
                        for wk, val in node.pre_snapshot.items():
                            state[wk] = copy.deepcopy(val)
                    node.rolled_back = True
                    num_comp += 1
                    comp_cost += tool.compensation_cost

            elif node.kind == NodeKind.CONTEXT_OBSERVATION:
                if sanitize_context:
                    node.rolled_back = True

        # Sanitize agent prompt-context spans linked to rolled-back nodes
        if sanitize_context:
            for spans in dag.agent_context.values():
                for sp in spans:
                    if sp.active and (
                        sp.span_id in closure_set or sp.source_node_id in closure_set
                    ):
                        sp.active = False
                        sp.is_tainted_unverified = False
                        num_ctx_purged += 1

        # Recompute latest active writer pointers for affected keys
        for k in list(dag.latest_writer_for_key.keys()):
            wid = dag.latest_writer_for_key[k]
            if wid in closure_set or dag.nodes[wid].rolled_back:
                # Find most recent non-rolled-back committed mutation for key k
                replacement = None
                for nid, n in reversed(list(dag.nodes.items())):
                    if (
                        n.kind == NodeKind.STATE_MUTATION
                        and n.committed
                        and not n.rolled_back
                        and k in n.write_keys
                    ):
                        replacement = nid
                        break
                if replacement is not None:
                    dag.latest_writer_for_key[k] = replacement
                else:
                    del dag.latest_writer_for_key[k]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return num_comp, num_ctx_purged, comp_cost, elapsed_ms


class CounterfactualReplayer:
    """
    Constraint-Guided Counterfactual Replay (CGCR).
    Maintains symbolic negation guards derived from failed pre-commit gates
    or violated domain invariants so replanned actions avoid repeat faults.
    """

    def __init__(self) -> None:
        self.active_guards: Dict[str, List[str]] = {}

    def register_guard(self, branch_id: str, invariant_name: str) -> None:
        guards = self.active_guards.setdefault(branch_id, [])
        if invariant_name not in guards:
            guards.append(invariant_name)

    def has_guard(self, branch_id: str) -> bool:
        return len(self.active_guards.get(branch_id, [])) > 0
