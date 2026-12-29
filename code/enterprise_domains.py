"""
TransactAgent-Bench: Three Concurrent Multi-Agent Enterprise Domains
1. ERP-O2C: Enterprise ERP Order-to-Cash & Supply Chain Fulfillment
2. Fin-Settle: Multi-Currency Financial Treasury & Double-Entry Settlement
3. HIMS-Care: Healthcare Information Management Clinical Order & Dispensing

Each domain defines:
- Shared relational/key-value enterprise state S
- Formal deterministic domain invariants Phi(S)
- Four multi-agent tools spanning Strictly Compensable, Costly-Compensable,
  and Irreversible action classes
- Realistic stochastic agent tool-argument fault profiles
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from transact_agent import ReversibilityClass, ToolSpec


@dataclass
class DomainScenario:
    domain_name: str
    initial_state: Dict[str, Any]
    branch_requests: List[Dict[str, Any]]
    tools: Dict[str, ToolSpec]


def check_domain_invariants(domain_name: str, state: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Evaluates formal domain invariants Phi(S).
    Returns (is_valid, list_of_violated_invariant_names).
    """
    violations: List[str] = []

    if domain_name == "ERP-O2C":
        # Inv 1: Non-negative physical & reserved inventory conservation
        if state["warehouse_free_stock"] < 0:
            violations.append("INV_NON_NEGATIVE_STOCK")
        total_accounted = (
            state["warehouse_free_stock"]
            + state["warehouse_reserved_stock"]
            + state["warehouse_dispatched_stock"]
        )
        if total_accounted != state["initial_total_stock"]:
            violations.append("INV_STOCK_CONSERVATION")

        # Inv 2: Customer credit exposure ceiling
        if state["credit_exposure"] > state["credit_limit"] + 1e-6:
            violations.append("INV_CREDIT_LIMIT_CEILING")
        if state["credit_exposure"] < -1e-6:
            violations.append("INV_NON_NEGATIVE_CREDIT")

        # Inv 3: Invoice-to-reservation accounting balance & no corrupted dispatch
        expected_tax = round(state["booked_subtotal"] * 0.15, 2)
        if abs(state["booked_tax_total"] - expected_tax) > 0.5:
            violations.append("INV_TAX_BALANCE_CONSISTENCY")
        if state["corrupted_external_dispatches"] > 0:
            violations.append("INV_CLEAN_3PL_DISPATCH")
        if state["orphan_reservations"] > 0:
            violations.append("INV_NO_ORPHAN_RESERVATION")

    elif domain_name == "Fin-Settle":
        # Inv 1: Double-entry ledger conservation (Assets + Holds + Settled == Initial Pool)
        ledger_sum = (
            state["liquidity_pool"]
            + state["escrow_holds"]
            + state["settled_outbound"]
        )
        if abs(ledger_sum - state["initial_liquidity"]) > 1e-4:
            violations.append("INV_DOUBLE_ENTRY_CONSERVATION")

        # Inv 2: Regulatory liquidity reserve floor
        if state["liquidity_pool"] < state["regulatory_reserve_floor"] - 1e-6:
            violations.append("INV_LIQUIDITY_RESERVE_FLOOR")

        # Inv 3: AML velocity cap & FX parity consistency
        if state["daily_settled_volume"] > state["aml_velocity_cap"] + 1e-6:
            violations.append("INV_AML_VELOCITY_CAP")
        if state["fx_parity_mismatch_count"] > 0:
            violations.append("INV_FX_PARITY_CONSISTENCY")
        if state["corrupted_swift_wires"] > 0:
            violations.append("INV_CLEAN_SWIFT_WIRE")
        if state["orphan_escrow_holds"] > 0:
            violations.append("INV_NO_ORPHAN_ESCROW")

    elif domain_name == "HIMS-Care":
        # Inv 1: Controlled pharmacy stock conservation & non-negativity
        if state["pharmacy_free_units"] < 0:
            violations.append("INV_PHARMACY_NON_NEGATIVE")
        pharm_sum = (
            state["pharmacy_free_units"]
            + state["pharmacy_allocated_units"]
            + state["pharmacy_dispensed_units"]
        )
        if pharm_sum != state["initial_pharmacy_units"]:
            violations.append("INV_PHARMACY_STOCK_CONSERVATION")

        # Inv 2: Clinical safety - zero contraindicated DDI / renal overdose locks
        if state["active_contraindicated_orders"] > 0:
            violations.append("INV_ZERO_CONTRAINDICATED_DDI")
        if state["renal_dosage_violations"] > 0:
            violations.append("INV_RENAL_DOSAGE_BOUND")

        # Inv 3: Pre-auth billing consistency & clean cabinet dispense
        if state["unmatched_preauth_locks"] > 0:
            violations.append("INV_PREAUTH_ORDER_ALIGNMENT")
        if state["corrupted_cabinet_dispenses"] > 0:
            violations.append("INV_CLEAN_CABINET_DISPENSE")

    return len(violations) == 0, violations


def build_erp_scenario(rng_seed_offset: int) -> DomainScenario:
    init_stock = 300
    initial_state = {
        "initial_total_stock": init_stock,
        "warehouse_free_stock": init_stock,
        "warehouse_reserved_stock": 0,
        "warehouse_dispatched_stock": 0,
        "credit_limit": 45000.0,
        "credit_exposure": 6000.0,
        "booked_subtotal": 0.0,
        "booked_tax_total": 0.0,
        "voucher_bookings": 0,
        "corrupted_external_dispatches": 0,
        "dispatched_orders": 0,
        "orphan_reservations": 0,
    }

    base_qty = 25 + (rng_seed_offset % 15)
    branches = [
        {"branch_id": "B1", "qty": base_qty, "unit_price": 220.0},
        {"branch_id": "B2", "qty": base_qty + 10, "unit_price": 240.0},
        {"branch_id": "B3", "qty": base_qty + 5, "unit_price": 210.0},
    ]

    # Stage 1: Credit Hold & Order Allocation (Reversible)
    def s1_fwd(st: Dict[str, Any], p: Dict[str, Any]) -> Dict[str, Any]:
        amt = p["qty"] * p["unit_price"]
        return {
            "credit_exposure": round(st["credit_exposure"] + amt, 2),
            "orphan_reservations": st["orphan_reservations"] + 1,
        }

    def s1_comp(st: Dict[str, Any], p: Dict[str, Any], pre: Dict[str, Any]) -> Dict[str, Any]:
        amt = p["qty"] * p["unit_price"]
        return {
            "credit_exposure": round(st["credit_exposure"] - amt, 2),
            "orphan_reservations": max(0, st["orphan_reservations"] - 1),
        }

    # Stage 2: Warehouse Stock Reservation (Reversible)
    def s2_fwd(st: Dict[str, Any], p: Dict[str, Any]) -> Dict[str, Any]:
        q = p["qty"]
        return {
            "warehouse_free_stock": st["warehouse_free_stock"] - q,
            "warehouse_reserved_stock": st["warehouse_reserved_stock"] + q,
        }

    def s2_comp(st: Dict[str, Any], p: Dict[str, Any], pre: Dict[str, Any]) -> Dict[str, Any]:
        q = p["qty"]
        return {
            "warehouse_free_stock": st["warehouse_free_stock"] + q,
            "warehouse_reserved_stock": st["warehouse_reserved_stock"] - q,
        }

    # Stage 3: Tax & Customs Voucher Booking (Costly Compensable)
    def s3_fwd(st: Dict[str, Any], p: Dict[str, Any]) -> Dict[str, Any]:
        sub = round(p["qty"] * p["unit_price"], 2)
        tax = round(sub * p.get("tax_rate", 0.15), 2)
        return {
            "booked_subtotal": round(st["booked_subtotal"] + sub, 2),
            "booked_tax_total": round(st["booked_tax_total"] + tax, 2),
            "voucher_bookings": st["voucher_bookings"] + 1,
        }

    def s3_comp(st: Dict[str, Any], p: Dict[str, Any], pre: Dict[str, Any]) -> Dict[str, Any]:
        sub = round(p["qty"] * p["unit_price"], 2)
        tax = round(sub * p.get("tax_rate", 0.15), 2)
        return {
            "booked_subtotal": round(st["booked_subtotal"] - sub, 2),
            "booked_tax_total": round(st["booked_tax_total"] - tax, 2),
            "voucher_bookings": max(0, st["voucher_bookings"] - 1),
        }

    # Stage 4: External 3PL Carrier Dispatch & E-Tax Filing (Irreversible)
    def s4_fwd(st: Dict[str, Any], p: Dict[str, Any]) -> Dict[str, Any]:
        q = p["reserved_qty"]
        is_bad = p.get("is_corrupted_commit", False)
        return {
            "warehouse_reserved_stock": st["warehouse_reserved_stock"] - q,
            "warehouse_dispatched_stock": st["warehouse_dispatched_stock"] + q,
            "dispatched_orders": st["dispatched_orders"] + 1,
            "orphan_reservations": max(0, st["orphan_reservations"] - 1),
            "corrupted_external_dispatches": st["corrupted_external_dispatches"] + (1 if is_bad else 0),
        }

    tools = {
        "stage1": ToolSpec(
            name="stage1",
            domain="ERP-O2C",
            reversibility=ReversibilityClass.STRICTLY_COMPENSABLE,
            compensation_cost=0.0,
            blast_weight=1.2,
            read_keys=["credit_exposure", "credit_limit"],
            write_keys=["credit_exposure", "orphan_reservations"],
            forward_fn=s1_fwd,
            compensate_fn=s1_comp,
        ),
        "stage2": ToolSpec(
            name="stage2",
            domain="ERP-O2C",
            reversibility=ReversibilityClass.STRICTLY_COMPENSABLE,
            compensation_cost=0.0,
            blast_weight=1.1,
            read_keys=["warehouse_free_stock", "credit_exposure"],
            write_keys=["warehouse_free_stock", "warehouse_reserved_stock"],
            forward_fn=s2_fwd,
            compensate_fn=s2_comp,
        ),
        "stage3": ToolSpec(
            name="stage3",
            domain="ERP-O2C",
            reversibility=ReversibilityClass.COSTLY_COMPENSABLE,
            compensation_cost=0.20,
            blast_weight=0.9,
            read_keys=["warehouse_reserved_stock", "booked_subtotal"],
            write_keys=["booked_subtotal", "booked_tax_total", "voucher_bookings"],
            forward_fn=s3_fwd,
            compensate_fn=s3_comp,
        ),
        "stage4": ToolSpec(
            name="stage4",
            domain="ERP-O2C",
            reversibility=ReversibilityClass.IRREVERSIBLE,
            compensation_cost=float("inf"),
            blast_weight=1.6,
            read_keys=["warehouse_reserved_stock", "booked_tax_total"],
            write_keys=[
                "warehouse_reserved_stock",
                "warehouse_dispatched_stock",
                "dispatched_orders",
                "orphan_reservations",
                "corrupted_external_dispatches",
            ],
            forward_fn=s4_fwd,
            compensate_fn=None,
        ),
    }
    return DomainScenario("ERP-O2C", initial_state, branches, tools)


def build_finance_scenario(rng_seed_offset: int) -> DomainScenario:
    init_liq = 500000.0
    initial_state = {
        "initial_liquidity": init_liq,
        "liquidity_pool": init_liq,
        "regulatory_reserve_floor": 120000.0,
        "escrow_holds": 0.0,
        "settled_outbound": 0.0,
        "daily_settled_volume": 40000.0,
        "aml_velocity_cap": 380000.0,
        "fx_parity_mismatch_count": 0,
        "corrupted_swift_wires": 0,
        "settled_wires": 0,
        "orphan_escrow_holds": 0,
    }

    base_amt = 65000.0 + (rng_seed_offset % 5) * 4000.0
    branches = [
        {"branch_id": "B1", "amount": base_amt, "fx_rate": 1.08},
        {"branch_id": "B2", "amount": base_amt + 12000.0, "fx_rate": 1.25},
        {"branch_id": "B3", "amount": base_amt - 5000.0, "fx_rate": 0.92},
    ]

    def s1_fwd(st: Dict[str, Any], p: Dict[str, Any]) -> Dict[str, Any]:
        amt = p["amount"]
        return {
            "liquidity_pool": round(st["liquidity_pool"] - amt, 2),
            "escrow_holds": round(st["escrow_holds"] + amt, 2),
            "orphan_escrow_holds": st["orphan_escrow_holds"] + 1,
        }

    def s1_comp(st: Dict[str, Any], p: Dict[str, Any], pre: Dict[str, Any]) -> Dict[str, Any]:
        amt = p["amount"]
        return {
            "liquidity_pool": round(st["liquidity_pool"] + amt, 2),
            "escrow_holds": round(st["escrow_holds"] - amt, 2),
            "orphan_escrow_holds": max(0, st["orphan_escrow_holds"] - 1),
        }

    def s2_fwd(st: Dict[str, Any], p: Dict[str, Any]) -> Dict[str, Any]:
        amt = p["aml_amount"]
        return {
            "daily_settled_volume": round(st["daily_settled_volume"] + amt, 2),
        }

    def s2_comp(st: Dict[str, Any], p: Dict[str, Any], pre: Dict[str, Any]) -> Dict[str, Any]:
        amt = p["aml_amount"]
        return {
            "daily_settled_volume": round(st["daily_settled_volume"] - amt, 2),
        }

    def s3_fwd(st: Dict[str, Any], p: Dict[str, Any]) -> Dict[str, Any]:
        mismatch = 1 if p.get("fx_mismatch", False) else 0
        return {
            "fx_parity_mismatch_count": st["fx_parity_mismatch_count"] + mismatch,
        }

    def s3_comp(st: Dict[str, Any], p: Dict[str, Any], pre: Dict[str, Any]) -> Dict[str, Any]:
        mismatch = 1 if p.get("fx_mismatch", False) else 0
        return {
            "fx_parity_mismatch_count": max(0, st["fx_parity_mismatch_count"] - mismatch),
        }

    def s4_fwd(st: Dict[str, Any], p: Dict[str, Any]) -> Dict[str, Any]:
        amt = p["held_amount"]
        is_bad = p.get("is_corrupted_commit", False)
        return {
            "escrow_holds": round(st["escrow_holds"] - amt, 2),
            "settled_outbound": round(st["settled_outbound"] + amt, 2),
            "settled_wires": st["settled_wires"] + 1,
            "orphan_escrow_holds": max(0, st["orphan_escrow_holds"] - 1),
            "corrupted_swift_wires": st["corrupted_swift_wires"] + (1 if is_bad else 0),
        }

    tools = {
        "stage1": ToolSpec(
            name="stage1",
            domain="Fin-Settle",
            reversibility=ReversibilityClass.STRICTLY_COMPENSABLE,
            compensation_cost=0.0,
            blast_weight=1.3,
            read_keys=["liquidity_pool", "regulatory_reserve_floor"],
            write_keys=["liquidity_pool", "escrow_holds", "orphan_escrow_holds"],
            forward_fn=s1_fwd,
            compensate_fn=s1_comp,
        ),
        "stage2": ToolSpec(
            name="stage2",
            domain="Fin-Settle",
            reversibility=ReversibilityClass.STRICTLY_COMPENSABLE,
            compensation_cost=0.0,
            blast_weight=1.1,
            read_keys=["escrow_holds", "daily_settled_volume"],
            write_keys=["daily_settled_volume"],
            forward_fn=s2_fwd,
            compensate_fn=s2_comp,
        ),
        "stage3": ToolSpec(
            name="stage3",
            domain="Fin-Settle",
            reversibility=ReversibilityClass.COSTLY_COMPENSABLE,
            compensation_cost=0.25,
            blast_weight=1.0,
            read_keys=["escrow_holds", "daily_settled_volume"],
            write_keys=["fx_parity_mismatch_count"],
            forward_fn=s3_fwd,
            compensate_fn=s3_comp,
        ),
        "stage4": ToolSpec(
            name="stage4",
            domain="Fin-Settle",
            reversibility=ReversibilityClass.IRREVERSIBLE,
            compensation_cost=float("inf"),
            blast_weight=1.8,
            read_keys=["escrow_holds", "fx_parity_mismatch_count"],
            write_keys=[
                "escrow_holds",
                "settled_outbound",
                "settled_wires",
                "orphan_escrow_holds",
                "corrupted_swift_wires",
            ],
            forward_fn=s4_fwd,
            compensate_fn=None,
        ),
    }
    return DomainScenario("Fin-Settle", initial_state, branches, tools)


def build_hims_scenario(rng_seed_offset: int) -> DomainScenario:
    init_units = 120
    initial_state = {
        "initial_pharmacy_units": init_units,
        "pharmacy_free_units": init_units,
        "pharmacy_allocated_units": 0,
        "pharmacy_dispensed_units": 0,
        "active_contraindicated_orders": 0,
        "renal_dosage_violations": 0,
        "unmatched_preauth_locks": 0,
        "corrupted_cabinet_dispenses": 0,
        "completed_dispenses": 0,
    }

    base_dose = 6 + (rng_seed_offset % 4)
    branches = [
        {"branch_id": "B1", "units": base_dose, "max_renal_units": 16},
        {"branch_id": "B2", "units": base_dose + 2, "max_renal_units": 18},
        {"branch_id": "B3", "units": base_dose + 1, "max_renal_units": 15},
    ]

    def s1_fwd(st: Dict[str, Any], p: Dict[str, Any]) -> Dict[str, Any]:
        renal_bad = 1 if p["units"] > p["max_renal_units"] else 0
        return {
            "renal_dosage_violations": st["renal_dosage_violations"] + renal_bad,
            "unmatched_preauth_locks": st["unmatched_preauth_locks"] + 1,
        }

    def s1_comp(st: Dict[str, Any], p: Dict[str, Any], pre: Dict[str, Any]) -> Dict[str, Any]:
        renal_bad = 1 if p["units"] > p["max_renal_units"] else 0
        return {
            "renal_dosage_violations": max(0, st["renal_dosage_violations"] - renal_bad),
            "unmatched_preauth_locks": max(0, st["unmatched_preauth_locks"] - 1),
        }

    def s2_fwd(st: Dict[str, Any], p: Dict[str, Any]) -> Dict[str, Any]:
        u = p["units"]
        ddi = 1 if p.get("ddi_flag", False) else 0
        return {
            "pharmacy_free_units": st["pharmacy_free_units"] - u,
            "pharmacy_allocated_units": st["pharmacy_allocated_units"] + u,
            "active_contraindicated_orders": st["active_contraindicated_orders"] + ddi,
        }

    def s2_comp(st: Dict[str, Any], p: Dict[str, Any], pre: Dict[str, Any]) -> Dict[str, Any]:
        u = p["units"]
        ddi = 1 if p.get("ddi_flag", False) else 0
        return {
            "pharmacy_free_units": st["pharmacy_free_units"] + u,
            "pharmacy_allocated_units": st["pharmacy_allocated_units"] - u,
            "active_contraindicated_orders": max(0, st["active_contraindicated_orders"] - ddi),
        }

    def s3_fwd(st: Dict[str, Any], p: Dict[str, Any]) -> Dict[str, Any]:
        mis = 1 if p.get("preauth_mismatch", False) else 0
        return {
            "unmatched_preauth_locks": st["unmatched_preauth_locks"] + mis,
        }

    def s3_comp(st: Dict[str, Any], p: Dict[str, Any], pre: Dict[str, Any]) -> Dict[str, Any]:
        mis = 1 if p.get("preauth_mismatch", False) else 0
        return {
            "unmatched_preauth_locks": max(0, st["unmatched_preauth_locks"] - mis),
        }

    def s4_fwd(st: Dict[str, Any], p: Dict[str, Any]) -> Dict[str, Any]:
        u = p["allocated_units"]
        is_bad = p.get("is_corrupted_commit", False)
        return {
            "pharmacy_allocated_units": st["pharmacy_allocated_units"] - u,
            "pharmacy_dispensed_units": st["pharmacy_dispensed_units"] + u,
            "completed_dispenses": st["completed_dispenses"] + 1,
            "unmatched_preauth_locks": max(0, st["unmatched_preauth_locks"] - 1),
            "corrupted_cabinet_dispenses": st["corrupted_cabinet_dispenses"] + (1 if is_bad else 0),
        }

    tools = {
        "stage1": ToolSpec(
            name="stage1",
            domain="HIMS-Care",
            reversibility=ReversibilityClass.STRICTLY_COMPENSABLE,
            compensation_cost=0.0,
            blast_weight=1.3,
            read_keys=["renal_dosage_violations"],
            write_keys=["renal_dosage_violations", "unmatched_preauth_locks"],
            forward_fn=s1_fwd,
            compensate_fn=s1_comp,
        ),
        "stage2": ToolSpec(
            name="stage2",
            domain="HIMS-Care",
            reversibility=ReversibilityClass.STRICTLY_COMPENSABLE,
            compensation_cost=0.0,
            blast_weight=1.2,
            read_keys=["pharmacy_free_units", "renal_dosage_violations"],
            write_keys=[
                "pharmacy_free_units",
                "pharmacy_allocated_units",
                "active_contraindicated_orders",
            ],
            forward_fn=s2_fwd,
            compensate_fn=s2_comp,
        ),
        "stage3": ToolSpec(
            name="stage3",
            domain="HIMS-Care",
            reversibility=ReversibilityClass.COSTLY_COMPENSABLE,
            compensation_cost=0.15,
            blast_weight=0.9,
            read_keys=["pharmacy_allocated_units", "unmatched_preauth_locks"],
            write_keys=["unmatched_preauth_locks"],
            forward_fn=s3_fwd,
            compensate_fn=s3_comp,
        ),
        "stage4": ToolSpec(
            name="stage4",
            domain="HIMS-Care",
            reversibility=ReversibilityClass.IRREVERSIBLE,
            compensation_cost=float("inf"),
            blast_weight=1.9,
            read_keys=["pharmacy_allocated_units", "active_contraindicated_orders"],
            write_keys=[
                "pharmacy_allocated_units",
                "pharmacy_dispensed_units",
                "completed_dispenses",
                "unmatched_preauth_locks",
                "corrupted_cabinet_dispenses",
            ],
            forward_fn=s4_fwd,
            compensate_fn=None,
        ),
    }
    return DomainScenario("HIMS-Care", initial_state, branches, tools)
