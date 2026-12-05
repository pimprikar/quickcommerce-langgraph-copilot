"""
Quick Commerce Operations & Customer Resolution Copilot (LangGraph)

Covers 4 sub-domains:
  - grocery:     Grocery delivery (missing/spoiled items, cold-chain, substitutions)
  - food:        Food delivery (spilled/cold food, SLA breach, wrong restaurant item)
  - mobile_app:  Mobile apps (UPI double-debit, checkout crash, promo failure)
  - medicine:    Medicine delivery (prescription check, wrong dosage, cold-chain urgency)

LangGraph features demonstrated:
  1. Structured Output Triage (Pydantic)
  2. Parallel Fan-Out / Fan-In Checks (3 concurrent nodes + operator.add reducer)
  3. Quality-Gate Write -> Review -> Rewrite Loop (with MAX_REWRITES cap)
  4. Conditional Routing (quality gate + auto-approval vs human-in-the-loop)
  5. Human-in-the-Loop Pause & Resume (interrupt + Command(resume=...))
  6. Thread-scoped Checkpointing (MemorySaver)
"""

from __future__ import annotations

import operator
import time
from typing import Annotated, Literal

from pydantic import BaseModel, Field
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt

from models import get_model, which_provider

AUTO_REFUND_LIMIT_INR = 1500
PASS_QUALITY_SCORE = 7
MAX_REWRITES = 2


class TicketTriage(BaseModel):
    subdomain: Literal["grocery", "food", "mobile_app", "medicine"] = Field(
        description="Quick commerce sub-domain: grocery, food, mobile_app, or medicine"
    )
    issue_type: Literal[
        "missing_item",
        "quality_or_spoilage",
        "late_sla",
        "payment_or_app_bug",
        "prescription_or_safety",
    ] = Field(description="Primary category of the issue")
    urgency: Literal["critical", "high", "normal"] = Field(
        description="Urgency level; medicine cold-chain/wrong-dosage or double-debit is critical/high"
    )
    order_id: str = Field(
        description="Extracted order ID like QC-4821, or 'UNSPECIFIED' if none mentioned"
    )
    amount_inr: int = Field(
        description="Disputed or refund amount in INR as a whole number (0 if not mentioned)"
    )
    is_ticket: bool = Field(
        description="True if this is an order/app/delivery issue or ticket; False if it is a general policy question"
    )


class DraftReview(BaseModel):
    score: int = Field(description="Quality score from 1 to 10 for empathy, accuracy, and policy clarity")
    critique: str = Field(description="One concise sentence explaining what to improve, or 'Looks great.'")


class QCommerceState(TypedDict):
    user_message: str
    subdomain: str
    issue_type: str
    urgency: str
    order_id: str
    amount_inr: int
    is_ticket: bool
    checks: Annotated[list[dict], operator.add]
    steps: Annotated[list[dict], operator.add]
    draft: str
    quality_score: int
    critique: str
    rewrites: Annotated[int, operator.add]
    risk_flag: bool
    human_decision: dict | None
    final_response: str
    outcome: str


def _build_graph():
    builder = StateGraph(QCommerceState)

    def triage_node(state: QCommerceState) -> dict:
        model = get_model(temperature=0.0, max_tokens=300)
        triager = model.with_structured_output(TicketTriage)
        result: TicketTriage = triager.invoke(
            "You are a Quick Commerce Operations Triage Agent.\n"
            "Classify the user's message across our 4 sub-domains: grocery, food, mobile_app, medicine.\n"
            "Extract order_id (or 'UNSPECIFIED') and amount_inr (whole number INR, 0 if none).\n\n"
            f"User message: {state['user_message']}"
        )
        detail = (
            f"Sub-domain: **{result.subdomain}** | Issue: `{result.issue_type}` | "
            f"Urgency: **{result.urgency}** | Order: `{result.order_id}` | Amount: ₹{result.amount_inr}"
        )
        return {
            "subdomain": result.subdomain,
            "issue_type": result.issue_type,
            "urgency": result.urgency,
            "order_id": result.order_id,
            "amount_inr": max(0, result.amount_inr),
            "is_ticket": result.is_ticket,
            "steps": [{"label": f"Triage ({result.subdomain})", "detail": detail}],
        }

    def route_after_triage(state: QCommerceState) -> str:
        if not state["is_ticket"]:
            return "general_qa"
        return "run_checks"

    def general_qa_node(state: QCommerceState) -> dict:
        model = get_model(temperature=0.2, max_tokens=400)
        reply = model.invoke(
            "You are a helpful Quick Commerce Operations Copilot covering Grocery delivery, "
            "Food delivery, Mobile Apps, and Medicine delivery.\n"
            f"Auto-refund threshold is ₹{AUTO_REFUND_LIMIT_INR}; critical medicine issues always require pharmacist/ops approval.\n\n"
            f"Question: {state['user_message']}"
        )
        text = reply.content.strip()
        return {
            "final_response": text,
            "outcome": "Answered general policy/ops question.",
            "steps": [{"label": "Policy Q&A", "detail": "Answered directly without ticket workflow."}],
        }

    def dispatch_checks_node(state: QCommerceState) -> dict:
        return {}

    def check_order_telemetry(state: QCommerceState) -> dict:
        time.sleep(0.35)
        sub = state["subdomain"]
        oid = state["order_id"]
        if sub == "grocery":
            note = f"Dark-store pick log for `{oid}`: cold-chain bag seal scanned 14m late; 1 item unpicked."
        elif sub == "food":
            note = f"Rider GPS for `{oid}`: 19m kitchen delay + 11m transit; tilt sensor triggered."
        elif sub == "mobile_app":
            note = f"App telemetry for `{oid}`: Android v5.14.2 checkout webhook timeout; duplicate UPI intent."
        else:
            note = f"Pharmacy dispatch for `{oid}`: insulated pouch temperature logged at 9.2°C (threshold 8°C)."
        return {
            "checks": [{"source": "Order Telemetry", "finding": note}],
            "steps": [{"label": "Checked order & rider telemetry", "detail": note}],
        }

    def check_partner_inventory(state: QCommerceState) -> dict:
        time.sleep(0.35)
        sub = state["subdomain"]
        if sub == "grocery":
            note = "Dark Store #BLR-09: replacement stock available for 10-min express re-dispatch."
        elif sub == "food":
            note = "Partner kitchen confirmed order packed; eligible for 100% partner-funded remake/refund."
        elif sub == "mobile_app":
            note = "Payment gateway reconciliation: 1 captured, 1 dangling auth hold pending auto-reversal."
        else:
            note = "Licensed Pharmacist Desk: batch verified; replacement requires cold-pack priority courier."
        return {
            "checks": [{"source": "Partner & Inventory", "finding": note}],
            "steps": [{"label": "Checked partner & inventory", "detail": note}],
        }

    def check_customer_risk(state: QCommerceState) -> dict:
        time.sleep(0.35)
        high_amount = state["amount_inr"] > 4000
        risk_flag = high_amount and state["issue_type"] == "missing_item"
        note = (
            "Elevated claim value — flagged for manual audit."
            if risk_flag
            else "Customer tier: Plus Member | 0 prior disputes in 90 days | Risk score: Low."
        )
        return {
            "risk_flag": risk_flag,
            "checks": [{"source": "Customer & Fraud", "finding": note}],
            "steps": [{"label": "Checked customer & risk profile", "detail": note}],
        }

    def draft_response_node(state: QCommerceState) -> dict:
        model = get_model(temperature=0.2, max_tokens=450)
        findings = "\n".join(f"- {c['source']}: {c['finding']}" for c in state["checks"])
        prompt = (
            "You are a Quick Commerce Customer & Ops Resolution Agent.\n"
            "Write a clear, empathetic, actionable resolution message (3-4 sentences) for the customer, "
            "plus a 1-line **Next Ops Action**.\n"
            "Use INR (₹) for amounts.\n\n"
            f"Sub-domain: {state['subdomain']}\n"
            f"Issue: {state['issue_type']} (Urgency: {state['urgency']})\n"
            f"Order ID: {state['order_id']}\n"
            f"Amount: ₹{state['amount_inr']}\n"
            f"User message: {state['user_message']}\n"
            f"Verification findings:\n{findings}\n"
        )
        if state.get("critique") and state.get("rewrites", 0) > 0:
            prompt += f"\nPrevious draft was scored {state['quality_score']}/10. Improve based on: {state['critique']}"

        reply = model.invoke(prompt)
        draft_text = reply.content.strip()
        attempt = state.get("rewrites", 0) + 1
        return {
            "draft": draft_text,
            "rewrites": 1,
            "steps": [{"label": f"Drafted resolution (attempt {attempt})", "detail": draft_text}],
        }

    def review_response_node(state: QCommerceState) -> dict:
        model = get_model(temperature=0.0, max_tokens=200)
        reviewer = model.with_structured_output(DraftReview)
        review: DraftReview = reviewer.invoke(
            "Score this Quick Commerce customer resolution from 1 to 10 for empathy, "
            "accuracy to the sub-domain, and clear next action.\n\n"
            f"Sub-domain: {state['subdomain']} | Amount: ₹{state['amount_inr']}\n"
            f"Draft:\n{state['draft']}"
        )
        return {
            "quality_score": review.score,
            "critique": review.critique,
            "steps": [
                {
                    "label": f"Quality review: {review.score}/10",
                    "detail": review.critique,
                }
            ],
        }

    def route_after_review(state: QCommerceState) -> str:
        if state["quality_score"] >= PASS_QUALITY_SCORE or state["rewrites"] >= MAX_REWRITES:
            return "policy_gate"
        return "rewrite"

    def policy_gate_node(state: QCommerceState) -> dict:
        return {}

    def route_policy_gate(state: QCommerceState) -> str:
        needs_human = (
            state["amount_inr"] > AUTO_REFUND_LIMIT_INR
            or (state["subdomain"] == "medicine" and state["urgency"] == "critical")
            or state.get("risk_flag", False)
        )
        return "ops_approval" if needs_human else "auto_settle"

    def ops_approval_node(state: QCommerceState) -> dict:
        reasons = []
        if state["amount_inr"] > AUTO_REFUND_LIMIT_INR:
            reasons.append(f"Amount ₹{state['amount_inr']} exceeds ₹{AUTO_REFUND_LIMIT_INR} auto-limit")
        if state["subdomain"] == "medicine" and state["urgency"] == "critical":
            reasons.append("Critical medicine/cold-chain safety escalation")
        if state.get("risk_flag"):
            reasons.append("Risk audit flag triggered")

        decision = interrupt(
            {
                "question": "Operator approval required before issuing resolution",
                "reasons": reasons,
                "subdomain": state["subdomain"],
                "order_id": state["order_id"],
                "amount_inr": state["amount_inr"],
                "draft": state["draft"],
            }
        )
        action = decision.get("action", "reject")
        approved_amount = decision.get("amount_inr", state["amount_inr"])
        return {
            "human_decision": decision,
            "amount_inr": approved_amount,
            "steps": [
                {
                    "label": f"Operator decision: {action}",
                    "detail": f"Approved amount: ₹{approved_amount}",
                }
            ],
        }

    def route_after_human(state: QCommerceState) -> str:
        decision = state.get("human_decision") or {}
        return "settle" if decision.get("action") == "approve" else "reject"

    def settle_node(state: QCommerceState) -> dict:
        amt = state["amount_inr"]
        outcome = (
            f"Approved & settled for `{state['order_id']}` ({state['subdomain']}): ₹{amt} refund/credit initiated."
            if amt > 0
            else f"Resolved `{state['order_id']}` ({state['subdomain']}) with priority replacement/ops action."
        )
        return {
            "final_response": state["draft"],
            "outcome": outcome,
            "steps": [{"label": "Resolution executed", "detail": outcome}],
        }

    def reject_node(state: QCommerceState) -> dict:
        outcome = f"Escalation rejected by operator for `{state['order_id']}`. Held for manual investigation."
        return {
            "final_response": (
                f"Your request for order `{state['order_id']}` has been reviewed by our operations team "
                "and placed on hold for further verification. A specialist will contact you within 2 hours."
            ),
            "outcome": outcome,
            "steps": [{"label": "Escalation rejected", "detail": outcome}],
        }

    builder.add_node("triage", triage_node)
    builder.add_node("general_qa", general_qa_node)
    builder.add_node("run_checks", dispatch_checks_node)
    builder.add_node("check_telemetry", check_order_telemetry)
    builder.add_node("check_partner", check_partner_inventory)
    builder.add_node("check_risk", check_customer_risk)
    builder.add_node("draft", draft_response_node)
    builder.add_node("review", review_response_node)
    builder.add_node("policy_gate", policy_gate_node)
    builder.add_node("ops_approval", ops_approval_node)
    builder.add_node("settle", settle_node)
    builder.add_node("reject", reject_node)

    builder.add_edge(START, "triage")
    builder.add_conditional_edges(
        "triage",
        route_after_triage,
        {"general_qa": "general_qa", "run_checks": "run_checks"},
    )
    builder.add_edge("general_qa", END)

    # Parallel fan-out & fan-in
    builder.add_edge("run_checks", "check_telemetry")
    builder.add_edge("run_checks", "check_partner")
    builder.add_edge("run_checks", "check_risk")
    builder.add_edge("check_telemetry", "draft")
    builder.add_edge("check_partner", "draft")
    builder.add_edge("check_risk", "draft")

    # Quality-gate loop
    builder.add_edge("draft", "review")
    builder.add_conditional_edges(
        "review",
        route_after_review,
        {"rewrite": "draft", "policy_gate": "policy_gate"},
    )

    # Policy gate -> auto-settle or human-in-the-loop
    builder.add_conditional_edges(
        "policy_gate",
        route_policy_gate,
        {"ops_approval": "ops_approval", "auto_settle": "settle"},
    )
    builder.add_conditional_edges(
        "ops_approval",
        route_after_human,
        {"settle": "settle", "reject": "reject"},
    )
    builder.add_edge("settle", END)
    builder.add_edge("reject", END)

    return builder.compile(checkpointer=MemorySaver())


_GRAPH = None


def get_qcommerce_graph():
    """Return a singleton compiled LangGraph with MemorySaver checkpointer."""
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = _build_graph()
    return _GRAPH


def get_initial_state(user_message: str) -> QCommerceState:
    return {
        "user_message": user_message,
        "subdomain": "",
        "issue_type": "",
        "urgency": "normal",
        "order_id": "UNSPECIFIED",
        "amount_inr": 0,
        "is_ticket": True,
        "checks": [],
        "steps": [],
        "draft": "",
        "quality_score": 0,
        "critique": "",
        "rewrites": 0,
        "risk_flag": False,
        "human_decision": None,
        "final_response": "",
        "outcome": "",
    }


def active_provider() -> str:
    return which_provider()
