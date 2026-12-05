"""
QuickCommerce Ops Copilot — Streamlit + LangGraph

An AI Operations & Customer Resolution Chatbot for Quick Commerce across:
  - Grocery delivery
  - Food delivery
  - Mobile apps
  - Medicine delivery

Run locally:
    uv run streamlit run streamlit_app.py
"""

from __future__ import annotations

import os
import time
import uuid

import streamlit as st
from langgraph.types import Command

from models import secrets_error
from qcommerce_graph import (
    AUTO_REFUND_LIMIT_INR,
    MAX_REWRITES,
    PASS_QUALITY_SCORE,
    active_provider,
    get_initial_state,
    get_qcommerce_graph,
)

st.set_page_config(
    page_title="QuickCommerce Ops Copilot",
    page_icon=":material/bolt:",
    layout="wide",
)

SUGGESTIONS = {
    ":green[:material/shopping_basket:] Grocery: melted ice cream & missing milk": (
        "My grocery order #QC-4821 arrived with melted ice cream and 2 missing milk cartons worth ₹650."
    ),
    ":orange[:material/fastfood:] Food: spilled curry & 45-min delay": (
        "Food order #FD-3312 arrived 45 minutes late and the curry spilled inside the bag. Total was ₹1,850."
    ),
    ":blue[:material/smartphone:] Mobile app: UPI double-debit on checkout": (
        "Your Android app crashed during UPI checkout for order #APP-7740 and debited ₹3,200 twice from my account."
    ),
    ":red[:material/medication:] Medicine: warm insulin pack (critical)": (
        "Urgent: my medicine order #MED-901 for insulin pens worth ₹2,400 arrived warm with a broken cold-pack seal."
    ),
}


@st.cache_data(show_spinner=False)
def get_workflow_diagram() -> bytes | None:
    """Render the LangGraph topology as a PNG once and cache it."""
    try:
        graph = get_qcommerce_graph()
        return graph.get_graph().draw_mermaid_png()
    except Exception:
        return None


def init_session_state() -> None:
    st.session_state.setdefault("chats", {})
    if "chat_id" not in st.session_state:
        st.session_state.chat_id = uuid.uuid4().hex
    st.session_state.chats.setdefault(
        st.session_state.chat_id,
        {
            "messages": [],
            "pending_interrupt": None,
            "thread_id": f"qc-{st.session_state.chat_id[:8]}",
        },
    )


def open_chat(chat_id: str) -> None:
    st.session_state.chat_id = chat_id


def new_chat() -> None:
    current = st.session_state.chats[st.session_state.chat_id]
    if current["messages"]:
        new_id = uuid.uuid4().hex
        st.session_state.chat_id = new_id
        st.session_state.chats[new_id] = {
            "messages": [],
            "pending_interrupt": None,
            "thread_id": f"qc-{new_id[:8]}",
        }


def render_steps(steps: list[dict], seconds: int, live: bool = False) -> None:
    if not steps:
        return
    label = f"Thought for {seconds} second{'s' if seconds != 1 else ''}"
    with st.status(label, type="compact", state="complete", expanded=live):
        for step in steps:
            with st.status(step["label"], type="step", state="complete"):
                st.markdown(step["detail"])


def render_summary_cards(meta: dict | None) -> None:
    if not meta or not meta.get("is_ticket"):
        return
    cols = st.columns(4)
    cols[0].metric("Sub-domain", meta.get("subdomain", "-").replace("_", " ").title())
    cols[1].metric("Order ID", meta.get("order_id", "UNSPECIFIED"))
    cols[2].metric("Amount", f"₹{meta.get('amount_inr', 0):,}")
    cols[3].metric("Draft score", f"{meta.get('quality_score', 0)}/10")


init_session_state()

chats = st.session_state.chats
open_id = st.session_state.chat_id
current_chat = chats[open_id]
messages = current_chat["messages"]
provider = active_provider()

# --------------------------------------------------------------------- Sidebar
with st.sidebar:
    st.title(":material/bolt: QuickCommerce Ops")
    st.caption("LangGraph multi-step resolution agent")

    st.button(
        "New chat",
        icon=":material/edit_square:",
        width="stretch",
        on_click=new_chat,
    )

    with st.container(border=True):
        if provider == "none":
            st.error("No API key found", icon=":material/key_off:")
            st.caption(
                "In Streamlit Cloud Secrets, use TOML quotes:\n"
                '`GROQ_API_KEY = "gsk_..."`'
            )
            session_key = st.text_input(
                "Or paste Groq / DeepSeek API key for this session",
                type="password",
                placeholder="gsk_... or sk-...",
                key="session_api_key",
            )
            if session_key.strip():
                cleaned = session_key.strip()
                if cleaned.startswith("gsk_"):
                    os.environ["GROQ_API_KEY"] = cleaned
                else:
                    os.environ["DEEPSEEK_API_KEY"] = cleaned
                st.rerun()
        else:
            st.caption(f"Model provider: **{provider}**")
        st.caption(
            f"Auto-refund limit: **₹{AUTO_REFUND_LIMIT_INR:,}**  \n"
            f"Quality gate: **≥ {PASS_QUALITY_SCORE}/10** (max {MAX_REWRITES} drafts)  \n"
            "Critical medicine: **Always human-reviewed**"
        )

    diagram_expander = st.expander("Workflow graph", icon=":material/account_tree:")
    if diagram_expander:
        with diagram_expander:
            png = get_workflow_diagram()
            if png is not None:
                st.image(
                    png,
                    alt="LangGraph workflow showing triage, parallel checks, draft/review loop, policy gate, and human approval",
                    width="stretch",
                )
            else:
                st.caption("Graph diagram unavailable offline; Mermaid source:")
                st.code(get_qcommerce_graph().get_graph().draw_mermaid(), language="mermaid")

    st.caption("Recent tickets")
    with st.container(gap=None):
        for cid, chat_data in reversed(list(chats.items())):
            if not chat_data["messages"]:
                continue
            first_text = chat_data["messages"][0]["content"]
            label = first_text[:44] + ("..." if len(first_text) > 44 else "")
            st.button(
                f"**{label}**" if cid == open_id else label,
                type="tertiary",
                wrap=False,
                key=f"chat_{cid}",
                on_click=open_chat,
                args=(cid,),
            )

# ------------------------------------------------------------------- Main header
st.header("Quick commerce resolution copilot")
st.caption(
    "Handles **Grocery**, **Food**, **Mobile App**, and **Medicine** escalations with "
    "parallel checks, a quality-review loop, and human-in-the-loop approval."
)

if provider == "none":
    err = secrets_error()
    if err:
        st.error(
            f"Could not parse Streamlit Secrets (`secrets.toml`): `{err}`\n\n"
            'Make sure the value is wrapped in quotes in **App Settings → Secrets**:\n'
            '```toml\nGROQ_API_KEY = "gsk_your_key_here"\n```',
            title="Secrets format error",
            icon=":material/error:",
        )
    else:
        st.error(
            "No LLM API key configured. Set `GROQ_API_KEY` (or `DEEPSEEK_API_KEY`) in "
            'Streamlit Cloud **App Settings → Secrets** using quotes (`GROQ_API_KEY = "gsk_..."`), '
            "or paste it in the sidebar for this session.",
            title="API key required",
            icon=":material/error:",
        )

# ------------------------------------------------------------------ Chat history
for msg in messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            render_steps(msg.get("steps", []), msg.get("seconds", 1), live=False)
            render_summary_cards(msg.get("meta"))
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if outcome := msg.get("outcome"):
                st.caption(f"Outcome: {outcome}")
            st.feedback("thumbs", key=f"feedback_{msg['id']}", persist_state="session")

# ----------------------------------------------------- Human-in-the-loop card
if pending := current_chat.get("pending_interrupt"):
    with st.container(border=True):
        st.subheader(":material/verified_user: Operator approval required")
        for reason in pending.get("reasons", []):
            st.warning(reason, icon=":material/gavel:")

        st.caption(
            f"Sub-domain: **{pending.get('subdomain', '')}** | "
            f"Order: `{pending.get('order_id', 'UNSPECIFIED')}`"
        )
        st.text_area(
            "Proposed customer resolution",
            value=pending.get("draft", ""),
            height=110,
            disabled=True,
            key=f"draft_preview_{open_id}",
        )

        col_amt, col_approve, col_reject = st.columns([2, 1, 1], vertical_alignment="bottom")
        approved_amount = col_amt.number_input(
            "Approved refund / credit (₹)",
            min_value=0,
            max_value=50000,
            value=int(pending.get("amount_inr", 0)),
            step=50,
            key=f"approve_amt_{open_id}",
        )
        approve_clicked = col_approve.button(
            "Approve & settle",
            type="primary",
            icon=":material/check_circle:",
            width="stretch",
            key=f"approve_btn_{open_id}",
        )
        reject_clicked = col_reject.button(
            "Reject",
            type="secondary",
            icon=":material/cancel:",
            width="stretch",
            key=f"reject_btn_{open_id}",
        )

        if approve_clicked or reject_clicked:
            action = "approve" if approve_clicked else "reject"
            graph = get_qcommerce_graph()
            config = {"configurable": {"thread_id": current_chat["thread_id"]}}
            t0 = time.perf_counter()
            with st.chat_message("assistant"):
                with st.status(":shimmer[Resuming checkpointed workflow...]", type="compact") as status:
                    result = graph.invoke(
                        Command(resume={"action": action, "amount_inr": int(approved_amount)}),
                        config,
                    )
                    elapsed = max(1, round(time.perf_counter() - t0))
                    status.update(label=f"Resumed and completed in {elapsed}s", state="complete")

                st.markdown(result["final_response"])
                st.caption(f"Outcome: {result['outcome']}")

            messages.append(
                {
                    "id": uuid.uuid4().hex,
                    "role": "assistant",
                    "content": result["final_response"],
                    "steps": result.get("steps", []),
                    "seconds": elapsed,
                    "outcome": result.get("outcome", ""),
                    "meta": {
                        "is_ticket": result.get("is_ticket", True),
                        "subdomain": result.get("subdomain", ""),
                        "order_id": result.get("order_id", ""),
                        "amount_inr": result.get("amount_inr", 0),
                        "quality_score": result.get("quality_score", 0),
                    },
                }
            )
            current_chat["pending_interrupt"] = None
            st.rerun()

# ------------------------------------------------------------ Input & suggestions
prompt = st.chat_input(
    "Describe a quick-commerce issue (grocery, food, mobile app, medicine)...",
    submit_mode="disable",
    disabled=(provider == "none" or current_chat.get("pending_interrupt") is not None),
)

if not messages:
    suggestions_slot = st.empty()
    selected = suggestions_slot.pills(
        "Try a sample quick-commerce ticket",
        list(SUGGESTIONS.keys()),
        key=f"suggestions_{open_id}",
    )
    if selected:
        prompt = SUGGESTIONS[selected]
    if prompt:
        suggestions_slot.empty()

if prompt:
    messages.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    graph = get_qcommerce_graph()
    # Use a fresh thread per ticket so each escalation runs cleanly through the graph
    ticket_thread = f"qc-{open_id[:8]}-{len(messages)}"
    current_chat["thread_id"] = ticket_thread
    config = {"configurable": {"thread_id": ticket_thread}}

    t0 = time.perf_counter()
    with st.chat_message("assistant"):
        with st.status(":shimmer[Running LangGraph triage, parallel checks & quality review...]", type="compact") as status:
            result = graph.invoke(get_initial_state(prompt), config)
            elapsed = max(1, round(time.perf_counter() - t0))
            for step in result.get("steps", []):
                with st.status(step["label"], type="step", state="complete"):
                    st.markdown(step["detail"])
            status.update(label=f"Thought for {elapsed} second{'s' if elapsed != 1 else ''}", state="complete")

        if "__interrupt__" in result:
            interrupt_payload = result["__interrupt__"][0].value
            current_chat["pending_interrupt"] = interrupt_payload
            st.info(
                "This escalation paused at the **Human-in-the-Loop** checkpoint. "
                "Review the draft and approve or reject below.",
                icon=":material/pause_circle:",
            )
        else:
            render_summary_cards(
                {
                    "is_ticket": result.get("is_ticket", True),
                    "subdomain": result.get("subdomain", ""),
                    "order_id": result.get("order_id", ""),
                    "amount_inr": result.get("amount_inr", 0),
                    "quality_score": result.get("quality_score", 0),
                }
            )
            st.markdown(result["final_response"])
            st.caption(f"Outcome: {result.get('outcome', '')}")

            messages.append(
                {
                    "id": uuid.uuid4().hex,
                    "role": "assistant",
                    "content": result["final_response"],
                    "steps": result.get("steps", []),
                    "seconds": elapsed,
                    "outcome": result.get("outcome", ""),
                    "meta": {
                        "is_ticket": result.get("is_ticket", True),
                        "subdomain": result.get("subdomain", ""),
                        "order_id": result.get("order_id", ""),
                        "amount_inr": result.get("amount_inr", 0),
                        "quality_score": result.get("quality_score", 0),
                    },
                }
            )

    # Keep most recently active chat at top of sidebar
    chats[open_id] = chats.pop(open_id)
    st.rerun()
