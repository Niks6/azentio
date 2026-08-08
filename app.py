"""Minimal Streamlit UI: pick a role, ask questions, give feedback.

    streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from config import ROLE_PERMISSIONS
from agent.agent import answer
from store import feedback_db

feedback_db.init()

st.set_page_config(page_title="Azentio Financial Assistant", page_icon="💹")
st.title("💹 Financial-Data Assistant")
st.caption("Local RAG over company filings · RBAC-enforced · learns from feedback")

with st.sidebar:
    st.header("Access")
    role = st.selectbox("Your role", list(ROLE_PERMISSIONS.keys()))
    st.write("**Can access:**")
    for dc in sorted(ROLE_PERMISSIONS[role]):
        st.write(f"- `{dc}`")
    st.divider()
    st.caption("RBAC is enforced at the data layer: chunks outside your role's "
               "data classes are never retrieved.")

if "history" not in st.session_state:
    st.session_state.history = []

query = st.chat_input("Ask about the filings…")
if query:
    with st.spinner("Thinking…"):
        result = answer(query, role)
    st.session_state.history.append({"q": query, "r": result})

for i, turn in enumerate(st.session_state.history):
    with st.chat_message("user"):
        st.write(f"**[{turn['r']['role']}]** {turn['q']}")
    with st.chat_message("assistant"):
        st.write(turn["r"]["answer"])
        chunks = turn["r"].get("chunks", [])
        if chunks:
            with st.expander(f"Sources ({len(chunks)})"):
                for c in chunks:
                    m = c["meta"]
                    st.caption(f"{m['source']} · {m.get('kind')} · "
                               f"p.{m.get('page')} · `{m['data_class']}`")
                    st.text(c["text"][:400])

        # feedback controls (the learning loop)
        if not turn["r"].get("blocked"):
            cols = st.columns([1, 1, 5])
            if cols[0].button("👍", key=f"up{i}"):
                feedback_db.record(turn["r"]["role"], turn["q"], turn["r"]["answer"],
                                   vote=1, chunk_ids=[c["id"] for c in chunks])
                st.success("Recorded 👍")
            if cols[1].button("👎", key=f"down{i}"):
                st.session_state[f"corr{i}"] = True
            if st.session_state.get(f"corr{i}"):
                fix = st.text_input("What's the correct answer?", key=f"fix{i}")
                if st.button("Submit correction", key=f"sub{i}") and fix:
                    feedback_db.record(turn["r"]["role"], turn["q"],
                                       turn["r"]["answer"], vote=-1, correction=fix,
                                       chunk_ids=[c["id"] for c in chunks])
                    st.success("Thanks — future similar answers will use this.")
