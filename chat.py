from __future__ import annotations

import os
from typing import List, Optional

import streamlit as st

from llm_client import ChatMessage, LLMClient
from rag_client import RAGClient
from ragas_evaluator import RAGASEvaluator


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []  # list[dict(role, content)] for UI
    if "history" not in st.session_state:
        st.session_state.history = []  # list[ChatMessage] for LLM


st.set_page_config(page_title="NASA Mission Intelligence", page_icon="🚀", layout="wide")
init_state()

st.title("🚀 NASA Mission Intelligence")
st.caption("Ask questions about Apollo 11, Apollo 13, and Challenger. Answers are grounded in retrieved NASA documents.")

with st.sidebar:
    st.header("Settings")
    mission = st.selectbox("Mission filter", ["All", "Apollo 11", "Apollo 13", "Challenger"], index=0)
    top_k = st.slider("Top-k retrieved chunks", min_value=2, max_value=12, value=6, step=1)

    answer_model = st.text_input("Answer model", value="gpt-5.1-chat-latest")
    eval_llm_model = st.text_input("RAGAS eval model", value="gpt-4o-mini")
    temperature = st.slider("Answer temperature (some models ignore/force default)", 0.0, 1.0, 1.0, 0.1)

    chroma_dir = st.text_input("Chroma dir", value="chromadb")
    collection_name = st.text_input("Collection", value="nasa_missions")

    st.divider()
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.session_state.history = []
        st.rerun()

# Initialize clients (fail fast with nice errors)
try:
    rag = RAGClient(chroma_dir=chroma_dir, collection_name=collection_name)
    llm = LLMClient(model=answer_model, temperature=temperature if temperature != 1.0 else None)
    evaluator = RAGASEvaluator(eval_llm_model=eval_llm_model)
except Exception as e:
    st.error(f"Setup error: {e}")
    st.stop()

# Render existing messages
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("scores"):
            st.caption("RAGAS scores")
            st.json(m["scores"], expanded=False)


prompt = st.chat_input("Ask a question about a mission...")
if prompt:
    # User message
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.history.append(ChatMessage(role="user", content=prompt))

    with st.chat_message("user"):
        st.markdown(prompt)

    # Retrieve context
    chunks = rag.retrieve(prompt, top_k=top_k, mission=mission)
    context = rag.build_context(chunks)

    # Generate answer
    answer = llm.answer(prompt, context=context, history=st.session_state.history)

    # Evaluate
    contexts = [c.text for c in chunks]
    eval_result = evaluator.evaluate(prompt, contexts=contexts, answer=answer)

    scores = eval_result.metrics
    if eval_result.error and scores:
        scores = {**scores, "warning": eval_result.error}
    elif eval_result.error and not scores:
        scores = {"warning": eval_result.error}

    assistant_payload = {"role": "assistant", "content": answer, "scores": scores}
    st.session_state.messages.append(assistant_payload)
    st.session_state.history.append(ChatMessage(role="assistant", content=answer))

    with st.chat_message("assistant"):
        st.markdown(answer)
        if scores:
            st.caption("RAGAS scores")
            st.json(scores, expanded=False)

        with st.expander("Retrieved context (debug)"):
            if chunks:
                for i, c in enumerate(chunks, start=1):
                    st.markdown(f"**Snippet {i}** — {c.mission} — {os.path.basename(c.source)} — distance: {c.distance:.4f}")
                    st.code(c.text[:1200] + ("..." if len(c.text) > 1200 else ""))
            else:
                st.write("No chunks retrieved.")
