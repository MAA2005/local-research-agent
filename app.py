"""Streamlit UI:  streamlit run app.py"""
import streamlit as st

import agent
import config
import rag

st.set_page_config(page_title="Local Research Agent", layout="wide")
st.title("Local Research Agent")

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    model = st.text_input("Model", config.MODEL)
    use_tools = st.toggle("Agent mode (tools on)", True)
    modes = ["dense", "bm25", "hybrid"]
    config.RETRIEVAL_MODE = st.selectbox("Retrieval", modes, index=modes.index(config.RETRIEVAL_MODE), key="retrieval")
    st.divider()
    try:
        st.caption(f"Indexed chunks: {rag.count()}")
    except Exception as e:
        st.caption(f"Index unavailable: {e}")
    uploads = st.file_uploader("Add documents", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if uploads:
        config.DOCS_DIR.mkdir(exist_ok=True)
        for f in uploads:
            (config.DOCS_DIR / f.name).write_bytes(f.getbuffer())
        st.info(f"{len(uploads)} file(s) saved. Click Re-index.")
    if st.button("Re-index documents"):
        with st.spinner("Indexing..."):
            try:
                info = rag.ingest()
                st.success(f"{info['chunks']} chunks from {info['files']} files.")
                if info["empty_pages"]:
                    st.warning(f"{info['empty_pages']} pages had no text (scanned PDF?).")
            except Exception as e:
                st.error(f"Indexing failed: {e}")


def show(res):
    if res.error:
        st.error(res.error)
    st.markdown(res.answer)
    if res.sources:
        st.markdown("**Sources**")
        for i, label in res.sources.items():
            st.markdown(f"- **[{i}]** {label}")
    if res.invalid_cited:
        st.warning(f"Answer cites sources that were never retrieved: {res.invalid_cited}")
    if res.steps:
        with st.expander("Tool trace"):
            for s in res.steps:
                st.write(f"{'ok' if s['ok'] else 'FAILED'} `{s['tool']}` {s['args']} ({s.get('secs', '?')}s) {s.get('error', '')}")
                if s.get("preview"):
                    st.caption(s["preview"])
    st.caption(f"{res.latency_s}s | {res.tool_calls} tool calls, {res.tool_failures} failed | {res.tokens} tokens")


for q, res in st.session_state.history:
    st.chat_message("user").write(q)
    with st.chat_message("assistant"):
        show(res)

question = st.chat_input("Ask a question (each question is answered independently)")
if question:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        status = st.status("Working...", expanded=True)

        def on_step(kind, p):
            if kind == "nudge":
                status.write("model skipped tools; asking it to use one")
            elif kind == "tool_call":
                status.write(f"tool: `{p['name']}` {p['args']}")
            else:
                status.write(f"{'ok' if p['ok'] else 'FAILED'}: {p['preview']}")

        res = agent.run(question, use_tools=use_tools, model=model, on_step=on_step)
        status.update(label="Done", state="complete", expanded=False)
        show(res)
    st.session_state.history.append((question, res))
