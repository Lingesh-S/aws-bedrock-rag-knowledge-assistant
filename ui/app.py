"""Chat page. Start the API first, then run: streamlit run ui/app.py"""

import os
import re

import streamlit as st

from rag_assistant.api import client

API_URL = os.environ.get("RAG_API_URL", "http://127.0.0.1:8100")
EXAMPLES = [
    "What is a funnel account?",
    "Who is the beneficial owner when a trust holds the shares?",
    "How much did Americans lose to digital asset investment scams in 2025?",
    "Who won the 2022 World Cup?",
]


def plain(text: str) -> str:
    """Show text as it is. Documents may contain $, images or links that Markdown would act on."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|~$<>:&@])", r"\\\1", " ".join(text.split()))


def show_sources(citations: list[dict]) -> None:
    for c in citations:
        place = f"page {c['page']}" if c["page"] else c["section"] or "whole file"
        st.markdown(f"**\\[{c['number']}\\]** {plain(c['source'])}, {plain(place)}")
        st.markdown(f"> {plain(c['quote'])}")


def show_reply(reply: dict) -> None:
    if reply["error"]:
        st.error(reply["error"], icon=":material/error:")
        return
    st.markdown(plain(reply["text"]))
    if reply["citations"]:
        with st.expander("Sources and quotes", icon=":material/format_quote:", expanded=True):
            show_sources(reply["citations"])
    if reply["dropped"]:
        st.caption(f"{reply['dropped']} sentence(s) left out: the quote was not in the documents.")


def get_reply(question: str) -> dict:
    """Show sentences as they arrive and return the finished reply."""
    reply = {"error": None, "text": "", "citations": [], "dropped": 0}
    status, text = st.empty(), st.empty()
    status.caption(":shimmer[Searching the documents]")
    sentences = []
    try:
        for name, data in client.ask_stream(API_URL, question):
            if name == "searched":
                status.caption(f":shimmer[Reading {data['passages']} passages]")
            elif name == "sentence":
                sentences.append(data["text"])
                text.markdown(plain(" ".join(sentences)))
            elif name == "answer":
                reply |= {
                    "text": data["text"],
                    "citations": data["citations"],
                    "dropped": data["dropped_claims"],
                }
    except client.ApiError as error:
        reply["error"] = f"No answer: {plain(str(error))}"
    status.empty()
    text.empty()
    return reply


st.set_page_config(page_title="Ask the documents", page_icon=":material/find_in_page:")
st.title("Ask the documents")
st.caption(
    "Every sentence is backed by a quote found in the documents. If there is none, it says so."
)

try:
    health = client.health(API_URL)
    documents = client.documents(API_URL) if health["ready"] else []
except client.ApiError as error:
    st.error(plain(str(error)), icon=":material/error:")
    st.stop()
if not health["ready"]:
    st.error(plain(health["detail"]), icon=":material/error:")
    st.stop()

messages = st.session_state.setdefault("messages", [])

with st.sidebar:
    st.subheader("Documents")
    for document in documents:
        st.markdown(f"{plain(document['title'])}  \n:small[{plain(document['source'])}]")
    st.caption(f"Model: {plain(health['chat_model'])} ({health['provider']})")
    if st.button("Clear chat", icon=":material/delete:", disabled=not messages):
        messages.clear()
        st.rerun()

for message in messages:
    with st.chat_message("user"):
        st.markdown(plain(message["question"]))
    with st.chat_message("assistant"):
        show_reply(message["reply"])

question = st.chat_input(
    "Ask a question about the documents", max_chars=1000, submit_mode="disable"
)
if not messages:
    examples = st.empty()
    picked = examples.pills("Try one of these", EXAMPLES)
    question = question or picked
    if question:
        examples.empty()

if question:
    with st.chat_message("user"):
        st.markdown(plain(question))
    with st.chat_message("assistant"):
        reply = get_reply(question)
    messages.append({"question": question, "reply": reply})
    st.rerun()  # draws the finished reply from the history and enables "Clear chat"
st.caption("Each question is answered on its own. Earlier messages are not used.")
