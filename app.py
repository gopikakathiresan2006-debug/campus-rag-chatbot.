import streamlit as st
from rag_chatbot import CampusRAG

st.caption("A document question-answering demo using the fictional 2026–27 student handbook.")
st.title("🎓 Riverbend Campus Help Bot")
st.caption("A Retrieval-Augmented Generation (RAG) demo using the fictional 2026–27 student handbook.")

@st.cache_resource
def load_bot():
    return CampusRAG()

try:
    bot = load_bot()
except Exception as exc:
   st.error("The chatbot could not load its handbook or text retrieval system.")
    st.code(str(exc))
    st.info("Check the setup steps in README.md, then restart the app.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("About this project")
    st.write("The bot searches the supplied handbook and answers only from the retrieved sections.")
    st.write("If the handbook does not contain the answer, it should say so.")
    st.caption("Fictional practice college. Do not use this as information about a real institution.")
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about the campus handbook...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the handbook and preparing an answer..."):
            result = bot.answer(question)
        st.markdown(result["answer"])
        if result["sources"]:
            with st.expander("Handbook sections used"):
                for source in result["sources"]:
                    st.markdown(f'**{source["section"]}**')
                    st.caption(source["text"])
    st.session_state.messages.append({"role": "assistant", "content": result["answer"]})
