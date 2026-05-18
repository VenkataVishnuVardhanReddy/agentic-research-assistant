import streamlit as st
from agent import app as agent_app

st.set_page_config(page_title="Agentic Research Assistant", layout="wide")

st.title("📚 Agentic Research Assistant")
st.markdown("Powered by LangGraph, LangChain, and Groq (Llama 3.1)")

query = st.text_input("Enter your research question:")

if st.button("Research"):
    if query:
        with st.spinner("Agent is researching..."):
            inputs = {"question": query}
            
            try:
                final_state = agent_app.invoke(inputs)
                
                st.success("Research Complete!")
                
                # Show routing metadata
                search_term = final_state.get('search_query', 'N/A')
                source_used = final_state.get('source', 'N/A')
                st.info(f"🔍 **Agent's Internal Search Query:** `{search_term}` (Routed to: `{source_used}`)")
                
                # Answer
                st.markdown("### Answer")
                st.write(final_state.get("generation", "No generation found."))

                # ── Fix 2: RAGAS Scores ────────────────────────────────────────
                st.markdown("---")
                st.markdown("### 📊 Answer Quality Scores (RAGAS)")
                ragas = final_state.get("ragas_scores")

                if ragas is None:
                    st.warning("RAGAS scores not available for this response.")
                elif ragas.get("faithfulness") is None:
                    note = ragas.get("note", "")
                    st.warning(f"RAGAS scoring skipped. {note}")
                else:
                    col1, col2 = st.columns(2)
                    faithfulness = ragas["faithfulness"]
                    relevancy = ragas["answer_relevancy"]

                    with col1:
                        color_f = "green" if faithfulness >= 0.7 else ("orange" if faithfulness >= 0.4 else "red")
                        st.metric(
                            label="🔒 Faithfulness",
                            value=f"{faithfulness:.3f}",
                            help="How grounded is the answer in the retrieved documents? (1.0 = perfect)"
                        )
                        st.progress(faithfulness)

                    with col2:
                        st.metric(
                            label="🎯 Answer Relevancy",
                            value=f"{relevancy:.3f}",
                            help="How relevant is the answer to the original question? (1.0 = perfect)"
                        )
                        st.progress(relevancy)

                    if ragas.get("note"):
                        st.caption(f"ℹ️ {ragas['note']}")
                # ──────────────────────────────────────────────────────────────

                # Retrieved documents
                with st.expander("View Retrieved Documents"):
                    docs = final_state.get("documents", [])
                    st.write(f"Retrieved {len(docs)} relevant documents.")
                    for i, d in enumerate(docs):
                        st.markdown(f"**Document {i+1}:**")
                        st.write(d.page_content)
                        st.divider()
                        
            except Exception as e:
                import traceback
                st.error(f"An error occurred: {e}")
                st.code(traceback.format_exc())
    else:
        st.warning("Please enter a question.")
