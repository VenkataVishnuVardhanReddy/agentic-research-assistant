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
                # Run the graph ONCE and capture the full final memory state
                final_state = agent_app.invoke(inputs)
                
                st.success("Research Complete!")
                
                # Show exactly what the agent searched for
                search_term = final_state.get('search_query', 'N/A')
                source_used = final_state.get('source', 'N/A')
                st.info(f"🔍 **Agent's Internal Search Query:** `{search_term}` (Routed to: `{source_used}`)")
                
                st.markdown("### Answer")
                st.write(final_state.get("generation", "No generation found."))
                
                with st.expander("View Retrieved Documents"):
                    docs = final_state.get("documents", [])
                    st.write(f"Retrieved {len(docs)} relevant documents.")
                    for i, d in enumerate(docs):
                        st.markdown(f"**Document {i+1}:**")
                        st.write(d.page_content)
                        st.divider()
                        
            except Exception as e:
                st.error(f"An error occurred: {e}")
    else:
        st.warning("Please enter a question.")
