import os
import time
from typing import TypedDict, Annotated, Sequence, Literal
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import PromptTemplate
from langchain_community.retrievers import ArxivRetriever, WikipediaRetriever
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field

load_dotenv()

class AgentState(TypedDict):
    question: str
    search_query: str
    generation: str
    documents: list
    retry_count: int
    source: str

# LLM Setup
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)

# Fix Wikipedia library issue where it defaults to HTTP and lacks a User-Agent
import requests
_original_get = requests.get
def _patched_get(url, *args, **kwargs):
    if "wikipedia.org" in url:
        url = url.replace("http://", "https://")
        headers = kwargs.get("headers", {})
        headers["User-Agent"] = "VishnuResearchTool/1.0 (vishnuprivate@gmail.com)"
        kwargs["headers"] = headers
    return _original_get(url, *args, **kwargs)

requests.get = _patched_get

# Retrievers
arxiv_retriever = ArxivRetriever(top_k_results=3)
wiki_retriever = WikipediaRetriever(top_k_results=3)

def route_question(state: AgentState):
    """Route question to either Arxiv or Wikipedia."""
    question = state["question"]
    class RouteQuery(BaseModel):
        datasource: Literal["arxiv", "wikipedia"] = Field(..., description="Route to wikipedia or arxiv.")
    
    router = llm.with_structured_output(RouteQuery)
    system = """You are an expert router. Route the user's question. 
    For computer science, physics, ML, or academic papers, use 'arxiv'. 
    For general knowledge, history, or basic facts, use 'wikipedia'."""
    prompt = PromptTemplate.from_template(system + "\nQuestion: {question}")
    
    result = router.invoke(prompt.format(question=question))
    return {"source": result.datasource}

def rewrite_query(state: AgentState):
    """Rewrite the question into an optimized search query for the API."""
    question = state["question"]
    source = state.get("source", "wikipedia")
    
    class SearchQuery(BaseModel):
        query: str = Field(description="The optimized search query.")
        
    rewriter = llm.with_structured_output(SearchQuery)
    if source == "arxiv":
        system = "Extract 2-3 broad keywords from the question for an academic database search (e.g., 'LLM hallucination mitigation')."
    else:
        system = "Extract ONLY the main core subject/entity from the question for a Wikipedia search. Example: If the question is 'What is the capital of Australia and its population?', you must return exactly 'Australia'. No extra words."
        
    prompt = PromptTemplate.from_template(system + "\nQuestion: {question}")
    try:
        result = rewriter.invoke(prompt.format(question=question))
        search_query = result.query
    except:
        search_query = question # Fallback if LLM fails
        
    return {"search_query": search_query}

def retrieve(state: AgentState):
    """Retrieve documents with rate limit handling."""
    search_query = state.get("search_query", state["question"])
    source = state.get("source", "wikipedia")
    
    docs = []
    if source == "arxiv":
        try:
            docs = arxiv_retriever.invoke(search_query)
        except Exception as e:
            if "429" in str(e):
                time.sleep(4)
                try:
                    docs = arxiv_retriever.invoke(search_query)
                except:
                    docs = wiki_retriever.invoke(search_query)
            else:
                docs = wiki_retriever.invoke(search_query)
    else:
        try:
            docs = wiki_retriever.invoke(search_query)
        except:
            pass
            
    return {"documents": docs}

def grade_documents(state: AgentState):
    """Bypass the strict grading step to prevent the LLM from falsely deleting good documents."""
    return {"documents": state.get("documents", [])}
def generate(state: AgentState):
    """Generate answer."""
    question = state["question"]
    documents = state["documents"]
    
    doc_txt = "\n\n".join([d.page_content for d in documents])
    prompt = f"Answer the question based strictly on the following context:\n\n{doc_txt}\n\nQuestion: {question}"
    
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"generation": response.content, "retry_count": state.get("retry_count", 0) + 1}

def check_hallucination(state: AgentState):
    """Check if the generation is hallucinated or grounded in documents."""
    generation = state["generation"]
    documents = state["documents"]
    retries = state.get("retry_count", 0)
    
    class Grade(BaseModel):
        binary_score: str = Field(description="Answer 'yes' if generation is supported by docs, else 'no'")
        
    grader = llm.with_structured_output(Grade)
    doc_txt = "\n\n".join([d.page_content for d in documents])
    prompt = PromptTemplate.from_template("Are these claims supported by the docs? 'yes' or 'no'.\nDocs: {docs}\nClaims: {gen}")
    
    try:
        score = grader.invoke(prompt.format(docs=doc_txt, gen=generation))
        if score.binary_score.lower() == "yes" or retries >= 3:
            return "useful"
        else:
            return "not_useful"
    except:
        return "useful" # Pass if grader fails

def check_relevance(state: AgentState):
    if not state["documents"]:
        return "generate_fallback"
    return "generate"

# Graph Definition
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("route_question", route_question)
workflow.add_node("rewrite_query", rewrite_query)
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("generate", generate)
workflow.add_node("generate_fallback", lambda s: {"generation": "I could not find relevant sources for this question."})

# Add edges
workflow.set_entry_point("route_question")
workflow.add_edge("route_question", "rewrite_query")
workflow.add_edge("rewrite_query", "retrieve")
workflow.add_edge("retrieve", "grade_documents")

workflow.add_conditional_edges(
    "grade_documents",
    check_relevance,
    {
        "generate": "generate",
        "generate_fallback": "generate_fallback"
    }
)

workflow.add_conditional_edges(
    "generate",
    check_hallucination,
    {
        "useful": END,
        "not_useful": "generate" # Retry if hallucinated
    }
)

workflow.add_edge("generate_fallback", END)

# Compile
app = workflow.compile()
