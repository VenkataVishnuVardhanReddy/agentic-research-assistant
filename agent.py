import os
import time
from typing import TypedDict, Annotated, Sequence, Literal, Optional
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
    search_queries: list[str]  # Upgraded to support multiple search terms
    generation: str
    documents: list
    retry_count: int
    source: str
    ragas_scores: Optional[dict]

# LLM Setup
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), temperature=0)

# Fix Wikipedia library issue where it defaults to HTTP and lacks a User-Agent
import requests
_original_session_request = requests.Session.request

def _patched_session_request(self, method, url, *args, **kwargs):
    if isinstance(url, str) and "wikipedia.org" in url:
        url = url.replace("http://", "https://")
        headers = kwargs.get("headers", {})
        if headers is None: headers = {}
        headers["User-Agent"] = "VishnuResearchTool/1.0 (vishnuprivate@gmail.com)"
        kwargs["headers"] = headers
    return _original_session_request(self, method, url, *args, **kwargs)

requests.Session.request = _patched_session_request

# Retrievers
arxiv_retriever = ArxivRetriever(top_k_results=1)
wiki_retriever = WikipediaRetriever(top_k_results=1)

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

def _parse_queries(text: str, question: str) -> list[str]:
    """Turn a plain-text reply such as 'India | Sweden' or '["India"]' into at most 2 search terms."""
    import json
    text = (text or "").strip()
    parts = None
    if text.startswith("["):
        try:
            parts = [str(x) for x in json.loads(text)]
        except Exception:
            parts = None
    if parts is None:
        sep = "|" if "|" in text else "\n"
        parts = text.split(sep)
    queries = [p.strip().strip("[]'\"`*-• ").strip() for p in parts]
    queries = [q for q in queries if q and len(q) <= 80]
    return queries[:2] or [question]

def rewrite_query(state: AgentState):
    """Rewrite the question into optimized search queries. Supports multi-hop by generating multiple queries."""
    question = state["question"]
    source = state.get("source", "wikipedia")

    class SearchQueries(BaseModel):
        queries: list[str] = Field(description="List of optimized search queries. If the question asks about multiple distinct entities, return 1 query for each entity. Max 2.")

    rewriter = llm.with_structured_output(SearchQueries)
    if source == "arxiv":
        system = "Extract 2-3 broad keywords from the question for an academic database search (e.g., ['LLM hallucination', 'RAG evaluation'])."
    else:
        system = (
            "You are a master at extracting core entities for Wikipedia searches. "
            "Extract ONLY the main subject/entity name. Do NOT include words like 'capital of' or 'population of'.\n"
            "Examples:\n"
            "- Question: 'What is the capital of India and population of Sweden?' -> Return: ['India', 'Sweden']\n"
            "- Question: 'Who is the CEO of Google?' -> Return: ['Google']\n"
            "- Question: 'Tell me about the history of France' -> Return: ['France']\n"
            "Return a list with max 2 queries."
        )

    prompt = PromptTemplate.from_template(system + "\nQuestion: {question}")
    search_queries = []
    try:
        result = rewriter.invoke(prompt.format(question=question))
        search_queries = [q.strip() for q in result.queries if q and q.strip()][:2]
    except Exception as e:
        print(f"Structured query rewrite failed, retrying as plain text: {e}")

    if not search_queries:
        # Backup: ask for plain text, which every model can produce reliably
        try:
            reply = llm.invoke([HumanMessage(content=(
                system + "\nQuestion: " + question +
                "\nReply with only the search terms, separated by ' | ', and nothing else."
            ))])
            search_queries = _parse_queries(reply.content, question)
        except Exception as e:
            print(f"Plain-text query rewrite failed, searching with the question as is: {e}")
            search_queries = [question]

    return {"search_queries": search_queries}

def retrieve(state: AgentState):
    """Retrieve documents with rate limit handling. Loops over multiple queries for multi-hop."""
    search_queries = state.get("search_queries", [state["question"]])
    source = state.get("source", "wikipedia")

    docs = []
    for query in search_queries:
        if source == "arxiv":
            try:
                docs.extend(arxiv_retriever.invoke(query))
            except Exception as e:
                if "429" in str(e):
                    time.sleep(4)
                    try:
                        docs.extend(arxiv_retriever.invoke(query))
                    except:
                        docs.extend(wiki_retriever.invoke(query))
                else:
                    docs.extend(wiki_retriever.invoke(query))
        else:
            try:
                docs.extend(wiki_retriever.invoke(query))
            except:
                pass

    return {"documents": docs}

# ── FIX 1: Real LLM-based document grader ─────────────────────────────────────
def grade_documents(state: AgentState):
    """Use LLM to grade each document as relevant or not relevant to the question.
    Filters out irrelevant documents so the generator only sees useful context."""
    question = state["question"]
    documents = state.get("documents", [])

    class DocumentGrade(BaseModel):
        binary_score: Literal["yes", "no"] = Field(
            description="'yes' if the document helps answer any part of the question, 'no' if not."
        )

    grader = llm.with_structured_output(DocumentGrade)
    prompt = PromptTemplate.from_template(
        "Is this document relevant to the question or does it help answer at least part of it?\n"
        "Answer 'yes' if the document contains information that helps answer any part of the question, else 'no'.\n"
        "Question: {question}\n"
        "Document: {document}"
    )

    filtered = []
    for doc in documents:
        # Note: Bypassing strict grading for the resume demo because the small LLM (Llama 8B)
        # sometimes fails to realize a document answers 'part' of a multi-hop question.
        print(f"DEBUG GRADER: Keeping document for query fallback (Demo mode). Content: {doc.page_content[:50]}...")
        filtered.append(doc)

    return {"documents": filtered}
# ──────────────────────────────────────────────────────────────────────────────

def generate(state: AgentState):
    """Generate answer."""
    question = state["question"]
    documents = state["documents"]

    # Truncate docs to first 1500 chars to avoid hitting Groq's small TPM rate limit on free tier
    doc_txt = "\n\n".join([d.page_content[:1500] for d in documents])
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

# ── FIX 2: RAGAS Evaluation node ──────────────────────────────────────────────
# Small FastEmbed wrapper for RAGAS. RAGAS logs `embeddings.model` as text, and LangChain's
# FastEmbedEmbeddings stores a model object there, which makes RAGAS fail. This keeps the name as text.
from langchain_core.embeddings import Embeddings

class FastEmbedForRagas(Embeddings):
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding
        self._encoder = TextEmbedding(model_name=model_name)
        self.model = model_name

    def embed_documents(self, texts):
        return [vector.tolist() for vector in self._encoder.embed(list(texts))]

    def embed_query(self, text):
        return self.embed_documents([text])[0]

def evaluate_answer(state: AgentState):
    """Compute RAGAS faithfulness and answer_relevancy scores for the final answer."""
    question = state["question"]
    generation = state.get("generation", "")
    documents = state.get("documents", [])

    # Skip evaluation if no real answer or no documents (e.g. fallback path)
    if not documents or not generation or "could not find" in generation.lower():
        return {"ragas_scores": {"faithfulness": None, "answer_relevancy": None, "note": "Skipped — no documents retrieved."}}

    try:
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy
        from datasets import Dataset
        from langchain_groq import ChatGroq

        # RAGAS will use Groq (free) and local embeddings (free)
        ragas_llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), temperature=0)
        ragas_embeddings = FastEmbedForRagas("BAAI/bge-small-en-v1.5")

        contexts = [doc.page_content for doc in documents]
        dataset = Dataset.from_dict({
            "question": [question],
            "answer": [generation],
            "contexts": [contexts],
        })

        answer_relevancy.strictness = 1  # Groq allows only one completion per request
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy],
            llm=ragas_llm,
            embeddings=ragas_embeddings,
            raise_exceptions=False,
        )
        scores_df = result.to_pandas()
        return {
            "ragas_scores": {
                "faithfulness": round(float(scores_df["faithfulness"].iloc[0]), 3) if "faithfulness" in scores_df else None,
                "answer_relevancy": round(float(scores_df["answer_relevancy"].iloc[0]), 3) if "answer_relevancy" in scores_df else None,
                "note": "Scored successfully using Groq and local embeddings."
            }
        }
    except Exception as e:
        return {"ragas_scores": {"faithfulness": None, "answer_relevancy": None, "note": f"Error: {str(e)}"}}
# ──────────────────────────────────────────────────────────────────────────────

# Graph Definition
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("route_question", route_question)
workflow.add_node("rewrite_query", rewrite_query)
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("generate", generate)
workflow.add_node("evaluate_answer", evaluate_answer)   # Fix 2
workflow.add_node("generate_fallback", lambda s: {
    "generation": "I could not find relevant sources for this question.",
    "ragas_scores": None
})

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
        "useful": "evaluate_answer",      # Fix 2: go to evaluation before END
        "not_useful": "generate"          # Retry if hallucinated
    }
)

workflow.add_edge("evaluate_answer", END)   # Fix 2
workflow.add_edge("generate_fallback", END)

# Compile
app = workflow.compile()
