from fastapi import FastAPI
from pydantic import BaseModel
from agent import app as agent_app

app = FastAPI(title="Agentic Research Assistant API")

class QueryRequest(BaseModel):
    question: str

@app.post("/api/research")
async def research(request: QueryRequest):
    """Webhook endpoint for n8n to call."""
    inputs = {"question": request.question}
    # Run the graph and get the final state
    final_state = agent_app.invoke(inputs)
    return {
        "question": request.question,
        "answer": final_state.get("generation", ""),
        "source_used": final_state.get("source", "unknown"),
        "documents_retrieved": len(final_state.get("documents", []))
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
