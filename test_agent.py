from agent import app as agent_app

if __name__ == "__main__":
    inputs = {"question": "What are the latest advancements in Retrieval-Augmented Generation (RAG) for Large Language Models?"}
    try:
        for output in agent_app.stream(inputs):
            print(output)
    except Exception as e:
        import traceback
        traceback.print_exc()
