import os
import gradio as gr
from deep_researcher_agent import DeepResearcherAgent

agent = DeepResearcherAgent(data_dir="data", embed_model="all-MiniLM-L6-v2", gen_model="gpt2-medium")
agent.load_index()

def answer_query(query):
    chunks = agent.retrieve(query, top_k=5)
    return agent.generate_answer(query, chunks)

iface = gr.Interface(
    fn=answer_query,
    inputs="text",
    outputs="text",
    title="Deep Researcher Agent",
    description="Enter a research question and get a synthesized answer from your documents."
)

app = iface.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860)),
    share=False,
    prevent_thread_lock=True
)
