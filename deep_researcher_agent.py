import os
import argparse
from tqdm import tqdm
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import numpy as np

class DeepResearcherAgent:
    def __init__(self, data_dir, embed_model="all-MiniLM-L6-v2", gen_model="distilgpt2"):
        self.data_dir = data_dir
        self.embed_model_name = embed_model
        self.gen_model_name = gen_model
        self.embedder = None
        self.index = None
        self.doc_chunks = []
        self.generator = None

    # -------------------------------
    # Ingest plain text files
    # -------------------------------
    def ingest(self):
        files = [os.path.join(self.data_dir, f) for f in os.listdir(self.data_dir) if f.endswith(".txt")]
        chunks = []
        for file in tqdm(files, desc="Ingesting files"):
            with open(file, "r", encoding="utf-8") as f:
                text = f.read()
            # Split text into small chunks (approx 200 words)
            words = text.split()
            for i in range(0, len(words), 200):
                chunk = " ".join(words[i:i+200])
                chunks.append({"text": chunk, "source": os.path.basename(file)})
        self.doc_chunks = chunks
        print(f"Ingested {len(chunks)} chunks ({len(files)} files)")

    # -------------------------------
    # Build FAISS index
    # -------------------------------
    def build_index(self):
        if not self.embedder:
            self.embedder = SentenceTransformer(self.embed_model_name)

        embeddings = [self.embedder.encode(c["text"]) for c in tqdm(self.doc_chunks, desc="Embedding chunks")]
        dim = len(embeddings[0])
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(np.array(embeddings).astype("float32"))
        # Save index and chunks
        faiss.write_index(self.index, os.path.join(self.data_dir, "faiss.index"))
        with open(os.path.join(self.data_dir, "chunks.pkl"), "wb") as f:
            pickle.dump(self.doc_chunks, f)
        print("FAISS index built successfully")

    # -------------------------------
    # Load index
    # -------------------------------
    def load_index(self):
        self.index = faiss.read_index(os.path.join(self.data_dir, "faiss.index"))
        with open(os.path.join(self.data_dir, "chunks.pkl"), "rb") as f:
            self.doc_chunks = pickle.load(f)
        if not self.embedder:
            self.embedder = SentenceTransformer(self.embed_model_name)

    # -------------------------------
    # Retrieve top-k chunks
    # -------------------------------
    def retrieve(self, query, top_k=5):
        q_vec = self.embedder.encode(query).astype("float32")
        D, I = self.index.search(np.array([q_vec]), top_k)
        retrieved = [self.doc_chunks[i] for i in I[0]]
        print("Retrieved chunks:")
        for r in retrieved:
            print("-", r["text"][:100].replace("\n"," "), "...")
        return retrieved

    # -------------------------------
    # Generate answer using chunks
    # -------------------------------
    def generate_answer(self, query, chunks):
        if not self.generator:
            tokenizer = AutoTokenizer.from_pretrained(self.gen_model_name)
            model = AutoModelForCausalLM.from_pretrained(self.gen_model_name)
            self.generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

        context = "\n\n".join([c["text"] + f" (Source: {c['source']})" for c in chunks])
        prompt = f"Answer the following query using the evidence below. Cite sources. If evidence conflicts, mention differing viewpoints.\n\nQuery: {query}\n\nEvidence:\n{context}\n\nAnswer:"
        output = self.generator(prompt, max_length=400, do_sample=True)[0]["generated_text"]
        answer = output.split("Answer:")[-1].strip()
        return answer

    # -------------------------------
    # Export to Markdown
    # -------------------------------
    def export_md(self, query, answer, chunks):
        md_file = os.path.join(self.data_dir, "report.md")
        with open(md_file, "w", encoding="utf-8") as f:
            f.write(f"# Research Report\n\n**Query:** {query}\n\n## Evidence by chunk\n")
            for c in chunks:
                f.write(f"- {c['text'][:300]}... (Source: {c['source']})\n")
            f.write(f"\n## Final Answer\n\n{answer}\n")
        print("Wrote Markdown to report.md")

    # -------------------------------
    # Export to PDF
    # -------------------------------
    def export_pdf(self, query, answer, chunks):
        pdf_file = os.path.join(self.data_dir, "report.pdf")
        c = canvas.Canvas(pdf_file, pagesize=letter)
        width, height = letter
        y = height - 50
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, y, "Research Report")
        y -= 30
        c.setFont("Helvetica", 12)
        c.drawString(50, y, f"Query: {query}")
        y -= 30
        c.drawString(50, y, "Evidence by chunk:")
        y -= 20
        for chunk in chunks:
            text = chunk["text"][:200].replace("\n"," ") + f" (Source: {chunk['source']})"
            c.drawString(60, y, text)
            y -= 20
            if y < 50:
                c.showPage()
                y = height - 50
        y -= 20
        c.setFont("Helvetica-Bold", 12)
        c.drawString(50, y, "Final Answer:")
        y -= 20
        c.setFont("Helvetica", 12)
        for line in answer.split("\n"):
            c.drawString(60, y, line)
            y -= 20
            if y < 50:
                c.showPage()
                y = height - 50
        c.save()
        print("Wrote PDF to report.pdf")

# -------------------------------
# Main
# -------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deep Researcher Agent")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--ingest", action="store_true")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--query", type=str, default=None)
    parser.add_argument("--embed_model", type=str, default="all-MiniLM-L6-v2")
    parser.add_argument("--gen_model", type=str, default="distilgpt2")
    args = parser.parse_args()

    agent = DeepResearcherAgent(args.data_dir, embed_model=args.embed_model, gen_model=args.gen_model)

    if args.ingest:
        agent.ingest()
    if args.build:
        agent.build_index()
    if args.query:
        agent.load_index()
        chunks = agent.retrieve(args.query)
        answer = agent.generate_answer(args.query, chunks)
        agent.export_md(args.query, answer, chunks)
        agent.export_pdf(args.query, answer, chunks)
        print("\n--- FINAL ANSWER ---\n")
        print(answer)
