# 📚 Research Paper Assistant Agent

An AI agent that helps researchers explore, query, and understand academic papers. Upload any research PDF and ask questions — the agent searches your documents, fetches related work from ArXiv, and delivers structured, cited answers.

Built with [smolagents](https://github.com/huggingface/smolagents), [LangChain](https://github.com/langchain-ai/langchain), [ChromaDB](https://www.trychroma.com/), and [Gradio](https://www.gradio.app/).

---

## ✨ Features

- **PDF Ingestion** — Upload any research paper and it gets chunked and embedded into a local vector database
- **Semantic Search** — Ask natural language questions and get answers grounded in your uploaded papers
- **ArXiv Integration** — Fetch live related papers from ArXiv by topic or keyword
- **Structured Summarization** — Get structured summaries covering problem, methodology, results, and limitations
- **Multi-step Reasoning** — The agent chains tools intelligently to answer complex questions
- **Persistent Storage** — Ingested papers are stored locally so you don't re-embed on every run

---

## 🏗️ Architecture

```
research_agent/
├── app.py                  # Entry point — wires agent, model, tools, and UI
├── Gradio_UI.py            # Gradio chat interface with PDF upload sidebar
├── prompts.yaml            # Agent system prompt
├── requirements.txt        # Dependencies
└── tools/
    ├── final_answer.py     # Returns final response to user
    ├── ingest.py           # Parses PDFs → chunks → embeds into ChromaDB
    ├── rag_search.py       # Semantic search over ingested papers
    ├── arxiv_search.py     # Live search against ArXiv API
    └── summarize.py        # Structured paper summarization
```

### Agent Flow

```
User Question
      │
      ▼
 Are PDFs uploaded? ──Yes──► ingest_papers()
      │                             │
      ▼                             ▼
search_papers()         ChromaDB vectorstore
      │
      ├──── Need more context? ──► fetch_arxiv()
      │
      ▼
summarize_paper() (optional)
      │
      ▼
 final_answer()
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- A free [Groq API key](https://console.groq.com)

### Installation

```bash
# 1. Clone the repo
git clone https://github.com/your-username/research-agent.git
cd research-agent

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Or set it in your terminal:

```bash
# Windows PowerShell
$env:GROQ_API_KEY="your_key_here"

# Mac/Linux
export GROQ_API_KEY="your_key_here"
```

### Run

```bash
python app.py
```

Open your browser at `http://127.0.0.1:7860`

---

## 💬 Example Queries

| Query | What happens |
|-------|-------------|
| *Upload a PDF, then ask:* "Summarize the main contributions" | Agent ingests → summarizes with structured output |
| "What methodology does this paper use?" | Agent searches paper → returns cited answer |
| "Find recent papers on transformer architectures" | Agent queries ArXiv live → returns paper list |
| "Compare the uploaded paper with recent work on attention" | Agent searches paper + ArXiv → synthesizes comparison |
| "What are the limitations mentioned in the paper?" | Agent retrieves relevant chunks → answers directly |

---

## 🛠️ Tools

| Tool | Description |
|------|-------------|
| `ingest_papers` | Parses PDFs, chunks text, embeds with `all-MiniLM-L6-v2`, stores in ChromaDB |
| `search_papers` | Semantic similarity search over ingested documents |
| `fetch_arxiv` | Live search against the ArXiv API by keyword |
| `summarize_paper` | Generates structured summaries: problem → method → results → limitations |

---

## 🧠 Tech Stack

| Component | Technology |
|-----------|-----------|
| Agent Framework | [smolagents](https://github.com/huggingface/smolagents) |
| LLM | Groq — `llama-3.3-70b-versatile` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Database | ChromaDB (local, persistent) |
| PDF Parsing | LangChain `PyPDFLoader` |
| UI | Gradio |
| ArXiv | Official ArXiv API (no key required) |

---

## 📦 Dependencies

```
smolagents[gradio,litellm]
langchain
langchain-community
langchain-chroma
langchain-huggingface
langchain-text-splitters
sentence-transformers
chromadb
pypdf
python-dotenv
pyyaml
```

---

## 🙏 Acknowledgements

- [HuggingFace smolagents](https://github.com/huggingface/smolagents) for the agent framework
- [Groq](https://groq.com) for the fast LLM inference
- [ArXiv](https://arxiv.org) for the open research paper API