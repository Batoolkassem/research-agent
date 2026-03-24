import yaml
import os
from smolagents import CodeAgent
from smolagents import LiteLLMModel
from tools.final_answer import FinalAnswerTool
from tools.ingest import IngestPapersTool
from tools.rag_search import RAGSearchTool
from tools.arxiv_search import ArxivSearchTool
from tools.summarize import SummarizePaperTool
from Gradio_UI import GradioUI

# ── Models ────────────────────────────────────────────────────────────────────
model = LiteLLMModel(
    model_id="groq/llama-3.3-70b-versatile",  # groq/ prefix required for LiteLLM routing
    max_tokens=2048,
    temperature=0.3,
)

# ── Tools ─────────────────────────────────────────────────────────────────────
final_answer   = FinalAnswerTool()
ingest         = IngestPapersTool()
rag_search     = RAGSearchTool()
arxiv_search   = ArxivSearchTool()
summarize      = SummarizePaperTool()

# ── Prompt templates ──────────────────────────────────────────────────────────
with open("prompts.yaml", "r") as f:
    prompt_templates = yaml.safe_load(f)

# ── Agent ─────────────────────────────────────────────────────────────────────
agent = CodeAgent(
    model=model,
    tools=[
        final_answer,
        ingest,
        rag_search,
        arxiv_search,
        summarize,
    ],
    max_steps=8,
    verbosity_level=1,
    planning_interval=None,         # re-plans every 3 steps — keeps it on track
    name="ResearchAssistant",
    description=(
        "An AI agent that helps researchers explore, query, and summarize "
        "academic papers. It can ingest uploaded PDFs, search over them "
        "semantically, fetch related papers from ArXiv, and produce "
        "structured summaries."
    ),
    prompt_templates=prompt_templates,
)

# ── Launch ────────────────────────────────────────────────────────────────────
UPLOAD_FOLDER = "uploaded_papers"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

GradioUI(agent, file_upload_folder=UPLOAD_FOLDER).launch()