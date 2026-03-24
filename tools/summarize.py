from smolagents.tools import Tool
from tools.rag_search import RAGSearchTool


class SummarizePaperTool(Tool):
    name = "summarize_paper"
    description = (
        "Generates a structured summary of a research paper that has been ingested. "
        "The summary covers: problem, methodology, results, limitations, and key takeaways. "
        "Pass the paper filename or a topic to identify the paper."
    )
    inputs = {
        "paper_name": {
            "type": "string",
            "description": "The filename or title/topic of the paper to summarize.",
        }
    }
    output_type = "string"

    def forward(self, paper_name: str) -> str:
        # Reuse RAG search to pull the most relevant chunks from this paper
        searcher = RAGSearchTool()
        chunks = searcher.forward(query=paper_name, top_k=6)

        if "No relevant content" in chunks or "Search failed" in chunks:
            return (
                f"Could not find '{paper_name}' in the ingested papers. "
                "Please ingest the paper first using the ingest_papers tool."
            )

        summary_prompt = f"""Based on the following excerpts from the paper "{paper_name}", 
provide a structured summary covering:

1. **Problem** — What problem does this paper address?
2. **Methodology** — What approach or methods do the authors use?
3. **Key Results** — What are the main findings?
4. **Limitations** — What limitations do the authors acknowledge?
5. **Takeaway** — What is the single most important contribution?

Paper excerpts:
{chunks}

Structured Summary:"""

        # Return the prompt + chunks so the agent's LLM can generate the summary
        # The CodeAgent will use its model to complete this naturally
        return summary_prompt