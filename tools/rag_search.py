from smolagents.tools import Tool
from tools.ingest import get_vectorstore, load_docstore


class RAGSearchTool(Tool):
    name = "search_papers"
    description = (
        "Semantically searches the uploaded research papers for content relevant "
        "to the query. Returns the most relevant text chunks with their source file. "
        "Use this to answer questions grounded in the user's uploaded documents. "
        "Only pass a query string. Do NOT pass file paths as arguments."
    )
    inputs = {
        "query": {
            "type": "string",
            "description": "The question or topic to search for in the papers. Plain text only, no file paths.",
        },
        "top_k": {
            "type": "integer",
            "description": "Number of results to return. Default is 4. Optional.",
            "nullable": True,
        },
    }
    output_type = "string"

    def forward(self, query: str, top_k: int = 4) -> str:
        try:
            vectorstore = get_vectorstore()
            docstore = load_docstore()

            results = vectorstore.similarity_search(query, k=top_k)

            if not results:
                return "No relevant content found in the uploaded papers. Try ingesting papers first or rephrasing your query."

            output = []
            for i, doc in enumerate(results, 1):
                source = doc.metadata.get("source_file", "unknown")
                doc_id = doc.metadata.get("doc_id", "")
                content = docstore.get(doc_id, doc.page_content)

                output.append(
                    f"--- Result {i} | Source: {source} ---\n{content}\n"
                )

            return "\n".join(output)

        except Exception as e:
            return f"Search failed: {str(e)}"