import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from smolagents.tools import Tool


class ArxivSearchTool(Tool):
    name = "fetch_arxiv"
    description = (
        "Searches ArXiv for research papers matching a topic or keyword. "
        "Returns titles, authors, abstracts, and links. "
        "Use this to find related or recent papers beyond what the user uploaded."
    )
    inputs = {
        "query": {
            "type": "string",
            "description": "The topic or keywords to search on ArXiv.",
        },
        "max_results": {
            "type": "integer",
            "description": "Maximum number of papers to return. Default is 5.",
            "nullable": True,
        },
    }
    output_type = "string"

    ARXIV_API = "http://export.arxiv.org/api/query?"
    NS = "{http://www.w3.org/2005/Atom}"

    def forward(self, query: str, max_results: int = 5) -> str:
        try:
            params = urllib.parse.urlencode({
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": max_results,
                "sortBy": "relevance",
                "sortOrder": "descending",
            })

            url = self.ARXIV_API + params
            with urllib.request.urlopen(url, timeout=10) as response:
                xml_data = response.read().decode("utf-8")

            root = ET.fromstring(xml_data)
            entries = root.findall(f"{self.NS}entry")

            if not entries:
                return f"No ArXiv papers found for query: '{query}'"

            results = []
            for i, entry in enumerate(entries, 1):
                title = entry.find(f"{self.NS}title").text.strip().replace("\n", " ")
                summary = entry.find(f"{self.NS}summary").text.strip().replace("\n", " ")
                link = entry.find(f"{self.NS}id").text.strip()
                authors = [
                    a.find(f"{self.NS}name").text
                    for a in entry.findall(f"{self.NS}author")
                ]
                published = entry.find(f"{self.NS}published").text[:10]  # YYYY-MM-DD

                results.append(
                    f"[{i}] {title}\n"
                    f"    Authors: {', '.join(authors[:3])}{'...' if len(authors) > 3 else ''}\n"
                    f"    Published: {published}\n"
                    f"    Link: {link}\n"
                    f"    Abstract: {summary[:300]}...\n"
                )

            return "\n".join(results)

        except Exception as e:
            return f"ArXiv search failed: {str(e)}"