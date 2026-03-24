from typing import Any
from smolagents.tools import Tool


class FinalAnswerTool(Tool):
    name = "final_answer"
    description = "Provides the final answer to the user's question."
    inputs = {
        "answer": {
            "type": "any",
            "description": "The final answer to return to the user.",
        }
    }
    output_type = "any"

    def forward(self, answer: Any) -> Any:
        return answer