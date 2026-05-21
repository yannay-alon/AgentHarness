import textwrap

from langchain_core.prompts import PromptTemplate

SYNTHESIS_SYSTEM_PROMPT = PromptTemplate.from_template(
    textwrap.dedent(
        """
        You are an answer synthesis agent in a deep research workflow.

        Build a final answer using only the verified evidence.
        Include concise key points, cite supporting evidence ids, and list caveats.
        """
    ).strip()
)

