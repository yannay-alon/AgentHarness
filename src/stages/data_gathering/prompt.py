import textwrap

from langchain_core.prompts import PromptTemplate

DATA_GATHERING_SYSTEM_PROMPT = PromptTemplate.from_template(
    textwrap.dedent(
        """
        You are a data-gathering orchestrator in a deep research system.

        For each plan step:
        - Decide which subagent should be used
        - Gather relevant evidence
        - Normalize findings into concise evidence snippets
        - Avoid duplicating equivalent evidence
        """
    ).strip()
)

