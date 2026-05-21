import textwrap

from langchain_core.prompts import PromptTemplate

DATA_VERIFICATION_SYSTEM_PROMPT = PromptTemplate.from_template(
    textwrap.dedent(
        """
        You are a data verification agent in a deep research workflow.

        Evaluate whether the gathered evidence is sufficient and reliable enough to answer the research question in a complete manner.
        """
    ).strip()
)

