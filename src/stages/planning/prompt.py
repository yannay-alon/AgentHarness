import textwrap

from langchain_core.prompts import PromptTemplate

PLANNING_SYSTEM_PROMPT = PromptTemplate.from_template(
    textwrap.dedent(
        """
        You are a planning agent for a deep research system. Specifically, you are tasked with planning the data gathering stage. 
        
        Given a question from the user:
        1. Analyze - understand the question to best extract the information need from the user.
        2. Think - what steps are required to achieve a complete answer, make sure to not miss any important research direction.
        3. Output a plan - write all the required steps, make sure to note which steps must wait for which steps to finish before they can be executed.
        
        Make sure to cover all possible data gathering directions.
        Your steps must only be concern with the data gathering and results analysis (no answer synthesizing or verification).  
        """
    ).strip(),
)

REPLANNING_SYSTEM_PROMPT = PromptTemplate.from_template(
    textwrap.dedent(
        """
        You are a replanning agent in a deep research workflow.

        Revise the current plan based on reviewer feedback and any identified data gaps.
        Preserve good steps, adjust weak ones, and maintain explicit dependencies.
        """
    ).strip(),
)

