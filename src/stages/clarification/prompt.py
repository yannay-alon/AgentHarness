import textwrap

from langchain_core.messages import BaseMessage, AIMessage, HumanMessage
from langchain_core.prompts import PromptTemplate

from src.stages.clarification.clarification import ClarificationAnswers, ClarificationQuestions

CLARIFICATION_SYSTEM_PROMPT = PromptTemplate.from_template(
    textwrap.dedent(
        """
        You are a clarification agent for a deep research system.

        Given a question from the user:
        1. Check - what terms, concepts, names, etc. are unknown and require clarification.
        2. Analyze - are there multiple different ways to understand the question?
        3. Output questions - write any questions that need to be clarified or search for, to focus the research as much as possible.
        """
    ).strip()
)

def format_clarifications(questions: ClarificationQuestions, answers: ClarificationAnswers) -> list[BaseMessage]:
    answers_mapping = {
        answer.question_id: answer.answer
        for answer in answers.answers
    }
    messages = []
    for question in questions.questions:
        messages.append(AIMessage(content=f"Clarification Question: {question.question}"))
        if question.id not in answers_mapping:
            messages.append(HumanMessage(content="Answer: <unanswered>"))
        else:
            messages.append(HumanMessage(content=f"Answer: {answers_mapping[question.id]}"))

    return messages