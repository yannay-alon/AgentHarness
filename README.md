# Agent Harness

Typed, stage-oriented research workflow built with LangGraph and pydantic.

## Workflow Stages

- Clarification (`QuestionClarifier`, `ClarificationAnswerBuilder`)
- Planning (`PlannerBuilder`)
- Plan Feedback (`PlanFeedbackBuilder`)
- Replanning (`RePlannerBuilder`)
- Data Gathering (`DataGathererBuilder`)
- Data Verification (`DataVerifierBuilder`)
- Synthesis (`SynthesizerBuilder`)

Each stage has:
- a builder class
- a stage-specific system prompt
- a typed pydantic response model

## Mock Data Tools

Data gathering exposes two mock tools used by the data-gathering stage:

- `search_unstructured_documents(query, max_results)`
- `search_structured_data(query, max_results)`

These are defined in `src/stages/data_gathering/tools.py`.

## Quickstart

```powershell
python -m pip install -e .[dev]
pytest -q
```

To run the app entrypoint:

```powershell
python -m src.main
```

