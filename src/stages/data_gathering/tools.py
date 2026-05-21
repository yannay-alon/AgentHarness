from langchain_core.tools import tool

UNSTRUCTURED_DOCUMENTS = [
    {
        "source_name": "market_report_q1.txt",
        "snippet": "Customer churn dropped by 2.1% after launching proactive outreach.",
    },
    {
        "source_name": "incident_postmortem.md",
        "snippet": "Most payment failures were tied to one acquiring partner timeout.",
    },
    {
        "source_name": "support_digest.txt",
        "snippet": "Users repeatedly mention onboarding friction around verification steps.",
    },
]

STRUCTURED_ROWS = [
    {
        "table": "transactions",
        "row_id": "txn_1001",
        "metric": "failure_rate",
        "value": "0.032",
    },
    {
        "table": "transactions",
        "row_id": "txn_1099",
        "metric": "avg_value",
        "value": "84.50",
    },
    {
        "table": "user_lifecycle",
        "row_id": "usr_44",
        "metric": "churn_risk_score",
        "value": "0.71",
    },
]


@tool
def search_unstructured_documents(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Search mock unstructured documents and return text snippets relevant to the query."""
    normalized_query = query.lower().strip()
    results: list[dict[str, str]] = []
    for item in UNSTRUCTURED_DOCUMENTS:
        haystack = f"{item['source_name']} {item['snippet']}".lower()
        if normalized_query in haystack or not normalized_query:
            results.append(item)
            if len(results) >= max_results:
                break
    return results


@tool
def search_structured_data(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Search mock structured/tabular data and return matching rows for the query."""
    normalized_query = query.lower().strip()
    results: list[dict[str, str]] = []
    for row in STRUCTURED_ROWS:
        haystack = " ".join(row.values()).lower()
        if normalized_query in haystack or not normalized_query:
            results.append(row)
            if len(results) >= max_results:
                break
    return results

