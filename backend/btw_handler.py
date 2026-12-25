import os
from typing import Generator

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from tavily import TavilyClient

from backend.deadlines import openai_options, web_search_session
from backend.guardrails.titles import clean_web_title
from backend.guardrails.untrusted import UNTRUSTED_CONTENT_RULE, wrap
from backend.models import BtwRouteDecision

load_dotenv()

llm = ChatOpenAI(model="gpt-5.4-mini", **openai_options())


def handle_btw(query: str) -> Generator[str, None, None]:
    """Off-topic side channel — never touches the vector store or checkpointer."""
    route_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Decide if answering this question requires a real-time web search (recent events, "
         "current prices, breaking news) or if your general knowledge is sufficient."),
        ("human", "{query}"),
    ])
    decision = (route_prompt | llm.with_structured_output(BtwRouteDecision)).invoke({"query": query})

    variables = {"query": query}
    if decision.needs_web_search:
        client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"], session=web_search_session())
        results = client.search(query, max_results=3)
        # Passed as a template variable, not formatted into the template, so
        # braces in web text cannot break it.
        variables["results"] = "\n\n".join(
            wrap(r["content"], title=clean_web_title(r.get("title")), source=r["url"])
            for r in results["results"]
        )
        variables["rule"] = UNTRUSTED_CONTENT_RULE

        answer_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Answer the question using the web search results below. Be concise, and "
             "list the source URLs you used.\n\n{rule}\n\nResults:\n{results}"),
            ("human", "{query}"),
        ])
    else:
        answer_prompt = ChatPromptTemplate.from_messages([
            ("system", "Answer the question concisely from your general knowledge."),
            ("human", "{query}"),
        ])

    for chunk in (answer_prompt | llm).stream(variables):
        if chunk.content:
            yield chunk.content
