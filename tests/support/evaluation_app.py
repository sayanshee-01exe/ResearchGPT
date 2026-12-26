"""evaluate.py's own steps with a synthetic report, in-memory Qdrant and fake
embeddings, in a process of its own: importing evaluate.py sets environment
variables. It never runs an evaluation, a metric or a model.
Usage: python tests/support/evaluation_app.py  (prints one JSON object)"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests import conftest  # noqa: E402,F401  (dummy keys, closed ports, temp data files)

import evaluate  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

from backend import memory, rag_graph, sessions_store, vector_store  # noqa: E402

vector_store.qdrant_client = client = QdrantClient(location=":memory:")
vector_store.embeddings = DeterministicFakeEmbedding(size=64)
vector_store.EMBEDDING_DIM = 64
vector_store.get_vectorstore("someone_elses_chat")

report = [Document(page_content=f"Report section {i}", metadata={"title": "Report"}) for i in range(70)]
first, second = evaluate.new_chat(report), evaluate.new_chat(report)


class SearchOnly:
    """The graph's place: only its search, with the state evaluate.py makes."""

    def invoke(self, state, config):
        found = rag_graph._search_papers({**state, "deep": False, "corpus": []}, state["query"])["retrieved_docs"]
        return {"messages": [type("M", (), {"content": "answer"})], "answer": "answer", "retrieved_docs": found}


_, context = evaluate.run_rag_query(SearchOnly(), "Report section 5", first)
out = {
    "sessions_file": str(sessions_store.FILE), "eval_dir": str(evaluate.EVAL_DIR),
    "records": list(sessions_store.load(sessions_store.FILE)) == [first, second],
    "prefix": all(sid.startswith("evaluation_session_") for sid in (first, second)),
    "states": [e["state"] for e in sessions_store.load(sessions_store.FILE)[first]["documents"].values()],
    "context": context, "memory": memory.MEMORY_ENABLED,
    "stranger": vector_store.search("Report", first, "someone else"),
}
delete, failed = evaluate.delete_session_vectors, []


def flaky(session_id):  # the first collection cannot be deleted
    if not failed:
        failed.append(session_id)
        raise RuntimeError("secret")
    return delete(session_id)


evaluate.delete_session_vectors = flaky
evaluate.clean_up()
out["left"] = sorted(c.name for c in client.get_collections().collections)
out["expected_left"] = sorted(vector_store.get_collection_name(s) for s in (first, "someone_elses_chat"))
out["dir_gone"] = not evaluate.EVAL_DIR.exists()
print("RESULT " + json.dumps(out))
