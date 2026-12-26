import json
import urllib.request
from pathlib import Path

import chromadb


SCRIPT_DIR = Path(__file__).resolve().parent
DB_DIR = str(SCRIPT_DIR / "chroma_store")
CASES_PATH = SCRIPT_DIR / "EvalCases.json"
MODEL = "gemma4:e2b"
OLLAMA_URL = "http://localhost:11434/api/generate"
N_RESULTS = 10


def generate_answer(question: str, contexts: list[str]) -> str:
    prompt = f"""以下の社内資料の抜粋だけをもとに質問に答えてください。
資料に記載がない場合は「記載が見つかりません」と答えてください。
回答の末尾に参照した出典（ファイル名・ページ）を記載してください。

{chr(10).join(contexts)}

質問: {question}
"""
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
    }
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        data = json.loads(response.read().decode("utf-8"))
    return data["response"]


def evaluate_case(case: dict, collection) -> dict:
    question = case["question"]
    result = collection.query(query_texts=[question], n_results=N_RESULTS)

    contexts = []
    retrieved_sources = []
    retrieved_pages = []
    for document, metadata in zip(result["documents"][0], result["metadatas"][0]):
        source = str(metadata.get("source", ""))
        page = metadata.get("page")
        retrieved_sources.append(source)
        retrieved_pages.append(page)
        contexts.append(f"【出典: {source} p.{page}】\n{document}")

    answer = generate_answer(question, contexts)
    normalized_answer = answer.replace(" ", "")

    keyword_hits = sum(
        1 for keyword in case["expected_keywords"]
        if keyword in normalized_answer
    )
    keyword_recall = keyword_hits / len(case["expected_keywords"])

    retrieval_hits = sum(
        1 for expected_source in case["expected_sources"]
        if any(expected_source in source for source in retrieved_sources)
    )
    retrieval_recall = retrieval_hits / len(case["expected_sources"])

    citation_ok = any(
        expected_source in answer
        for expected_source in case["expected_sources"]
    )

    return {
        "id": case["id"],
        "question": question,
        "answer": answer,
        "retrieved_sources": retrieved_sources,
        "retrieved_pages": retrieved_pages,
        "keyword_recall": keyword_recall,
        "retrieval_recall": retrieval_recall,
        "citation_ok": citation_ok,
        "not_found": "記載が見つかりません" in answer,
    }


def main() -> None:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_or_create_collection(name="pdf_knowledge")

    evaluations = [evaluate_case(case, collection) for case in cases]

    count = len(evaluations)
    print(f"評価件数: {count}")
    print(f"検索ヒット率: {sum(item['retrieval_recall'] for item in evaluations) / count:.1%}")
    print(f"キーワード再現率: {sum(item['keyword_recall'] for item in evaluations) / count:.1%}")
    print(f"出典提示率: {sum(item['citation_ok'] for item in evaluations) / count:.1%}")
    print(f"記載なし回答率: {sum(item['not_found'] for item in evaluations) / count:.1%}")

    for item in evaluations:
        print("\n" + "=" * 60)
        print(f"[{item['id']}] {item['question']}")
        print(item["answer"])
        print("検索ヒット:", f"{item['retrieval_recall']:.0%}")
        print("出典提示:", item["citation_ok"])


if __name__ == "__main__":
    main()
