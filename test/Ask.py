import urllib.request
import json
import chromadb

client = chromadb.PersistentClient(path="./chroma_store")
collection = client.get_or_create_collection(name="pdf_knowledge")

question = "育児休業はいつからとれる？"
res = collection.query(query_texts=[question], n_results=10)

contexts = []
for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
    contexts.append(f"【出典: {meta.get('source')} p.{meta.get('page')}】\n{doc}")

prompt = f"""以下の社内資料の抜粋だけをもとに質問に答えてください。
資料に記載がない場合は「記載が見つかりません」と答えてください。
回答の末尾に参照した出典（ファイル名・ページ）を記載してください。

{chr(10).join(contexts)}

質問: {question}
"""

payload = {
    "model": "gemma4:e2b",  # 環境に合わせて変更
    "prompt": prompt,
    "stream": False,
}

req = urllib.request.Request(
    "http://localhost:11434/api/generate",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=300) as resp:
    data = json.loads(resp.read().decode("utf-8"))
    print(data["response"])
