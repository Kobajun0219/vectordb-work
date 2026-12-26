import chromadb

client = chromadb.PersistentClient(path="./chroma_store")
collection = client.get_or_create_collection(name="pdf_knowledge")

print("登録チャンク数:", collection.count())

# 検索テスト（まずはLLMなしで上位チャンクを目視確認）
res = collection.query(
    query_texts=["時間外労働 上限 45時間"],
    n_results=5,
    include=["documents", "metadatas", "distances"],
)

for rank, (doc, meta, dist) in enumerate(
    zip(res["documents"][0], res["metadatas"][0], res["distances"][0]), start=1
):
    print(f"[{rank}] dist={dist:.4f} | {meta.get('source')} p.{meta.get('page')}")
    print(doc[:160].replace("\n", " "), "\n")
