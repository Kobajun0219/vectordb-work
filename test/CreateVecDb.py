import pymupdf
import chromadb


def extract_pages(pdf_path: str) -> list[dict]:
    """PDFからページ単位でテキストを抽出する"""
    doc = pymupdf.open(pdf_path)
    pages = []
    for page_index in range(len(doc)):
        text = doc[page_index].get_text("text").strip()
        if text:
            pages.append({
                "page": page_index + 1,
                "text": text,
            })
    doc.close()
    return pages


def split_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """文字数ベース（オーバーラップあり）でテキストを分割する"""
    chunks = []
    start = 0
    text_len = len(text)
    step = max(1, chunk_size - overlap)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_len:
            break
        start += step
    return chunks


def index_pdf_to_chroma(pdf_path: str, doc_id: str, db_dir: str = "./chroma_store"):
    """PDFをチャンク化してChromaに保存する"""
    client = chromadb.PersistentClient(path=db_dir)
    collection = client.get_or_create_collection(name="pdf_knowledge")

    # 再投入時に古いチャンクが残らないよう、同じdoc_idの既存データを削除
    collection.delete(where={"doc_id": doc_id})

    pages = extract_pages(pdf_path)
    ids = []
    documents = []
    metadatas = []

    for p in pages:
        chunks = split_text(p["text"], chunk_size=400, overlap=80)
        for idx, chunk in enumerate(chunks):
            chunk_id = f"{doc_id}_p{p['page']:03d}_c{idx:03d}"
            ids.append(chunk_id)
            documents.append(chunk)
            metadatas.append({
                "doc_id": doc_id,
                "source": pdf_path,
                "page": p["page"],
            })

    if ids:
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    return len(ids)


if __name__ == "__main__":
    count = index_pdf_to_chroma("./input/就業規則.pdf", doc_id="sample_001")
    print(f"登録チャンク数: {count}")

    client = chromadb.PersistentClient(path="./chroma_store")
    collection = client.get_or_create_collection(name="pdf_knowledge")
    res = collection.query(query_texts=["申請手順を教えてください"], n_results=3)

    for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
        print(f"[{meta['source']} p.{meta['page']}] {doc[:80]}...")
