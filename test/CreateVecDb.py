import re

import pymupdf
import chromadb
from pathlib import Path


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


def split_text(text: str, chunk_size: int = 900, overlap: int = 180) -> list[str]:
    """条文・段落を優先し、長い条文だけ文字数で分割する"""
    text = text.strip()
    if not text:
        return []

    article_pattern = r"(?=^第[0-9０-９]+[　 \t]*条(?:の[0-9０-９]+)?(?:[　 \t]*[^\n]*)?)"
    article_parts = re.split(article_pattern, text, flags=re.MULTILINE)

    chunks = []
    for part in article_parts:
        part = part.strip()
        if not part:
            continue

        if len(part) <= chunk_size:
            chunks.append(part)
            continue

        paragraphs = [block.strip() for block in re.split(r"\n\s*\n", part) if block.strip()]
        current = ""

        for paragraph in paragraphs:
            candidate = f"{current}\n\n{paragraph}".strip()
            if len(candidate) <= chunk_size:
                current = candidate
                continue

            if current:
                chunks.append(current)

            if len(paragraph) <= chunk_size:
                current = paragraph
            else:
                step = max(1, chunk_size - overlap)
                start = 0
                while start < len(paragraph):
                    end = min(start + chunk_size, len(paragraph))
                    chunks.append(paragraph[start:end].strip())
                    if end >= len(paragraph):
                        break
                    start += step
                current = ""

        if current:
            chunks.append(current)

    unique_chunks = []
    for chunk in chunks:
        if chunk and (not unique_chunks or chunk != unique_chunks[-1]):
            unique_chunks.append(chunk)
    return unique_chunks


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
        chunks = split_text(p["text"])
        for idx, chunk in enumerate(chunks):
            chunk_id = f"{doc_id}_p{p['page']:03d}_c{idx:03d}"
            article_match = re.search(r"第[0-9０-９]+[　 \t]*条(?:の[0-9０-９]+)?", chunk)
            ids.append(chunk_id)
            documents.append(chunk)
            metadatas.append({
                "doc_id": doc_id,
                "source": pdf_path,
                "page": p["page"],
                "article": article_match.group(0) if article_match else None,
            })

    if ids:
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    return len(ids)


def remove_deleted_pdfs(db_dir: str, valid_doc_ids: set[str]) -> int:
    """inputフォルダに存在しないdoc_idのチャンクを削除する"""
    client = chromadb.PersistentClient(path=db_dir)
    collection = client.get_or_create_collection(name="pdf_knowledge")
    stored = collection.get(include=["metadatas"])

    stored_doc_ids = {
        metadata.get("doc_id")
        for metadata in stored["metadatas"]
        if metadata and metadata.get("doc_id")
    }

    deleted_doc_ids = stored_doc_ids - valid_doc_ids
    for doc_id in sorted(deleted_doc_ids):
        collection.delete(where={"doc_id": doc_id})

    return len(deleted_doc_ids)


if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    pdf_files = sorted((script_dir / "input").glob("*.pdf"))
    db_dir = str(script_dir / "chroma_store")

    valid_doc_ids = {pdf_file.stem for pdf_file in pdf_files}
    removed_file_count = remove_deleted_pdfs(db_dir, valid_doc_ids)
    if removed_file_count:
        print(f"削除済みPDFをDBから削除: {removed_file_count}ファイル")

    if not pdf_files:
        print("PDFファイルが見つかりません")
    else:
        total_count = 0
        for pdf_file in pdf_files:
            doc_id = pdf_file.stem
            count = index_pdf_to_chroma(str(pdf_file), doc_id, db_dir=db_dir)
            total_count += count
            print(f"登録チャンク数: {doc_id}: {count}")
        print(f"合計登録チャンク数: {total_count}")

        client = chromadb.PersistentClient(path=db_dir)
        collection = client.get_or_create_collection(name="pdf_knowledge")
        res = collection.query(query_texts=["申請手順を教えてください"], n_results=3)

        for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
            print(f"[{meta['source']} p.{meta['page']}] {doc[:80]}...")
