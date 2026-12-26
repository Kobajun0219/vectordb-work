from pathlib import Path

import chromadb
import streamlit as st


SCRIPT_DIR = Path(__file__).resolve().parent
DB_DIR = str(SCRIPT_DIR / "chroma_store")
COLLECTION_NAME = "pdf_knowledge"


@st.cache_resource
def get_collection():
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_or_create_collection(name=COLLECTION_NAME)


collection = get_collection()
st.set_page_config(page_title="PDFナレッジ確認", layout="wide")
st.title("PDFナレッジ確認")

st.metric("登録チャンク数", collection.count())

query = st.text_input("検索語", placeholder="育児休業はいつからとれる？")
n_results = st.slider("検索件数", min_value=1, max_value=30, value=10)

if query:
    result = collection.query(
        query_texts=[query],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    for rank, (document, metadata, distance) in enumerate(
        zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ),
        start=1,
    ):
        source = Path(metadata.get("source", "不明")).name
        page = metadata.get("page", "不明")
        article = metadata.get("article") or "条文なし"

        with st.expander(f"{rank}. {source} - p.{page} - {article} - dist={distance:.4f}"):
            st.caption(f"距離: {distance:.4f}")
            st.write(document)
else:
    data = collection.get(include=["documents", "metadatas"])

    source_filter = st.text_input("出典ファイルで絞り込み")
    article_filter = st.text_input("条文で絞り込み")

    shown = 0
    for document, metadata in zip(data["documents"], data["metadatas"]):
        source = metadata.get("source", "")
        page = metadata.get("page", "")
        article = metadata.get("article") or "条文なし"

        if source_filter and source_filter not in str(source):
            continue
        if article_filter and article_filter not in str(article):
            continue

        shown += 1
        source_name = Path(source).name if source else "不明"
        with st.expander(f"{source_name} - p.{page} - {article}"):
            st.write(document)

    if shown == 0:
        st.info("表示できるチャンクがありません。")
