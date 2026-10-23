import os
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
from langchain import embeddings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_postgres.utils.pgvector_migrator import COLLECTIONS_TABLE
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_postgres import PGVector
from cleaner import TextCleaner
from extractor import MacedonianExtractor
from config import DATABASE_URL, COLLECTION_NAME, EMBEDDING_MODEL


def chunk_check(chunks: list) -> list:
    valid_chunks = []
    for chunk in chunks:
        if len(chunk.page_content.strip()) >= 50:
            valid_chunks.append(chunk)

    return valid_chunks


def merge_short_chunks(chunks: list) -> list:
    merged_chunks = []

    for i, chunk in enumerate(chunks):
        if len(chunk.page_content.strip()) < 50:
            if merged_chunks:
                merged_chunks[-1].page_content += " " + chunk.page_content
            else:
                merged_chunks.append(chunk)
        else:
            merged_chunks.append(chunk)

    return merged_chunks


def store_vector():
    print("Starting the storing...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    print("Initializing connection with db...")
    return PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=DATABASE_URL,
        use_jsonb=True,
    )


def process_pdf(file_path: str, output_txt_path: str) -> None:
    print("Starting the processing...")

    loader = PyMuPDFLoader(file_path)
    raw_docs = loader.load()
    print(f"Loaded  {len(raw_docs)} pages")

    cleaner = TextCleaner()
    for doc in raw_docs:
        doc.page_content = cleaner.clean(doc.page_content)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )


    my_embedder = OllamaEmbeddings(model=EMBEDDING_MODEL)
    extractor = MacedonianExtractor(embedding_cli=my_embedder)

    full_text = " ".join([doc.page_content for doc in raw_docs])
    doc_profile = extractor.build_doc_profile(full_text, max_candidates=len(raw_docs) * 50)

    chunks = text_splitter.split_documents(raw_docs)
    chunks = merge_short_chunks(chunks)
    chunks = chunk_check(chunks)

    if not chunks:
        print("No text in document")
        return


    for chunk in chunks:
        extracted_keys = extractor.extract_keywords_for_chunk(chunk.page_content, doc_profile, top_k=5)
        chunk.metadata["keywords"] = extracted_keys

    print(f"Document chunked in {len(chunks)} chunks")

    with open(output_txt_path, "a", encoding="utf-8") as file:
        file.write(f"\n DOC {file_path.split()[0]} \n\n")
        for i, chunk in enumerate(chunks):
            file.write(f"\n{'=' * 15} CHUNK {i + 1} {'=' * 15}\n\n")
            file.write(chunk.page_content)
            file.write(f"\n\nKlucni zborovi: {chunk.metadata.get('keywords')}\n")
            file.write("\n")

    vector_store.add_documents(chunks)

    print("Succesfully stored")



if __name__ == "__main__":

    folder = "../data/"
    output_txt = "../data/raw_izlez.txt"
    vector_store = store_vector()

    for filename in os.listdir(folder):
        sample_pdf = ""
        if filename.endswith(".pdf"):
            sample_pdf = os.path.join(folder, filename)
        if os.path.exists(sample_pdf):
            process_pdf(sample_pdf, output_txt)
        else:
            print(f"Error in processing the {sample_pdf}")

    # sample_pdf = "../data/seidba-na-ozimi-dobitocen-grasok-i-graor.pdf"

    #
    # if os.path.exists(sample_pdf):
    #     process_pdf(sample_pdf, output_txt)
    # else:
    #     print(f"Error in processing the {sample_pdf}")
