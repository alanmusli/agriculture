from langchain_community.embeddings import OllamaEmbeddings
from langchain_postgres import PGVector
from config import DATABASE_URL, COLLECTION_NAME, EMBEDDING_MODEL


def reset_database():
    print("Connecting to PostgreSQL...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    vector_store = PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=DATABASE_URL,
        use_jsonb=True,
    )

    print("Deleted all of the vectors")
    # Ова ги брише сите податоци во табелите за вектори
    vector_store.drop_tables()

    print("Database is cleared.")


if __name__ == "__main__":
    reset_database()