import numpy as np
import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer
from src.ner_pipeline import build_weighted_text

model = SentenceTransformer('all-MiniLM-L6-v2')

# Load the dataframe
df = pd.read_csv('data/derma-final.csv')
df['product_name'] = df['product_name'].fillna('Unknown Product')
df['brands'] = df['brands'].fillna('Unknown Brand')
df['categories_en'] = df['categories_en'].fillna('Unknown Category')

# Load saved embeddings + FAISS index
embeddings = np.load('data/embeddings.npy')
index = faiss.read_index('data/faiss_index.bin')

print(f"Loaded {len(df)} products")
print(f"Embeddings shape: {embeddings.shape}")
print(f"FAISS index size: {index.ntotal}")


def embed_text(text: str) -> np.ndarray:
    """
    Takes any text string.
    Returns a normalised 384-dim embedding vector.
    """
    vector = model.encode([text], convert_to_numpy=True)
    faiss.normalize_L2(vector)
    return vector


def get_embedding_by_index(product_idx: int) -> np.ndarray:
    """
    Returns the saved embedding for a product already in the dataset.
    Faster than re-encoding — just fetch from saved embeddings.
    """
    vector = embeddings[product_idx].reshape(1, -1)
    return vector


def search_similar(query_vector: np.ndarray, top_k: int = 5, category_filter: str = None) -> list:
    """
    Takes a query vector.
    Returns top_k most similar products, optionally filtered by category.
    """
    # fetch more results than needed so filtering doesn't leave us short
    scores, indices = index.search(query_vector, 50)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(df):
            continue

        row = df.iloc[idx]
        category = str(row['categories_en']).lower()

        # apply category filter if provided
        if category_filter and category_filter.lower() not in category:
            continue

        results.append({
            "idx": int(idx),
            "score": float(score),
            "product_name": row['product_name'],
            "brands": row['brands'],
            "categories_en": row['categories_en'],
            "ingredients_clean": row['ingredients_clean']
        })

        if len(results) >= top_k:
            break

    return results


def get_product_list() -> list:
    """
    Returns list of all product names for the dropdown.
    Format: "Product Name — Brand"
    """
    return [
        f"{row['product_name']} — {row['brands']}"
        for _, row in df.iterrows()
    ]


def get_product_by_index(idx: int) -> dict:
    """
    Returns full product info for a given dataframe index.
    """
    row = df.iloc[idx]
    return {
        "idx": idx,
        "product_name": row['product_name'],
        "brands": row['brands'],
        "categories_en": row['categories_en'],
        "ingredients_clean": row['ingredients_clean']
    }