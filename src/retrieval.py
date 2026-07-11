from src.ner_pipeline import extract_entities, build_weighted_text, get_entity_summary
from src.embeddings import (
    embed_text,
    get_embedding_by_index,
    search_similar,
    get_product_by_index
)


def process_product_from_index(product_idx: int, top_k: int = 5, category_filter: str = None) -> dict:

    product = get_product_by_index(product_idx)
    entities = extract_entities(product['ingredients_clean'])
    entity_summary = get_entity_summary(entities)
    query_vector = get_embedding_by_index(product_idx)

    similar = search_similar(query_vector, top_k=top_k + 1, category_filter=category_filter)
    similar = [r for r in similar if r['idx'] != product_idx][:top_k]

    return {
        "product": product,
        "entities": entities,
        "entity_summary": entity_summary,
        "similar_products": similar
    }


def process_custom_ingredients(ingredients_text: str, top_k: int = 5, category_filter: str = None) -> dict:

    weighted = build_weighted_text(ingredients_text)
    entities = extract_entities(ingredients_text)
    entity_summary = get_entity_summary(entities)
    query_vector = embed_text(weighted)

    similar = search_similar(query_vector, top_k=top_k + 1, category_filter=category_filter)
    similar = similar[:top_k]

    return {
        "product": {
            "product_name": "Custom Input",
            "brands": "—",
            "categories_en": "—",
            "ingredients_clean": ingredients_text
        },
        "entities": entities,
        "entity_summary": entity_summary,
        "similar_products": similar
    }

def format_score(score: float) -> str:
    """
    Converts cosine similarity score to a readable percentage.
    0.96 → "96% match"
    """
    return f"{round(score * 100, 1)}% match"