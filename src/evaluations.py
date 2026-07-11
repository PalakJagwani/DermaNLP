import pandas as pd
import json
import sys

import numpy as np
import faiss
from src.retrieval import process_product_from_index
from src.ner_pipeline import extract_entities, INGREDIENT_DICT

from sklearn.metrics import precision_score, recall_score, f1_score, classification_report


df = pd.read_csv('data/derma-ner-results.csv')
df['entities'] = df['entities_json'].apply(json.loads)
print(f"Loaded {len(df)} products")

# Take 20 random products as test set
test_df = df.sample(20, random_state=99).reset_index(drop=True)

# Preview their ingredient lists
for i, row in test_df.iterrows():
    print(f"\n[{i}] {row['product_name']}")
    print(f"Ingredients: {str(row['ingredients_clean'])[:200]}")
    print(f"Predicted entities: {[(e['ingredient'], e['category']) for e in row['entities']]}")
    print("-" * 60)


# How many products have at least 1 entity
coverage = (df['entity_count'] > 0).sum() / len(df) * 100

# Average entities per product
avg_entities = df['entity_count'].mean()

# Entity distribution
from collections import Counter
all_cats = []
for ents in df['entities']:
    all_cats.extend([e['category'] for e in ents])

cat_counts = Counter(all_cats)
total_entities = sum(cat_counts.values())

print("=" * 50)
print("COVERAGE METRICS")
print("=" * 50)
print(f"Total products:              {len(df)}")
print(f"Products with entities:      {(df['entity_count'] > 0).sum()}")
print(f"NER Coverage:                {coverage:.1f}%")
print(f"Avg entities per product:    {avg_entities:.2f}")
print(f"Total entities extracted:    {total_entities}")
print()
print("Entity Distribution:")
for cat, count in cat_counts.most_common():
    pct = count / total_entities * 100
    print(f"  {cat:<12} {count:>6}  ({pct:.1f}%)")

# For each category, check what % of its dictionary terms appear in the dataset
print("=" * 50)
print("DICTIONARY COVERAGE PER CATEGORY")
print("=" * 50)

all_ingredients_text = ' '.join(df['ingredients_clean'].fillna('').tolist()).lower()

for category, terms in INGREDIENT_DICT.items():
    found = [t for t in terms if t in all_ingredients_text]
    pct = len(found) / len(terms) * 100
    print(f"{category:<12} {len(found)}/{len(terms)} terms found in dataset ({pct:.1f}%)")


# Load assets
embeddings = np.load('data/embeddings.npy')
index = faiss.read_index('data/faiss_index.bin')

# Test retrieval on 5 products and check if results are same category
test_indices = [0, 10, 50, 100, 200]

print("=" * 50)
print("RETRIEVAL EVALUATION — CATEGORY MATCH RATE")
print("=" * 50)

category_match = []

for idx in test_indices:
    result = process_product_from_index(idx, top_k=5)
    query_cat = str(result['product']['categories_en']).lower()
    
    matches = []
    for sim in result['similar_products']:
        sim_cat = str(sim['categories_en']).lower()
        # check if any word from query category appears in result category
        words = [w for w in query_cat.split(',') if len(w.strip()) > 4]
        match = any(w.strip() in sim_cat for w in words)
        matches.append(match)
    
    match_rate = sum(matches) / len(matches) * 100 if matches else 0
    category_match.append(match_rate)
    
    print(f"\nQuery: {result['product']['product_name']}")
    print(f"Category: {query_cat[:60]}")
    print(f"Category match rate: {match_rate:.0f}%")
    for sim in result['similar_products']:
        print(f"  → {sim['product_name']} | {format(sim['score']*100, '.1f')}% similarity")

print(f"\nOverall avg category match rate: {sum(category_match)/len(category_match):.1f}%")

print("=" * 50)
print("RESULTS SUMMARY — FOR REPORT")
print("=" * 50)

summary = {
    "Metric": [
        "Dataset size (after cleaning)",
        "NER coverage",
        "Avg entities per product",
        "Total entities extracted",
        "Most common entity class",
        "Embedding model",
        "Vector dimensions",
        "Similarity metric"
    ],
    "Value": [
        f"{len(df)} products",
        f"{coverage:.1f}%",
        f"{avg_entities:.2f}",
        f"{total_entities}",
        f"{cat_counts.most_common(1)[0][0]} ({cat_counts.most_common(1)[0][1]} instances)",
        "all-MiniLM-L6-v2",
        "384",
        "Cosine similarity (normalised dot product)"
    ]
}

summary_df = pd.DataFrame(summary)
print(summary_df.to_string(index=False))