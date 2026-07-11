# 🧴 DermaNLP
### Skincare Ingredient Extraction & Semantic Formulation Matching

A domain-specific NLP pipeline that reads cosmetic ingredient lists, classifies ingredients by type, and finds chemically similar budget alternatives using semantic search.

Built as part of MSc Data Science — Natural Language Processing course project.

---

## What it does

- **Ingredient NER** — Automatically tags each ingredient as Active, Botanical, Irritant, Emollient, or Filler
- **Dupe Finder** — Finds the most chemically similar products from a database of 2,000 real formulations
- **Interactive UI** — Streamlit app with color-coded ingredient visualization and similarity scores

---

## Demo

**Input:** Any skincare ingredient list (paste your own or pick from dataset)

**Output:**
- Color-coded ingredient breakdown by category
- Top-K most similar products with similarity scores
- Category filter to narrow results (face, hair, body, etc.)

---

## Tech Stack

| Component | Tool |
|---|---|
| Named Entity Recognition | spaCy PhraseMatcher |
| Sentence Embeddings | all-MiniLM-L6-v2 (sentence-transformers) |
| Vector Search | FAISS (faiss-cpu) |
| Web App | Streamlit |
| Dataset | Open Beauty Facts |

---

## NLP Pipeline
Raw ingredient text
↓
Text Cleaning & Normalization
↓
spaCy PhraseMatcher NER  ──→  Color-coded visualization
↓
Position-Weighted Embedding
(concentration-aware via exponential decay)
↓
FAISS Cosine Similarity Search  ──→  Top-K similar products
---

## Key Results

- **NER Coverage:** 97% across 2,000 products
- **Avg entities per product:** 10.09
- **Total entities extracted:** 20,186
- **Best retrieval similarity:** 96.3%

---

## Project Structure
DermaNLP/
├── data/
│   ├── derma-data-clean.csv
│   ├── derma-ner-results.csv
│   ├── derma-final.csv
│   ├── embeddings.npy
│   └── faiss_index.bin
├── notebooks/
│   ├── eda.ipynb
│   ├── ner_pipeline.ipynb
│   ├── embeddings_FAISS.ipynb
│   └── evaluation.ipynb
├── src/
│   ├── ner_pipeline.py
│   ├── embeddings.py
│   └── retrieval.py
├── app.py
└── requirements.txt

---

## Installation

```bash
# Clone the repo
git clone https://github.com/yourusername/DermaNLP.git
cd DermaNLP

# Install dependencies
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm
```

---

## Usage

```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

**Option 1 — Dropdown:** Select any product from the dataset

**Option 2 — Custom paste:** Paste your own ingredient list, for example: 
Aqua, Glycerin, Niacinamide, Sodium Hyaluronate, Tocopheryl Acetate,
Allantoin, Panthenol, Phenoxyethanol, Citric Acid, Parfum

---

## Dataset

**Open Beauty Facts** — [world.openbeautyfacts.org](https://world.openbeautyfacts.org)

- 64,237 raw entries
- 8,201 after beauty filtering and ingredient validation
- 2,000 sampled for pipeline (random seed 42)

---

## Entity Classes

| Class | Description | Examples |
|---|---|---|
| ACTIVE | Proven skin benefit ingredients | Niacinamide, Retinol, Hyaluronic Acid |
| BOTANICAL | Plant-derived ingredients | Aloe Vera, Centella Asiatica, Green Tea |
| IRRITANT | Known sensitizers / allergens | Parfum, SLS, Limonene, Parabens |
| EMOLLIENT | Skin softening agents | Glycerin, Dimethicone, Squalane |
| FILLER | Base / functional ingredients | Aqua, Sodium Chloride, Citric Acid |

---

## Limitations

- Rule-based NER depends on dictionary coverage — unknown ingredients go untagged
- No price data available in dataset — budget ranking is by similarity only
- Dataset is multilingual — product names appear in French, German, and English

---

## Authors

Palak Jagwani
Pune