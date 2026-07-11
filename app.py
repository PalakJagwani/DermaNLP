import streamlit as st
import spacy
from spacy import displacy
import pandas as pd
from spacy.util import filter_spans

from src.retrieval import (
    process_product_from_index,
    process_custom_ingredients,
    format_score
)
from src.embeddings import get_product_list

# Page config
st.set_page_config(
    page_title="DermaNLP",
    page_icon="🧴",
    layout="wide"
)

# Categories 
ENTITY_COLORS = {
    "ACTIVE":    "#2ecc71",   # green
    "BOTANICAL": "#27ae60",   # dark green
    "IRRITANT":  "#e74c3c",   # red
    "EMOLLIENT": "#3498db",   # blue
    "FILLER":    "#95a5a6"    # grey
}

CATEGORY_OPTIONS = {
    "No Filter": None,
    "Face & Skin": "face",
    "Body": "body",
    "Hair": "hair",
    "Shower & Bath": "shower",
    "Suncare": "suncare",
    "Toothpaste & Oral": "toothpaste"
}

# Header
st.title("🧴 DermaNLP")
st.markdown("**Skincare Ingredient Analyzer & Dupe Finder**")
st.markdown("---")

def _show_results(result: dict):

    product   = result['product']
    entities  = result['entities']
    summary   = result['entity_summary']
    similar   = result['similar_products']

    st.markdown("---")

    # Product header
    st.subheader(f"{product['product_name']}")
    
    # Only show brand & category for real products, not custom input
    if product['product_name'] != "Custom Input":
        col1, col2 = st.columns(2)
        col1.markdown(f"**Brand:** {product['brands']}")
        col2.markdown(f"**Category:** {product['categories_en']}")

    # Similar products 
    st.markdown("### Most Similar Products")

    if similar:
        for i, prod in enumerate(similar, 1):
            with st.expander(f"{i}. {prod['product_name']} — {prod['brands']}  |  {format_score(prod['score'])}"):
                st.markdown(f"**Category:** {prod['categories_en']}")
                st.markdown(f"**Similarity:** {format_score(prod['score'])}")
                st.markdown(f"**Ingredients:** {str(prod['ingredients_clean'])[:300]}...")
    else:
        st.info("No similar products found.")

    # NER visualization
    st.markdown("### Ingredient Analysis")

    if entities:
        nlp    = spacy.load("en_core_web_sm")
        text   = str(product['ingredients_clean']).lower()
        doc    = nlp(text)


        spans  = []
        seen   = set()
        for ent in entities:
            start_char = text.find(ent['ingredient'])
            if start_char == -1 or ent['ingredient'] in seen:
                continue
            end_char = start_char + len(ent['ingredient'])
            span = doc.char_span(start_char, end_char, label=ent['category'].upper())
            if span:
                spans.append(span)
                seen.add(ent['ingredient'])

        # filter_spans resolves overlapping spans, keeps longest match
        doc.ents = filter_spans(spans)

        html = displacy.render(
            doc,
            style="ent",
            options={"colors": ENTITY_COLORS},
            page=False
        )
        st.html(html)

    else:
        st.info("No known ingredients detected in this product.")

    # Entity summary table
    st.markdown("### Ingredient Summary")

    cols = st.columns(len(summary))
    for col, (category, ingredients) in zip(cols, summary.items()):
        with col:
            st.markdown(f"**{category.upper()}**")
            if ingredients:
                for ing in ingredients:
                    st.markdown(f"- {ing}")
            else:
                st.markdown("_None found_")

## Tabs for Input
tab1, tab2 = st.tabs([" Select a Product", " Paste Ingredients"])

## Tab 1: Select a product from the dropdown 
with tab1:
    st.subheader("Select a product from the dataset")

    product_list = get_product_list()
    selected = st.selectbox(
        "Search or scroll to pick a product:",
        options=range(len(product_list)),
        format_func=lambda x: product_list[x]
    )

    top_k = st.slider("Number of similar products to find:", 1, 10, 5)

    category_choice = st.selectbox(
        "Filter results by category:",
        options=list(CATEGORY_OPTIONS.keys())
    )

    if st.button("Analyze Product", key="btn_dropdown"):
        with st.spinner("Running NER + similarity search..."):
            result = process_product_from_index(
                selected,
                top_k=top_k,
                category_filter=CATEGORY_OPTIONS[category_choice]
            )
        _show_results(result)


## Tab 2: Paste your own ingredient list
with tab2:
    st.subheader("Paste your own ingredient list")
    st.caption("Copy the ingredient list from any product label or website")

    custom_text = st.text_area(
        "Ingredient list:",
        placeholder="e.g. Aqua, Glycerin, Niacinamide, Phenoxyethanol, Parfum...",
        height=150
    )

    top_k_custom = st.slider("Number of similar products to find:", 1, 10, 5, key="slider_custom")

    category_choice_custom = st.selectbox(
        "Filter results by category:",
        options=list(CATEGORY_OPTIONS.keys()),
        key="cat_custom"
    )

    if st.button("Analyze Ingredients", key="btn_custom"):
        if not custom_text.strip():
            st.warning("Please paste an ingredient list first.")
        else:
            with st.spinner("Running NER + similarity search..."):
                result = process_custom_ingredients(
                    custom_text,
                    top_k=top_k_custom,
                    category_filter=CATEGORY_OPTIONS[category_choice_custom]
                )
            _show_results(result)