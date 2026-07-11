import spacy
from spacy.matcher import PhraseMatcher
import math

INGREDIENT_DICT = {
    "active": [
        "niacinamide", "retinol", "retinyl palmitate", "ascorbic acid",
        "vitamin c", "vitamin e", "tocopherol", "tocopheryl acetate",
        "hyaluronic acid", "sodium hyaluronate", "salicylic acid",
        "glycolic acid", "lactic acid", "azelaic acid", "kojic acid",
        "arbutin", "alpha arbutin", "bakuchiol", "resveratrol",
        "caffeine", "adenosine", "allantoin", "panthenol",
        "vitamin b5", "zinc oxide", "titanium dioxide",
        "ceramide", "ceramide np", "ceramide ap", "ceramide eop",
        "ferulic acid", "coenzyme q10", "ubiquinone", "tranexamic acid",
        "mandelic acid", "collagen", "elastin", "peptide"
    ],
    "botanical": [
        "aloe vera", "aloe barbadensis", "green tea", "camellia sinensis",
        "chamomile", "matricaria", "lavender", "lavandula angustifolia",
        "rosehip", "rosa canina", "jojoba", "simmondsia chinensis",
        "argan oil", "argania spinosa", "centella asiatica",
        "turmeric", "curcuma longa", "licorice", "glycyrrhiza glabra",
        "tea tree", "melaleuca alternifolia", "shea butter",
        "butyrospermum parkii", "coconut oil", "cocos nucifera",
        "sunflower oil", "helianthus annuus", "rosemary", "rosmarinus",
        "witch hazel", "hamamelis virginiana", "calendula",
        "sea buckthorn", "hippophae", "pomegranate", "punica granatum",
        "ginger", "zingiber officinale", "moringa", "moringa oleifera"
    ],
    "irritant": [
        "phenoxyethanol", "methylparaben", "propylparaben", "butylparaben",
        "ethylparaben", "benzyl alcohol", "denatured alcohol", "alcohol denat",
        "sd alcohol", "fragrance", "parfum", "limonene", "linalool",
        "citronellol", "geraniol", "eugenol", "cinnamal", "benzyl benzoate",
        "sodium lauryl sulfate", "sls", "sodium laureth sulfate", "sles",
        "formaldehyde", "dmdm hydantoin", "imidazolidinyl urea",
        "methylisothiazolinone", "methylchloroisothiazolinone",
        "benzalkonium chloride", "triclosan"
    ],
    "emollient": [
        "dimethicone", "cyclopentasiloxane", "cyclomethicone",
        "cetyl alcohol", "stearyl alcohol", "behenyl alcohol",
        "glycerin", "glycerol", "propylene glycol", "butylene glycol",
        "squalane", "squalene", "mineral oil", "petrolatum",
        "lanolin", "isopropyl myristate", "isopropyl palmitate",
        "caprylic capric triglyceride", "shea",
        "cocoa butter", "theobroma cacao", "mango butter",
        "avocado oil", "persea gratissima", "sweet almond oil",
        "prunus amygdalus dulcis", "olive oil", "olea europaea"
    ],
    "filler": [
        "water", "aqua", "eau", "sodium chloride", "salt",
        "citric acid", "sodium hydroxide", "potassium hydroxide",
        "disodium edta", "tetrasodium edta", "xanthan gum",
        "carbomer", "acrylates", "hydroxyethylcellulose",
        "hydroxypropyl methylcellulose", "cellulose", "silica",
        "mica", "talc", "kaolin", "bentonite"
    ]
}

nlp = spacy.load("en_core_web_sm")
matcher = PhraseMatcher(nlp.vocab, attr="LOWER")

for category, ingredients in INGREDIENT_DICT.items():
    patterns = [nlp.make_doc(ing) for ing in ingredients]
    matcher.add(category.upper(), patterns)


def extract_entities(ingredients_text: str) -> list:
    """
    Takes raw ingredient string.
    Returns list of dicts: {ingredient, category, start, end}
    """
    doc = nlp(str(ingredients_text).lower())
    matches = matcher(doc)

    entities = []
    seen = set()

    for match_id, start, end in matches:
        span_text = doc[start:end].text
        category = nlp.vocab.strings[match_id].lower()

        if span_text not in seen:
            entities.append({
                "ingredient": span_text,
                "category": category,
                "start": start,
                "end": end
            })
            seen.add(span_text)

    return entities


def build_weighted_text(ingredients_clean: str) -> str:
    """
    Repeats early ingredients more times to simulate concentration weighting.
    weight = 1 / log(position + 2)
    """
    ingredients = [i.strip() for i in str(ingredients_clean).split(',')]
    ingredients = [i for i in ingredients if len(i) > 2]

    weighted_tokens = []
    for pos, ingredient in enumerate(ingredients):
        weight = 1 / math.log(pos + 2)
        repeat = max(1, round(weight * 2))
        weighted_tokens.extend([ingredient] * repeat)

    return ' '.join(weighted_tokens)


def get_entity_summary(entities: list) -> dict:
    """
    Returns count of entities per category.
    Useful for displaying a summary in the UI.
    """
    summary = {cat: [] for cat in INGREDIENT_DICT.keys()}
    for ent in entities:
        cat = ent['category']
        if cat in summary:
            summary[cat].append(ent['ingredient'])
    return summary