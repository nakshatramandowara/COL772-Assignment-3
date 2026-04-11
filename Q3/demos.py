"""
Demo selection and prompt construction for Task 3.
Natural-language directional labels for constrained decoding.
Grounded prompt format: entities restated in assistant responses.
"""

import os
import json
import random
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import sys

# Adds the parent directory (A) to the search path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Q1.util import load_jsonl2
# ─── Canonical Labels (A_ROLE → B_ROLE encoded in label) ───
LABEL_MAP = {
    "/location/location/contains":                       "A contains location B",
    "/people/person/nationality":                        "A is a citizen of country B",
    "/location/country/capital":                         "A's capital is location B",
    "/people/person/place_lived":                        "A lived in location B",
    "/location/administrative_division/country":         "A is city/state/province of B",
    "/location/country/administrative_divisions":        "A has subdivision B",
    "/business/person/company":                          "A works at company B",
    "/location/neighborhood/neighborhood_of":            "A is a neighborhood in B",
    "/people/person/place_of_birth":                     "A was born in location B",
    "/people/deceased_person/place_of_death":            "A died in location B",
    "/business/company/founders":                        "A was founded by person B",
    "/people/person/children":                           "A is parent of B",
    "/business/company/place_founded":                   "A was founded in location B",
    "/business/company_shareholder/major_shareholder_of":"A invests in company B",
    "/business/company/major_shareholders":              "A has investor B",
    "/sports/sports_team_location/teams":                "A hosts team B",
    "/sports/sports_team/location":                      "A plays in location B",
    "/people/person/religion":                           "A follows religion B",
    "/people/ethnicity/geographic_distribution":         "A is ethnicity found in location B",
    "/business/company/advisors":                        "A is a company with advisor B",
    "/people/person/ethnicity":                          "A has ethnicity B",
    "/people/ethnicity/people":                          "A is the ethnicity OF person B",
    "/people/person/profession":                         "A's profession is B",
    "/business/company/industry":                        "A is in industry B",
}
LABEL_MAP_INV = {v: k for k, v in LABEL_MAP.items()}
SIMPLE_LABELS = list(LABEL_MAP_INV.keys())

# ─── Lang map files ───
LANG_MAP_FILES = {
    "hi": "hi_map.json",
    "kn": "kn_map.json",
    "or": "or_map.json",
    "tcy": "tcy_map.json",
}

LANG_TRAIN_FILES = {
    "hi": "hi_train.jsonl",
    "kn": "kn_train.jsonl",
    "or": "or_train.jsonl",
    "tcy": "tcy_train.jsonl",
}

LABEL_DESC_BLOCK = """Location relations:
- "A contains location B"
- "Country A has capital B" (A must be a country, B is its capital city)
- "A is city/state/province of country B" (A is a city/state/province/region, B must be a country)
- "A has subdivision B" (A must be a country, B is a city/state/province/region in A)
- "A is a neighborhood in B" (A is a neighborhood, B is the city/area)

People relations:
- "A is a citizen of nation B" (B MUST be a nation/country not a city/region)
- "A lived in location B"
- "A was born in location B"
- "A died in location B"
- "A is parent of B"
- "A's profession is B"
- "A follows religion B"

Business relations:
- "A works at company B"
- "A was founded by person B"
- "A was founded in location B"
- "A has investor B" (B is a person that invests in company A)
- "A is investor in company B"
- "A is a company with advisor B"
- "A is in industry B"

Sports relations:
- "A hosts team B" (A is a city/region, B is a team)
- "A plays in location B"

Ethnicity relations:
- "A has ethnicity B" (A is a person, B is an ethnicity)
- "A is the ethnicity OF person B" (A is an ethnicity, B is a person)
- "A is ethnicity found in location B" (A is an ethnicity, B is a region)
"""
SYSTEM_PROMPT = f"""You are a highly precise relation extraction system.
Given a sentence with two entities, output the relation from Entity A to Entity B.

IMPORTANT: The relation is DIRECTIONAL — always from A to B. Pay close attention to which entity is A and which is B.
Example: If A="USA", B="Texas" → "A contains location B"
Example: If A="Texas", B="USA" → "A is city/region/province/state of country B"
Example: If A="Paris", B="France" → "A is city/region/province/state of country B"
Example: If A="France", B="Paris" → "A's capital is location B
Valid labels:
{LABEL_DESC_BLOCK}

Output ONLY one valid label exactly as written above.
SPECIFICITY: When multiple relations could apply, choose the most specific one.
Example: A="China", B="Beijing" → "A's capital is location B" (more specific than "A contains location B")
Reply format: Output ONLY the relation label, nothing else."""
# ─── Golden demos ───
GOLDEN_EN_DEMOS = [
    {
        "sentence": "The devastating earthquake destroyed several villages in Sichuan Province, China, leaving thousands homeless.",
        "em1": "China", "em2": "Sichuan Province",
        "label": "/location/country/administrative_divisions",
    },
    {
    "sentence": "Paris has long been considered the cultural heart of France.",
    "em1": "Paris", "em2": "France",
    "label": "/location/administrative_division/country",
},
    {
        "sentence": "The agricultural subsidies were criticized across Bavaria, a conservative state in southern Germany.",
        "em1": "Bavaria", "em2": "Germany",
        "label": "/location/administrative_division/country",
    },
    {
        "sentence": "The tech boom has transformed Austin, one of the fastest-growing cities in Texas.",
        "em1": "Texas", "em2": "Austin",
        "label": "/location/location/contains",
    },
    {
        "sentence": "Following tense negotiations in Tokyo, Japan's bustling capital, diplomats announced a trade agreement.",
        "em1": "Japan", "em2": "Tokyo",
        "label": "/location/country/capital",
    },
    {
        "sentence": "It was also fictionalized in one of the longest novels ever written, Sironia, Texas by Madison Cooper.",
        "em1": "Madison Cooper", "em2": "Texas",
        "label": "/people/person/place_lived",
    },
    {
        "sentence": "The retrospective features the early sketches of Diego Rivera, the legendary artist who returned to Mexico after studying in Europe.",
        "em1": "Diego Rivera", "em2": "Mexico",
        "label": "/people/person/nationality",
    },
    {
        "sentence": "The sweeping regulations were criticized by Jamie Dimon, the chief executive of JPMorgan Chase, during an interview.",
        "em1": "Jamie Dimon", "em2": "JPMorgan Chase",
        "label": "/business/person/company",
    },
    {
        "sentence": "Steve Jobs, who was born in San Francisco, co-founded Apple in his garage.",
        "em1": "Steve Jobs", "em2": "San Francisco",
        "label": "/people/person/place_of_birth",
    },
    {
        "sentence": "The Nobel laureate Alexander Solzhenitsyn died in Moscow at the age of 89.",
        "em1": "Alexander Solzhenitsyn", "em2": "Moscow",
        "label": "/people/deceased_person/place_of_death",
    },
    {
        "sentence": "Larry Page and Sergey Brin founded Google while they were Ph.D. students at Stanford.",
        "em1": "Google", "em2": "Larry Page",
        "label": "/business/company/founders",
    },
    {
        "sentence": "Williamsburg, once a quiet Brooklyn neighborhood, has become a hotspot for young professionals.",
        "em1": "Williamsburg", "em2": "Brooklyn",
        "label": "/location/neighborhood/neighborhood_of",
    },
]


# ─── Utilities ───
def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        content = f.read().strip()
    try:
        data = json.loads(content)
        if isinstance(data, list):
            return data
        return [data]
    except json.JSONDecodeError:
        pass
    results = []
    for line in content.splitlines():
        line = line.strip()
        if line:
            try:
                results.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return results


def load_label_map(path):
    """Returns {english_ontology_label: lang_label}"""
    raw = json.load(open(path, encoding="utf-8"))
    first_key = next(iter(raw))
    if first_key.startswith("/"):
        return raw
    return {v: k for k, v in raw.items()}


def enforce_label(raw_text):
    """Parse grounded output 'A="X" B="Y" → LABEL' and return ontology label."""
    text = raw_text.strip()
    # Extract label after →
    if "→" in text:
        text = text.split("→")[-1].strip()
    elif "->" in text:
        text = text.split("->")[-1].strip()
    text = text.strip().strip('"').strip("'").strip()
    if text in LABEL_MAP_INV:
        return LABEL_MAP_INV[text]
    upper = text.upper().replace(" ", "_")
    if upper in LABEL_MAP_INV:
        return LABEL_MAP_INV[upper]
    # Last resort: check if any label is a substring
    for label in LABEL_MAP_INV:
        if label in text.upper():
            return LABEL_MAP_INV[label]
    return "NA"


def _flatten_demos(data, label_map=None):
    demos = []
    seen = set()
    for entry in data:
        sent = entry["sentText"]
        for rm in entry.get("relationMentions", []):
            key = (rm["em1Text"], rm["em2Text"])
            if key in seen:
                continue
            seen.add(key)
            raw_label = rm.get("label", "NA")
            if label_map and raw_label in label_map:
                en_label = label_map[raw_label]
            else:
                en_label = raw_label
            demos.append({
                "sentence": sent,
                "em1": rm["em1Text"],
                "em2": rm["em2Text"],
                "en_label": en_label,
            })
    return demos


def _format_query(sentence, em1, em2):
    return f'Sentence: {sentence}\nA: "{em1}" → B: "{em2}"'


# _format_answer becomes:
def _format_answer(simple_label, em1, em2):
    return simple_label

# enforce_label becomes:
def enforce_label(raw_text):
    text = raw_text.strip().strip('"').strip("'").strip()
    # # Handle case where model still outputs A="..." B="..." → LABEL
    # if "→" in text:
    #     text = text.split("→")[-1].strip()
    # elif "->" in text:
    #     text = text.split("->")[-1].strip()
    if text in LABEL_MAP_INV:
        return LABEL_MAP_INV[text]
    # Last resort: substring match
    for label in LABEL_MAP_INV:
        if label.lower() in text.lower():
            return LABEL_MAP_INV[label]
    return "NA"

# ─── Demo Engine ───
class DemoEngine:
    def __init__(self, lang, data_dir, num_demos=10, golden_demos=2, seed=42):
        random.seed(seed)
        np.random.seed(seed)
        self.lang = lang
        self.num_demos = num_demos
        self.golden_demos = golden_demos

        self.demos = []

        # Lang-specific demos
        if lang in LANG_TRAIN_FILES:
            lang_path = os.path.join(data_dir, LANG_TRAIN_FILES[lang])
            if os.path.exists(lang_path):
                if lang == "en":
                    lang_data = load_jsonl(lang_path)
                else:
                    lang_data = load_jsonl2(lang_path)

                lmap = None
                if lang in LANG_MAP_FILES:
                    map_path = os.path.join(data_dir, LANG_MAP_FILES[lang])
                    if os.path.exists(map_path):
                        raw_map = json.load(open(map_path, encoding="utf-8"))
                        first_key = next(iter(raw_map))
                        if first_key.startswith("/"):
                            lmap = {v: k for k, v in raw_map.items()}
                        else:
                            lmap = dict(raw_map)
                self.demos.extend(_flatten_demos(lang_data, label_map=lmap))

        # English fill
        en_path = os.path.join(data_dir, "en_sft_dataset", "train.jsonl")
        en_data = load_jsonl(en_path)
        self.demos.extend(_flatten_demos(en_data)[:5000])  # Cap English demos to 5k for efficiency

        print(f"Demo pool: {len(self.demos)} + {len(GOLDEN_EN_DEMOS)} golden (k={num_demos}, golden={golden_demos})")

        # TF-IDF index
        self.sentences = [d["sentence"] for d in self.demos]
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), max_features=50000
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.sentences)

    def retrieve(self, query_sent, k=10, max_per_label=1):
        q_vec = self.vectorizer.transform([query_sent])
        scores = (self.tfidf_matrix @ q_vec.T).toarray().ravel()
        top_idx = np.argsort(scores)[::-1]
        
        selected = []
        label_counts = {}
        for i in top_idx:
            if len(selected) >= k:
                break
            label = self.demos[i]["en_label"]
            label_counts[label] = label_counts.get(label, 0) + 1
            if label_counts[label] > max_per_label:
                continue
            selected.append(self.demos[i])
        return selected

    def build_prompt(self, sentence, em1, em2):
        retrieved = self.retrieve(sentence, k=self.num_demos - self.golden_demos)
        golden = random.sample(GOLDEN_EN_DEMOS, min(self.golden_demos, len(GOLDEN_EN_DEMOS)))
        all_demos = golden + retrieved

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for d in all_demos:
            en_label = d.get("en_label", d.get("label"))
            simple = LABEL_MAP.get(en_label, en_label)
            _ = LABEL_MAP_INV[simple]  # KeyError if invalid
            messages.append({"role": "user", "content": _format_query(d["sentence"], d["em1"], d["em2"])})
            messages.append({"role": "assistant", "content": _format_answer(simple, d["em1"], d["em2"])})

        messages.append({"role": "user", "content": _format_query(sentence, em1, em2)})
        return messages

    def free_index(self):
        del self.tfidf_matrix
        del self.vectorizer
        del self.sentences