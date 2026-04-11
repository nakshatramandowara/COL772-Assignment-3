"""
Demo selection and prompt construction for Task 3.
3-word directional labels for constrained decoding.
Grounded prompt format: entities restated in assistant responses.
"""

import os
import json
import random
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# ─── Canonical Labels (A_ROLE → B_ROLE encoded in label) ───
LABEL_MAP = {
    "/location/location/contains":                        "PLACE_CONTAINS_PLACE",
    "/location/country/capital":                          "COUNTRY_HAS_CAPITAL",
    "/location/administrative_division/country":          "REGION_IN_COUNTRY",
    "/location/country/administrative_divisions":         "COUNTRY_HAS_REGION",
    "/location/neighborhood/neighborhood_of":             "NEIGHBORHOOD_IN_CITY",
    "/people/person/nationality":                         "PERSON_CITIZEN_OF",
    "/people/person/place_lived":                         "PERSON_LIVED_IN",
    "/people/person/place_of_birth":                      "PERSON_BORN_IN",
    "/people/deceased_person/place_of_death":              "PERSON_DIED_IN",
    "/people/person/children":                            "PERSON_PARENT_OF",
    "/people/person/profession":                          "PERSON_HAS_PROFESSION",
    "/people/person/religion":                            "PERSON_HAS_RELIGION",
    "/people/person/ethnicity":                           "PERSON_HAS_ETHNICITY",
    "/people/ethnicity/people":                           "ETHNICITY_INCLUDES_PERSON",
    "/people/ethnicity/geographic_distribution":          "ETHNICITY_IN_REGION",
    "/business/person/company":                           "PERSON_WORKS_AT",
    "/business/company/founders":                         "COMPANY_FOUNDED_BY",
    "/business/company/place_founded":                    "COMPANY_FOUNDED_IN",
    "/business/company_shareholder/major_shareholder_of": "INVESTOR_INVESTS_IN",
    "/business/company/major_shareholders":               "COMPANY_HAS_INVESTOR",
    "/business/company/advisors":                         "COMPANY_HAS_ADVISOR",
    "/business/company/industry":                         "COMPANY_IN_INDUSTRY",
    "/sports/sports_team_location/teams":                 "CITY_HOSTS_TEAM",
    "/sports/sports_team/location":                       "TEAM_PLAYS_IN",
    "NA":                                                 "NA",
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

# ─── System Prompt ───
LABEL_DESC = """Labels (direction is always A → B, first word = what A is):

Location relations:
PLACE_CONTAINS_PLACE — A contains location B
COUNTRY_HAS_CAPITAL — A is a country, B is its capital
COUNTRY_HAS_REGION — A is a country, B is a state/province in A
REGION_IN_COUNTRY — A is a state/province, B is its country
NEIGHBORHOOD_IN_CITY — A is a neighborhood, B is the city

Person relations:
PERSON_CITIZEN_OF — A is a person, B is their nation
PERSON_LIVED_IN — A is a person, B is where they lived
PERSON_BORN_IN — A is a person, B is their birthplace
PERSON_DIED_IN — A is a person, B is where they died
PERSON_PARENT_OF — A is a parent, B is their child
PERSON_HAS_PROFESSION — A is a person, B is their profession
PERSON_HAS_RELIGION — A is a person, B is their religion
PERSON_HAS_ETHNICITY — A is a person, B is their ethnicity
PERSON_WORKS_AT — A is a person, B is the company they work at

Business relations:
COMPANY_FOUNDED_BY — A is a company, B is its founder
COMPANY_FOUNDED_IN — A is a company, B is the founding location
COMPANY_HAS_INVESTOR — A is a company, B is an investor
COMPANY_HAS_ADVISOR — A is a company, B is an advisor
COMPANY_IN_INDUSTRY — A is a company, B is the industry
INVESTOR_INVESTS_IN — A is an investor, B is the company

CITY_HOSTS_TEAM — A is a city, B is a sports team based there
TEAM_PLAYS_IN — A is a team, B is the location they play in

ETHNICITY_INCLUDES_PERSON — A is an ethnicity, B is a person of that ethnicity
ETHNICITY_IN_REGION — A is an ethnicity, B is a region where it is found
"""

SYSTEM_PROMPT = f"""You are a relation extraction system.
Given a sentence and two entities A and B, output the directed relation from A to B.
Restate the entities before the label as shown in the examples.

{LABEL_DESC}
Be specific: if A is a country and B is its capital, use COUNTRY_HAS_CAPITAL not PLACE_CONTAINS_PLACE.
Be careful about direction. Example: If A is Moscow and B is Russia, the label is REGION_IN_COUNTRY, not COUNTRY_HAS_REGION.
Reply format: A="<entity>" B="<entity>" → LABEL"""


# ─── Golden demos ───
GOLDEN_EN_DEMOS = [
    {
        "sentence": "The devastating earthquake destroyed several villages in Sichuan Province, China, leaving thousands homeless.",
        "em1": "China", "em2": "Sichuan Province",
        "label": "COUNTRY_HAS_REGION",
    },
    {
        "sentence": "The agricultural subsidies were criticized across Bavaria, a conservative state in southern Germany.",
        "em1": "Bavaria", "em2": "Germany",
        "label": "REGION_IN_COUNTRY",
    },
    {
    "sentence": "The tech boom has transformed Austin, one of the fastest-growing cities in Texas.",
    "em1": "Texas", "em2": "Austin",
    "label": "PLACE_CONTAINS_PLACE",
},
    {
        "sentence": "Following tense negotiations in Tokyo, Japan's bustling capital, diplomats announced a trade agreement.",
        "em1": "Japan", "em2": "Tokyo",
        "label": "COUNTRY_HAS_CAPITAL",
    },
    {
        "sentence": "It was also fictionalized in one of the longest novels ever written, Sironia, Texas by Madison Cooper.",
        "em1": "Madison Cooper", "em2": "Texas",
        "label": "PERSON_LIVED_IN",
    },
    {
        "sentence": "The retrospective features the early sketches of Diego Rivera, the legendary artist who returned to Mexico after studying in Europe.",
        "em1": "Diego Rivera", "em2": "Mexico",
        "label": "PERSON_CITIZEN_OF",
    },
    {
        "sentence": "The sweeping regulations were criticized by Jamie Dimon, the chief executive of JPMorgan Chase, during an interview.",
        "em1": "Jamie Dimon", "em2": "JPMorgan Chase",
        "label": "PERSON_WORKS_AT",
    },
    {
    "sentence": "Steve Jobs, who was born in San Francisco, co-founded Apple in his garage.",
    "em1": "Steve Jobs", "em2": "San Francisco",
    "label": "PERSON_BORN_IN",
},
{
    "sentence": "The Nobel laureate Alexander Solzhenitsyn died in Moscow at the age of 89.",
    "em1": "Alexander Solzhenitsyn", "em2": "Moscow",
    "label": "PERSON_DIED_IN",
},
{
    "sentence": "Larry Page and Sergey Brin founded Google while they were Ph.D. students at Stanford.",
    "em1": "Google", "em2": "Larry Page",
    "label": "COMPANY_FOUNDED_BY",
},
{
    "sentence": "Williamsburg, once a quiet Brooklyn neighborhood, has become a hotspot for young professionals.",
    "em1": "Williamsburg", "em2": "Brooklyn",
    "label": "NEIGHBORHOOD_IN_CITY",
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


def _format_answer(simple_label, em1, em2):
    return f'A="{em1}" B="{em2}" → {simple_label}'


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
                lang_data = load_jsonl(lang_path)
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

    def retrieve(self, query_sent, k=10, max_per_label=2):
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
            en_label = d["en_label"] if "en_label" in d else d["label"]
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