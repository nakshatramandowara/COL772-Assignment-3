"""
Demo selection logic for Task 3 ICL.
- Import DemoEngine, SIMPLE_LABELS, etc. from infer_task3.py
- Or run standalone: python demos.py <lang> --query "sentence" --em1 "X" --em2 "Y"
"""

from difflib import get_close_matches, SequenceMatcher
import os
import json
import random
import numpy as np
import faiss
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer

random.seed(42)

# ─── Natural language label mapping ───
LABEL_TO_SIMPLE = {
    "/location/location/contains":                       "A contains location B",
    "/people/person/nationality":                        "A is a citizen of country B",
    "/location/country/capital":                         "A's capital is location B",
    "/people/person/place_lived":                        "A lived in location B",
    "/location/administrative_division/country":         "A is state/province/region of B",
    "/location/country/administrative_divisions":        "A has subdivision B",
    "/business/person/company":                          "A works at company B",
    "/location/neighborhood/neighborhood_of":            "A is neighborhood in B",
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
SIMPLE_TO_LABEL = {v: k for k, v in LABEL_TO_SIMPLE.items()}
SIMPLE_LABELS = list(SIMPLE_TO_LABEL.keys()) + ["none"]


# ─── Golden English Demos ───
GOLDEN_EN_DEMOS = [
    {
        "sentence": "The devastating earthquake destroyed several villages in Sichuan Province, China, leaving thousands homeless.",
        "em1": "China", "em2": "Sichuan Province",
        "label": "A contains location B",
    },
    {
        "sentence": "The agricultural subsidies were criticized across Bavaria, a conservative state in southern Germany.",
        "em1": "Bavaria", "em2": "Germany",
        "label": "A is state/province/region of B",
    },
    {
        "sentence": "Following tense negotiations in Tokyo, Japan's bustling capital, diplomats announced a trade agreement.",
        "em1": "Japan", "em2": "Tokyo",
        "label": "A's capital is location B",
    },
    {
        "sentence": "It was also fictionalized in one of the longest novels ever written, ''Sironia, Texas'' by Madison Cooper, a 1,731-page epic published in two volumes in 1953.",
        "em1": "Madison Cooper", "em2": "Texas",
        "label": "A lived in location B",
    },
    {
        "sentence": "The retrospective features the early sketches of Diego Rivera, the legendary artist who returned to Mexico after studying in Europe.",
        "em1": "Diego Rivera", "em2": "Mexico",
        "label": "A is a citizen of country B",
    },
    {
        "sentence": "The sweeping regulations were criticized by Jamie Dimon, the chief executive of JPMorgan Chase, during an interview.",
        "em1": "Jamie Dimon", "em2": "JPMorgan Chase",
        "label": "A works at company B",
    },
]


# ─── Label Maps ───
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
LABEL_DESC_BLOCK = """Location relations:
- "A contains location B" 
- "A's capital is location B"
- "A has subdivision B" (A is a country, B is a state/province/region in A)
- "A is state/province/region of B"
- "A is neighborhood in B" (A is a neighborhood, B is the city/area)

People relations:
- "A is a citizen of country B"(B MUST be a nation/country not a city/region)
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
- "A has investor B" 
- "A invests in company B"
- "A is a company with advisor B" 
- "A is in industry B" 

Sports relations:
- "A hosts team B" (A is a city/region, B is a team)
- "A plays in location B" 

Ethnicity relations:
- "A has ethnicity B" (A is a person, B is an ethnicity)
- "A is the ethnicity OF person B" (A is an ethnicity, B is a person)
- "A is ethnicity found in location B" (A is an ethnicity, B is a region)

No relation:
- "none" (no meaningful relation between A and B)"""

SYSTEM_PROMPT = f"""You are a highly precise relation extraction system.
Given a sentence with two entities, output the relation from Entity 1 (A) to Entity 2 (B).

IMPORTANT: The relation is DIRECTIONAL — always from A to B. Pay close attention to which entity is A and which is B.
Example: If A="USA", B="Texas" → "A contains location B"
Example: If A="Texas", B="USA" → "A is state/province/region of B"

Valid labels:
{LABEL_DESC_BLOCK}

Output ONLY one valid label exactly as written above.
SPECIFICITY: When multiple relations could apply, choose the most specific one.
Example:A="China", B="Beijing" → "A's capital is location B" (more specific than "A contains location B")
"""


def load_label_map(path):
    with open(path) as f:
        return json.load(f)


def enforce_label(raw_output):
    text = raw_output.strip().split("\n")[0].strip()

    if text in SIMPLE_TO_LABEL:
        return SIMPLE_TO_LABEL[text]
    if text == "none":
        return "NA"

    lower_map = {k.lower(): k for k in SIMPLE_TO_LABEL}
    text_lower = text.lower().strip("\"'.,;:!? ")
    if text_lower in lower_map:
        return SIMPLE_TO_LABEL[lower_map[text_lower]]
    if text_lower == "none":
        return "NA"

    def get_core(s):
        s = s.lower()
        if s.startswith("a "):
            s = s[2:]
        if s.endswith(" b"):
            s = s[:-2]
        return s.strip()

    text_core = get_core(text_lower)
    best_score, best_label = 0, None
    for simple_label in SIMPLE_LABELS:
        if simple_label == "none":
            continue
        label_core = get_core(simple_label)
        score = SequenceMatcher(None, text_core, label_core).ratio()
        if score > best_score:
            best_score = score
            best_label = simple_label

    if best_score > 0.6 and best_label:
        return SIMPLE_TO_LABEL[best_label]

    all_ontology = list(LABEL_TO_SIMPLE.keys())
    path_lower_map = {l.lower(): l for l in all_ontology}
    if text_lower in path_lower_map:
        return path_lower_map[text_lower]

    path_matches = get_close_matches(text_lower, list(path_lower_map.keys()), n=1, cutoff=0.6)
    if path_matches:
        return path_lower_map[path_matches[0]]

    return "NA"


# ─── Data Loading ───
def load_jsonl(path):
    if not os.path.exists(path):
        return []
    results = []
    with open(path, encoding="utf-8") as f:
        first_char = f.read(1)
        f.seek(0)
        if first_char == "[":
            try:
                return json.load(f)
            except json.JSONDecodeError:
                pass
        for line in f:
            line = line.strip()
            if line:
                try:
                    results.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return results


def flatten_to_pairs(data, label_map=None):
    pairs = []
    for entry in data:
        sent = entry["sentText"]
        for rm in entry.get("relationMentions", []):
            label = rm.get("label", "NA")
            if label_map:
                label = label_map.get(label, label)
            simple = LABEL_TO_SIMPLE.get(label, None)
            if simple is None:
                continue
            pairs.append({
                "sentence": sent,
                "em1": rm["em1Text"],
                "em2": rm["em2Text"],
                "label": simple,
            })
    return pairs


# ─── Label-balanced selection from FAISS results ───
def select_balanced_demos(candidates, budget):
    if len(candidates) <= budget:
        return candidates

    max_per_label = max(3, budget // 3)
    selected = []
    label_counts = Counter()

    for demo in candidates:
        if label_counts[demo["label"]] < max_per_label:
            selected.append(demo)
            label_counts[demo["label"]] += 1
        if len(selected) >= budget:
            break

    if len(selected) < budget:
        for demo in candidates:
            if demo not in selected:
                selected.append(demo)
            if len(selected) >= budget:
                break

    return selected


# ─── Demo Engine ───
class DemoEngine:
    def __init__(self, lang, data_dir="sft_dataset", en_data_dir="en_sft_dataset",
                 num_demos=10, max_en_demos=4, max_pool=10000):
        self.lang = lang
        self.num_demos = num_demos
        self.max_en_demos = max_en_demos

        # Load label maps
        if lang == "en":
            self.lang_to_en = {}
        else:
            en_to_lang = json.load(open(os.path.join(data_dir, LANG_MAP_FILES[lang])))
            self.lang_to_en = {v: k for k, v in en_to_lang.items()}

        # Load demo pool
        if lang == "en":
            raw = load_jsonl(os.path.join(en_data_dir, "train.jsonl"))
            self.lang_demos = flatten_to_pairs(raw)
        else:
            raw = load_jsonl(os.path.join(data_dir, LANG_TRAIN_FILES[lang]))
            self.lang_demos = flatten_to_pairs(raw, label_map=self.lang_to_en)

        if len(self.lang_demos) > max_pool:
            self.lang_demos = random.sample(self.lang_demos, max_pool)

        # Deduplicate: drop (sentence, em1, em2) triples with conflicting labels
        key_counts = Counter()
        for demo in self.lang_demos:
            key_counts[(demo["sentence"], demo["em1"], demo["em2"])] += 1
        self.lang_demos = [
            d for d in self.lang_demos
            if key_counts[(d["sentence"], d["em1"], d["em2"])] == 1
        ]

        # Compute k values
        num_lang = min(num_demos, len(self.lang_demos))
        self.k_golden = min(max_en_demos, num_demos - num_lang) if num_lang < num_demos else 0
        self.k_faiss = min(num_lang, len(self.lang_demos)) if self.lang_demos else 0
        self.k_faiss_fetch = min(self.k_faiss * 3, len(self.lang_demos)) if self.lang_demos else 0

        # Build lang FAISS index (TF-IDF char n-grams)
        self.lang_vectorizer = None
        self.lang_index = None
        self.lang_dense = None
        if self.lang_demos:
            sentences = [d["sentence"] for d in self.lang_demos]
            self.lang_vectorizer = TfidfVectorizer(
                max_features=10000, analyzer="char_wb",
                ngram_range=(2, 4), sublinear_tf=True,
            )
            features = self.lang_vectorizer.fit_transform(sentences)
            self.lang_dense = np.ascontiguousarray(features.toarray(), dtype=np.float32)
            faiss.normalize_L2(self.lang_dense)
            self.lang_index = faiss.IndexFlatIP(self.lang_dense.shape[1])
            self.lang_index.add(self.lang_dense)

        # Build golden FAISS index (separate TF-IDF)
        self.gold_vectorizer = None
        self.gold_index = None
        self.gold_dense = None
        if GOLDEN_EN_DEMOS and self.k_golden > 0:
            gold_sentences = [d["sentence"] for d in GOLDEN_EN_DEMOS]
            self.gold_vectorizer = TfidfVectorizer(
                max_features=5000, analyzer="char_wb",
                ngram_range=(2, 4), sublinear_tf=True,
            )
            gold_features = self.gold_vectorizer.fit_transform(gold_sentences)
            self.gold_dense = np.ascontiguousarray(gold_features.toarray(), dtype=np.float32)
            faiss.normalize_L2(self.gold_dense)
            self.gold_index = faiss.IndexFlatIP(self.gold_dense.shape[1])
            self.gold_index.add(self.gold_dense)

        print(f"Demo pool: {len(self.lang_demos)} lang + {len(GOLDEN_EN_DEMOS)} golden "
              f"(k_faiss={self.k_faiss}, k_golden={self.k_golden})")

    def get_demos(self, sentence, em1, em2):
        """Return ordered list of demo dicts for a single test instance."""
        demos = []

        # Golden demos via FAISS (or random fallback for non-English)
        if self.k_golden > 0:
            if self.gold_vectorizer and self.gold_index:
                qvec = self.gold_vectorizer.transform([sentence]).toarray().astype(np.float32)
                faiss.normalize_L2(qvec)
                _, indices = self.gold_index.search(qvec, self.k_golden)
                demos.extend([GOLDEN_EN_DEMOS[idx] for idx in indices[0] if idx >= 0])
            else:
                demos.extend(random.sample(GOLDEN_EN_DEMOS, min(self.k_golden, len(GOLDEN_EN_DEMOS))))

        # Lang demos via FAISS
        if self.lang_vectorizer and self.lang_index and self.k_faiss_fetch > 0:
            qvec = self.lang_vectorizer.transform([sentence]).toarray().astype(np.float32)
            faiss.normalize_L2(qvec)
            _, indices = self.lang_index.search(qvec, self.k_faiss_fetch)
            raw_candidates = [self.lang_demos[idx] for idx in indices[0] if idx >= 0]
            balanced = select_balanced_demos(raw_candidates, self.k_faiss)
            demos.extend(reversed(balanced))

        return demos

    def build_prompt(self, sentence, em1, em2):
        """Return full chat messages list for a test instance."""
        demos = self.get_demos(sentence, em1, em2)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for demo in demos:
            user_msg = f'Sentence: "{demo["sentence"]}"\nEntity A: {demo["em1"]}\nEntity B: {demo["em2"]}'
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": demo["label"]})
        test_msg = f'Sentence: "{sentence}"\nEntity A: {em1}\nEntity B: {em2}'
        messages.append({"role": "user", "content": test_msg})
        return messages

    def free_index(self):
        """Free FAISS memory before loading the LLM."""
        del self.lang_dense, self.lang_index, self.lang_vectorizer
        del self.gold_dense, self.gold_index, self.gold_vectorizer
        self.lang_dense = self.lang_index = self.lang_vectorizer = None
        self.gold_dense = self.gold_index = self.gold_vectorizer = None
        import gc
        gc.collect()


# ─── Standalone CLI ───
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect ICL demos for a query")
    parser.add_argument("lang", choices=["en", "hi", "kn", "or", "tcy"])
    parser.add_argument("--query", type=str, required=True, help="Test sentence")
    parser.add_argument("--em1", type=str, required=True)
    parser.add_argument("--em2", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="sft_dataset")
    parser.add_argument("--en_data_dir", type=str, default="en_sft_dataset")
    parser.add_argument("--num_demos", type=int, default=10)
    parser.add_argument("--max_en_demos", type=int, default=4)
    args = parser.parse_args()

    engine = DemoEngine(
        lang=args.lang,
        data_dir=args.data_dir,
        en_data_dir=args.en_data_dir,
        num_demos=args.num_demos,
        max_en_demos=args.max_en_demos,
    )

    demos = engine.get_demos(args.query, args.em1, args.em2)
    prompt = engine.build_prompt(args.query, args.em1, args.em2)

    print(f"\n{'='*70}")
    print(f"Query: {args.query}")
    print(f"em1={args.em1}  em2={args.em2}")
    print(f"{'='*70}")

    print(f"\n── Demos ({len(demos)}) ──")
    for i, d in enumerate(demos):
        source = "golden" if d in GOLDEN_EN_DEMOS else "faiss"
        print(f"\n  [{i+1}] ({source}) label: {d['label']}")
        print(f"      sent:  {d['sentence']}")
        print(f"      em1={d['em1']}  em2={d['em2']}")

    print(f"\n── Full Prompt ({len(prompt)} messages) ──")
    for msg in prompt:
        role = msg["role"].upper()
        print(f"\n  [{role}]")
        print(f"    {msg['content']}")