
from countries import COUNTRIES
from collections import defaultdict
def postprocess_label(en_label, em1, em2):
    """Fix nation-specific labels when subject/object isn't a country."""
    # nation containing → location containing if subject isn't a country
    if em2 in COUNTRIES and en_label == "/business/person/company" and em1 not in COUNTRIES:
        print("Swap")
        return "/people/person/nationality"
    elif en_label == "/location/country/administrative_divisions" and em1 not in COUNTRIES:
        print("Swap")
        return "/location/location/contains"
    # nation with capital → location containing if subject isn't a country
    elif en_label == "/location/country/capital" and em1 not in COUNTRIES:
        print("Swap")
        return "/location/location/contains"
    # nationality → place_lived if object isn't a country
    elif en_label == "/people/person/nationality" and em2 not in COUNTRIES:
        return "/people/person/place_lived"
    elif en_label == "/location/administrative_division/country" and em2 not in COUNTRIES:
       return "/location/neighborhood/neighborhood_of"
    # if en_label == "/location/capital/country":
    #     return "/location/administrative_division/country"

    return en_label

import os

import random
from common import load_jsonl2,load_label_map,add_entity_markers
import numpy as np
import math
import re
from collections import Counter

class TfidfVectorizer:
    def __init__(self, analyzer="word", ngram_range=(1, 1), max_features=None):
        self.analyzer = analyzer
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.vocab = {}
        self.idf = {}

    def _tokenize(self, text):
        text = text.lower()
        if self.analyzer == "char_wb":
            # Extract words, then pad with spaces to mimic sklearn's char_wb
            words = re.findall(r'\w+', text)
            tokens = []
            min_n, max_n = self.ngram_range
            for w in words:
                padded = f" {w} "
                for n in range(min_n, max_n + 1):
                    for i in range(len(padded) - n + 1):
                        tokens.append(padded[i:i+n])
            return tokens
        else:
            return re.findall(r'\w+', text)

    def fit_transform(self, documents):
        doc_freq = Counter()
        tokenized = [self._tokenize(doc) for doc in documents]
        n_docs = len(documents)

        # Calculate document frequencies
        for tokens in tokenized:
            unique = set(tokens)
            for w in unique:
                doc_freq[w] += 1

        # Truncate to max_features if specified
        if self.max_features is not None:
            # Sort by frequency descending, then alphabetically to break ties
            sorted_items = sorted(doc_freq.items(), key=lambda x: (-x[1], x[0]))[:self.max_features]
            valid_words = {w for w, _ in sorted_items}
        else:
            valid_words = set(doc_freq.keys())

        # Build vocabulary and IDF
        self.vocab = {w: i for i, w in enumerate(sorted(valid_words))}
        self.idf = {w: math.log((n_docs + 1) / (df + 1)) + 1 for w, df in doc_freq.items() if w in self.vocab}

        return self._transform(tokenized)

    def transform(self, documents):
        return self._transform([self._tokenize(doc) for doc in documents])

    def _transform(self, tokenized_docs):
        vocab_size = len(self.vocab)
        # Output directly to a NumPy array for fast matrix multiplication later
        matrix = np.zeros((len(tokenized_docs), vocab_size), dtype=np.float32)
        
        for r, tokens in enumerate(tokenized_docs):
            tf = Counter(tokens)
            for w, count in tf.items():
                if w in self.vocab:
                    matrix[r, self.vocab[w]] = count * self.idf[w]
            
            # L2 normalization
            norm = np.linalg.norm(matrix[r])
            if norm > 0:
                matrix[r] /= norm
                
        return matrix


# ─── Label Templates (ontology → grounded format string) ───

LABEL_TEMPLATES = {
    "/location/location/contains":                        "is a location which is bigger than",
    "/location/country/capital":                          "is a nation whose capital is",
    "/location/country/administrative_divisions":         "is a nation which contains",
    "/location/administrative_division/country":          "is a location which is smaller than",
    # "/location/capital/country":                          "is a city and the capital of",
    # "/location/neighborhood/neighborhood_of":             "is a location contained in",

    "/people/person/nationality":                         "is a person whose nationality is",
    "/people/person/place_lived":                         "is a person whose residence was in",
    "/people/deceased_person/place_of_death":             "is a person whose death was in",
    "/people/person/place_of_birth":                      "is a person whose birth was in",
    "/people/person/children":                            "is a person whose child is",
    "/people/person/ethnicity":                           "is a person whose ethnicity is",
    "/people/person/religion":                            "is a person whose religion is",
    "/people/person/profession":                          "is a person who works as",
    "/business/person/company":                           "is a person who works for",
    "/business/company_shareholder/major_shareholder_of": "is a person who owns company",

    "/business/company/founders":                         "is a company founded by",
    "/business/company/advisors":                         "is a company advised by",
    "/business/company/industry":                         "is a company focusing in industry",
    "/business/company/place_founded":                    "is a company based in",
    "/business/company/major_shareholders":               "is a company invested in by",

    "/sports/sports_team_location/teams":                 "is a location which is team",
    "/sports/sports_team/location":                       "is a team playing in",
    
    
    "/people/ethnicity/geographic_distribution":          "is an ethnicity found in",
    "/people/ethnicity/people":                           "is an ethnicity of person",

}
SUFFIX_TO_LABEL = {v: k for k, v in LABEL_TEMPLATES.items()}

# # Generic X/Y versions for the label handbook in system prompt
# LABEL_MAP_XY = {k: v.format(s="X", o="Y") for k, v in LABEL_TEMPLATES.items()}
# LABEL_MAP_XY_INV = {v: k for k, v in LABEL_MAP_XY.items()}

# ─── Lang map files ───

LANG_TRAIN_FILES = {
    "hi": "hi_train.jsonl",
    "kn": "kn_train.jsonl",
    "or": "or_train.jsonl",
    "tcy": "tcy_val.jsonl",
}

# - "[SUB] is a city and the capital of [OBJ]" ([OBJ] must be a country)
#- "[SUB] is a neighborhood of [OBJ]"
LABEL_DESC_BLOCK = """
People relations:
- "[SUB] is a person whose nationality is [OBJ]" ([OBJ] MUST be a nation/country)
- "[SUB] is a person whose residence was in [OBJ]"
- "[SUB] is a person whose death was in [OBJ]"
- "[SUB] is a person whose birth was in [OBJ]"
- "[SUB] is a person whose child is [OBJ]"
- "[SUB] is a person whose religion is [OBJ]"
- "[SUB] is a person whose ethnicity is [OBJ]"
- "[SUB] is a person who works for [OBJ]"
- "[SUB] is a person who works as [OBJ]"
- "[SUB] is a person who owns company [OBJ]"


Business relations:
- "[SUB] is a company founded by [OBJ]"
- "[SUB] is a company based in [OBJ]"
- "[SUB] is a company invested in by [OBJ]"
- "[SUB] is a company advised by [OBJ]"
- "[SUB] is a company focusing in industry [OBJ]"

Sports relations:
- "[SUB] is a team playing in [OBJ]"
- "[SUB] is a location which is team [OBJ]'s base"

Ethnicity relations:
- "[SUB] is an ethnicity of person [OBJ]"
- "[SUB] is an ethnicity found in [OBJ]"

Location relations:
- "[SUB] is a location which is bigger than [OBJ]" (SUB is the larger region)
- "[SUB] is a location which is smaller than [OBJ]" (SUB is the smaller region)
- "[SUB] is a nation whose capital is [OBJ]" ([SUB] must be a nation)
- "[SUB] is a nation which contains [OBJ]" ([SUB] must be a nation)

"""

SYSTEM_PROMPT = f"""You are a highly precise relation extraction system. 
Your task is to identify the relationship between a SUB and an OBJ in a given sentence, based STRICTLY on the provided label handbook.

<rules>
1. The SUB is marked with [SUB]...[/SUB] and the OBJ with [OBJ]...[/OBJ].
2. Output the final relation using the actual extracted entity names in place of the markers.
3. SPECIFICITY: If multiple relations apply, choose the most specific one.
4. DIRECTIONALITY: The relation must strictly flow from the SUB to the OBJ. Pay close attention to the markers.
</rules>

<label_handbook>
{LABEL_DESC_BLOCK}
</label_handbook>

In your output, replace [SUB] with the SUB's name and [OBJ] with the OBJ's name.
Example: SUB="USA" → OBJ="Texas" → "USA is a location which is bigger than Texas"
Example: SUB="Texas" → OBJ="USA" → "Texas is a location which is smaller than USA"
Example: SUB="Modi" → OBJ="India" → "Modi is a person whose nationality is India"
Example: SUB="Modi" → OBJ="Gujarat" → "Modi is a person whose residence was in Gujarat"

<examples>
Input: "The capital of [SUB]China[/SUB] is [OBJ]Beijing[/OBJ], a city rich in history."
SUB="China" → OBJ="Beijing"
Relation: China is a nation whose capital is Beijing

Input: "The capital of [OBJ]China[/OBJ] is [SUB]Beijing[/SUB], a city rich in history."
SUB="Beijing" → OBJ="China"
Relation: Beijing is a location which is smaller than China

Input: "[OBJ]Manhattan[/OBJ] is one of the five boroughs of [SUB]New York City[/SUB]."
SUB="New York City" → OBJ="Manhattan"
Relation: New York City is a location which is bigger than Manhattan

Input: "[SUB]Manhattan[/SUB] is one of the five boroughs of [OBJ]New York City[/OBJ]."
SUB="Manhattan" → OBJ="New York City"
Relation: Manhattan is a location which is smaller than New York City

Input: "The fans of [SUB]Real Madrid[/SUB] are cheering for Ronaldinho in the stadium in [OBJ]Madrid[/OBJ]."
SUB="Real Madrid" → OBJ="Madrid"
Relation: Real Madrid is a team playing in Madrid

Input: "The fans of [OBJ]Real Madrid[/OBJ] are cheering for Ronaldinho in the stadium in [SUB]Madrid[/SUB]."
SUB="Madrid" → OBJ="Real Madrid"
Relation: Madrid is a location which is team Real Madrid's base

Input: "[SUB]John[/SUB], a [OBJ]London[/OBJ] resident for 20 years, suffered a fatal heart attack at his home."
SUB="John" → OBJ="London"
Relation: John is a person whose death was in London

Input: "The women's bowling team from [OBJ]Sacred Heart University[/OBJ] in [SUB]Fairfield[/SUB] aims to prove it is the best in the nation."
SUB="Fairfield" → OBJ="Sacred Heart University"
Relation: Fairfield is a location which is bigger than Sacred Heart University
</examples>"""

# ─── Golden demos ───
GOLDEN_EN_DEMOS = [
    {"sentence":"The Bobcats obtained the Cleveland Cavaliers ' pick , slotted at 13 , in a trade , so they combine their chances (177) with Cleveland 's (6) .",
      "em1"  : "Cleveland Cavaliers",
      "em2"  : "Cleveland",
      "label" : "/sports/sports_team/location"},
    {"sentence": "Jason Rhoades, the Los Angeles sculptor who garnered international renown for his audacious , wildly diversified , morally provocative installations , died suddenly on Tuesday after being taken ill at his home .",
       "em1": "Jason Rhoades",
       "em2": "Los Angeles",
       "label": "/people/deceased_person/place_of_death"},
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
        "sentence": "It is through a branding event -- when Ms. Lipman interviews Eric E. Schmidt, the chief executive of Google , on June 15 -- that Conde Nast Portfolio will start the long , slow public buildup toward its debut .",
        "em1": "Eric E. Schmidt", "em2": "Google",
        "label": "/business/company_shareholder/major_shareholder_of",
    },
    {
        "sentence": "Williamsburg, once a quiet Brooklyn neighborhood, has become a hotspot for young professionals.",
        "em1": "Williamsburg", "em2": "Brooklyn",
        "label": "/location/administrative_division/country",
    },
]


def _format_query(sentence, em1, em2):
    data_point = {"sentText": sentence, "relationMentions": [{"em1Text": em1, "em2Text": em2}]}
    #add markers to sentence text
    marked = add_entity_markers(data_point, 0,e1_markers=["[SUB]", "[/SUB]"], e2_markers=["[OBJ]", "[/OBJ]"])
    return f'Sentence: {marked}'


def _format_answer(ontology_label, em1, em2):
    """Grounded answer: actual entity names in the label."""
    template = LABEL_TEMPLATES.get(ontology_label)
    if ontology_label=="/sports/sports_team_location/teams":
        return f"""SUB: "{em1}" → OBJ: "{em2}"\nRelation:{em1} {template} {em2}'s home"""
    if template:
        return f'SUB: "{em1}" → OBJ: "{em2}"\nRelation:{em1} {template} {em2}'
    
    # if ontology_label=="/sports/sports_team_location/teams":
    # Fallback for unknown labels
    return f'{em1} NA {em2}'


def get_guided_choices():
    """Generate the list of valid grounded labels for constrained decoding."""
    return list(LABEL_TEMPLATES.values())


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


# ─── Demo Engine ───
class DemoEngine:
    def __init__(self, lang, data_dir, num_demos=10, golden_demos=2, seed=42):
        random.seed(seed)
        np.random.seed(seed)
        self.lang = lang
        self.num_demos = num_demos
        self.golden_demos = golden_demos

        self.demos = []
        en_to_lang=load_label_map(lang,invert=False)
        lang_to_en={v:k for k,v in en_to_lang.items()}
        # Lang-specific demos
        if lang in LANG_TRAIN_FILES:
            lang_path = os.path.join(data_dir, LANG_TRAIN_FILES[lang])
            if os.path.exists(lang_path):
                lang_data = load_jsonl2(lang_path)
                

                self.demos.extend(_flatten_demos(lang_data, label_map=lang_to_en))

        # English fill
        en_path = os.path.join("..","en_sft_dataset", "train.jsonl")
        en_data = load_jsonl2(en_path)
        self.demos.extend(_flatten_demos(en_data)[:7000])

        print(f"Demo pool: {len(self.demos)} + {len(GOLDEN_EN_DEMOS)} golden (k={num_demos}, golden={golden_demos})")

        # TF-IDF index on raw sentences (no markers — keeps index clean)
        self.sentences = [
            f"{d['em1']} {d['em2']} {d['em1']} {d['em2']} {d['sentence']} {en_to_lang.get(d['en_label'],d['en_label'])}"
            for d in self.demos
]
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), max_features=50000
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.sentences)

    def retrieve(self, query_sent, em1, em2, k=10, max_per_label=1):
        query=f"{em1} {em2} {em1} {em2} {query_sent}"
        q_vec = self.vectorizer.transform([query])
        scores = (self.tfidf_matrix @ q_vec.T).ravel()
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
        return selected[::-1]  # reverse to put best demos at end for better in-context learning

    def build_prompt(self, sentence, em1, em2):
        retrieved = self.retrieve(sentence,em1,em2,k=self.num_demos - self.golden_demos)
        # Group by relation label
        by_label = defaultdict(list)
        for demo in GOLDEN_EN_DEMOS:
            by_label[demo['label']].append(demo)

        # Sample one from each label, up to golden_demos total
        labels = list(by_label.keys())
        random.shuffle(labels)
        golden = [random.choice(by_label[l]) for l in labels[:self.golden_demos]]
    
        all_demos = golden + retrieved#add best demos at end for better in-context learning

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for d in all_demos:
            en_label = d.get("en_label", d.get("label"))
            if en_label not in LABEL_TEMPLATES:
                continue  # skip demos with unknown labels
            messages.append({
                "role": "user",
                "content": _format_query(d["sentence"], d["em1"], d["em2"])
            })
            messages.append({
                "role": "assistant",
                "content": _format_answer(en_label, d["em1"], d["em2"])
            })

        messages.append({"role": "user", "content": _format_query(sentence, em1, em2)})  
        messages.append({"role": "assistant", "content": f"'SUB: \"{em1}\" → OBJ: \"{em2}\"\nRelation:{em1} "})
       
        return messages

    def free_index(self):
        del self.tfidf_matrix
        del self.vectorizer
        del self.sentences